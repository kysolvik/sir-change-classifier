"""Build a cloud-free annual Landsat surface-reflectance composite for a box + year.

The raw-band alternative to AEF embeddings, reaching back to 1984. Compositing
reads many scenes (~50 s per box+year), so it is meant to run in the **offline**
warm job (scripts/warm_cache.py); production then reads the result from the
shared cache. Returns an :class:`~app.embeddings.EmbeddingWindow` (float32
``(H, W, n_bands)``, NaN = masked) so classify/colorize are unchanged.

Sensor policy (see :func:`select_scenes`):
  * 2013+          Landsat 8/9 OLI only (Landsat 7 is striped by then).
  * 1984-2012      Landsat 4/5 TM and Landsat 7 ETM+. After Landsat 7's
                   scan-line-corrector failure (2003-05-31) its scenes rank
                   behind Landsat 5's, so they only fill in. 2012 has only
                   Landsat 7, so it takes extra scenes to fill the stripes.
Collection 2 surface reflectance is used as-is across sensors (the consensus for
C2); an opt-in Roy et al. (2016) TM/ETM+ -> OLI adjustment is available via
LANDSAT_HARMONIZE=1, though its coefficients predate Collection 2.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import os
import warnings

import numpy as np

from . import config, embeddings, geo
from .embeddings import EmbeddingWindow, NoDataError

# GDAL waits forever on a connection that goes quiet, which hangs a whole composite
# (seen in the warm job). Give up after 30 s of silence and retry; GDAL reads these
# from the environment on every request.
for _option, _value in {
    "GDAL_HTTP_CONNECTTIMEOUT": "15",
    "GDAL_HTTP_LOW_SPEED_LIMIT": "1000",  # bytes/s ...
    "GDAL_HTTP_LOW_SPEED_TIME": "30",  # ... for this many seconds
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "1",
}.items():
    os.environ.setdefault(_option, _value)

OLI_PLATFORMS = ("landsat-8", "landsat-9")
LEGACY_PLATFORMS = ("landsat-4", "landsat-5", "landsat-7")
OLI_FIRST_YEAR = 2013


async def read_composite(box: geo.Box, year: int) -> EmbeddingWindow:
    """Async wrapper (matches ``embeddings.read_window``): builds in a thread,
    bounded by the shared cold-fetch semaphore."""
    async with embeddings._semaphore():
        return await asyncio.to_thread(_build_composite, box, year)


def platforms_for(year: int) -> tuple[str, ...]:
    return OLI_PLATFORMS if year >= OLI_FIRST_YEAR else LEGACY_PLATFORMS


def _slc_off(item) -> bool:
    if item.properties.get("platform") != "landsat-7":
        return False
    return item.datetime.date() >= dt.date.fromisoformat(config.LANDSAT7_SLC_OFF)


def select_scenes(items: list, max_scenes: int | None = None) -> list:
    """Pick the scenes to composite: least cloudy first, striped Landsat 7 last.

    Takes ``max_scenes`` (default ``LANDSAT_MAX_SCENES``); if the pick is striped Landsat 7 only, takes
    ``LANDSAT_SLC_OFF_SCENE_FACTOR`` times as many so the gaps fill in.
    """
    ranked = sorted(
        items, key=lambda it: (_slc_off(it), it.properties.get("eo:cloud_cover", 100))
    )
    n = config.LANDSAT_MAX_SCENES if max_scenes is None else max_scenes
    if ranked and all(_slc_off(it) for it in ranked[:n]):
        n *= config.LANDSAT_SLC_OFF_SCENE_FACTOR
    return ranked[:n]


def to_reflectance(dn: np.ndarray, band: str, legacy: bool) -> np.ndarray:
    """Scale C2 L2 digital numbers to reflectance (optionally adjust TM/ETM+ to OLI)."""
    sr = dn.astype("float32") * config.LANDSAT_SR_SCALE + config.LANDSAT_SR_OFFSET
    if legacy and config.LANDSAT_HARMONIZE:
        slope, intercept = config.LANDSAT_ETM_TO_OLI[band]
        sr = sr * slope + intercept
    return sr


def find_scenes(
    bounds: tuple[float, float, float, float], date_ranges: list[str], platforms: tuple[str, ...]
) -> list:
    """Every mostly-clear scene touching lon/lat ``bounds`` in the given date ranges."""
    import planetary_computer
    import pystac_client

    catalog = pystac_client.Client.open(
        config.PC_STAC_URL, modifier=planetary_computer.sign_inplace
    )
    items = []
    for dates in date_ranges:
        search = catalog.search(
            collections=[config.LANDSAT_COLLECTION],
            bbox=bounds,
            datetime=dates,
            query={
                "eo:cloud_cover": {"lt": config.LANDSAT_CLOUD_MAX},
                "platform": {"in": list(platforms)},
            },
        )
        items.extend(search.items())
    return items


def invalid_mask(qa: np.ndarray) -> np.ndarray:
    """Pixels to drop: fill, cloud, cirrus, shadow.

    QA 0 is never a real observation (a clear pixel has its "clear" bit set), but
    it is what the loader writes outside a scene's footprint in some cases, next to
    reflectance DNs of 0. Without this check those pixels count as reflectance -0.2
    and drag the median down wherever a box straddles the edge of a satellite track.
    """
    qa = qa.astype("uint16")
    return (qa == 0) | ((qa & config.LANDSAT_QA_MASK) != 0)


def median_composite(items: list, geobox, legacy: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cloud-masked per-pixel median of ``items`` on ``geobox``.

    Returns ``(array, x, y)``: north-up float32 reflectance ``(H, W, n_bands)`` with
    NaN where no clear observation exists, and the pixel-centre coordinates.
    """
    import odc.stac

    ds = odc.stac.load(
        items,
        bands=config.LANDSAT_BANDS + ["qa_pixel"],
        geobox=geobox,
        groupby="solar_day",
        pool=config.LANDSAT_LOAD_THREADS,  # parallel reads: the big speed lever
    )
    ds.load()

    # Drop cloud/shadow/cirrus/fill pixels, scale to reflectance, median over time.
    invalid = invalid_mask(ds["qa_pixel"].values)
    bands = []
    for b in config.LANDSAT_BANDS:
        sr = to_reflectance(ds[b].values, b, legacy)
        sr[invalid] = np.nan
        with warnings.catch_warnings():  # an always-cloudy pixel is an all-NaN slice
            warnings.simplefilter("ignore", RuntimeWarning)
            bands.append(np.clip(np.nanmedian(sr, axis=0), 0, 1))
    arr = np.stack(bands, axis=-1).astype("float32")  # (H, W, n_bands); NaN = masked
    xc = np.asarray(ds["x"].values)
    yc = np.asarray(ds["y"].values)
    if yc[0] < yc[-1]:  # ascending -> flip to north-up (odc is normally descending)
        arr, yc = arr[::-1, :, :], yc[::-1]
    return np.ascontiguousarray(arr), xc, yc


def _build_composite(box: geo.Box, year: int) -> EmbeddingWindow:
    from odc.geo.geobox import GeoBox

    items = select_scenes(
        find_scenes(box.lonlat_bounds(), [f"{year}-01-01/{year}-12-31"], platforms_for(year))
    )
    if not items:
        raise NoDataError(f"No usable Landsat scenes here for {year}.")

    geobox = GeoBox.from_bbox(
        (box.xmin, box.ymin, box.xmax, box.ymax),
        crs=f"EPSG:{box.epsg}",
        resolution=config.LANDSAT_RES_M,
        tight=True,
    )
    arr, xc, yc = median_composite(items, geobox, legacy=year < OLI_FIRST_YEAR)
    if not np.isfinite(arr).any():
        raise NoDataError(f"Landsat scenes for {year} are all cloud here.")
    return EmbeddingWindow(
        array=arr,
        x0=float(xc.min()),
        y0=float(yc.max()),
        pix=config.LANDSAT_RES_M,
        epsg=box.epsg,
    )
