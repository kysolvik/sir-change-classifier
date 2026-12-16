"""Data for the "Explore light" mode: band-by-band Landsat reflectance over time.

Three fixed study areas, each with a handful of *epochs* instead of every year.
What differs from the classifier's annual composites (``app/imagery.py``):

  * **Same season every time.** An annual median mixes leafless winter scenes with
    summer ones in whatever proportion the clouds allowed, which looks like
    vegetation change when it isn't: in a 30 km test box over NYC, the share of pixels
    with NDVI > 0.5 "grew" from 4.5% (1985) to 7.8% (2020) in annual composites, but
    fell from 22% to 21% in summer-only ones. Each area therefore fixes its months.
  * **Pooled years** where the land changes slowly (NYC: label year +/- 1), so every
    pixel gets several clear looks. Single years where timing is the point (the
    Quebec fire).
  * **Web Mercator grid**, matching the map, so a click lands on the right pixel. A
    UTM box this large would sit ~0.5 km off at the corners.

The browser gets the *numbers*, not a picture: one packed array of all six bands per
(area, epoch). Spectra, index maps, thresholds and difference maps are then computed
on the student's machine, instantly, and without spending the per-IP rate limit a
whole classroom shares.

Everything is built offline by ``scripts/warm_cache.py --source spectral`` and served
from the shared cache as ready-to-send bytes.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import math
import pathlib
import struct
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import config, imagery
from .cache import cache
from .embeddings import EmbeddingWindow, NoDataError

BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]  # shortest wavelength first
_ASSET_NAMES = {"nir": "nir08", "swir1": "swir16", "swir2": "swir22"}

# Wavelength edges in micrometres (USGS). TM = Landsat 4/5 (ETM+ is within 0.01 of it
# apart from a narrower NIR); OLI = Landsat 8/9.
BAND_EDGES = {
    "tm": {
        "blue": (0.45, 0.52), "green": (0.52, 0.60), "red": (0.63, 0.69),
        "nir": (0.76, 0.90), "swir1": (1.55, 1.75), "swir2": (2.08, 2.35),
    },
    "oli": {
        "blue": (0.452, 0.512), "green": (0.533, 0.590), "red": (0.636, 0.673),
        "nir": (0.851, 0.879), "swir1": (1.566, 1.651), "swir2": (2.107, 2.294),
    },
}

# Normalized differences (a - b) / (a + b) that the area statistics are kept for.
INDICES = {
    "ndvi": ("nir", "red"),
    "ndwi": ("green", "nir"),  # McFeeters (1996): open water
}
HIST_BINS = 100  # over [-1, 1], i.e. 0.02 wide; the UI's threshold slider matches

_R = 6378137.0  # Web Mercator sphere radius


@dataclass(frozen=True)
class Epoch:
    year: int  # the label students see
    dates: tuple[str, ...]  # STAC date ranges pooled into the composite


@dataclass(frozen=True)
class Area:
    id: str
    name: str
    lat: float
    lon: float
    size_px: int  # square, in ~30 m pixels
    season: str  # shown to students: "why these months"
    epochs: tuple[Epoch, ...]
    max_scenes: int = 16
    # GeoJSON (in web/data) of named sub-areas: statistics are kept per feature, and
    # pixels well outside all of them are blanked (which also halves NYC's download).
    zones_file: str | None = None

    @property
    def res(self) -> float:
        """Pixel size in Web Mercator units that is 30 m on the ground here."""
        return config.LANDSAT_RES_M / math.cos(math.radians(self.lat))

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) in EPSG:3857 metres."""
        cx, cy = lonlat_to_merc(self.lon, self.lat)
        half = self.size_px * self.res / 2
        return cx - half, cy - half, cx + half, cy + half

    def lonlat_bounds(self) -> tuple[float, float, float, float]:
        xmin, ymin, xmax, ymax = self.extent
        west, south = merc_to_lonlat(xmin, ymin)
        east, north = merc_to_lonlat(xmax, ymax)
        return west, south, east, north

    def epoch(self, year: int) -> Epoch:
        for e in self.epochs:
            if e.year == year:
                return e
        raise KeyError(year)


def lonlat_to_merc(lon: float, lat: float) -> tuple[float, float]:
    return (
        _R * math.radians(lon),
        _R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)),
    )


def merc_to_lonlat(x: float, y: float) -> tuple[float, float]:
    return math.degrees(x / _R), math.degrees(2 * math.atan(math.exp(y / _R)) - math.pi / 2)


def _season(start: str, end: str, *years: int) -> tuple[str, ...]:
    return tuple(f"{y}-{start}/{y}-{end}" for y in years)


def _nyc(year: int, *years: int) -> Epoch:
    return Epoch(year, _season("06-01", "09-15", *years))


def _ron(year: int, *years: int) -> Epoch:
    # Stops before mid-August: after that, smoke from clearing fires veils the scenes.
    return Epoch(year, _season("06-01", "08-12", *(years or (year,))))


def _que(year: int, *years: int) -> Epoch:
    return Epoch(year, _season("07-01", "09-15", *(years or (year,))))


AREAS: dict[str, Area] = {
    a.id: a
    for a in [
        Area(
            id="nyc",
            name="New York City",
            lat=40.706, lon=-73.979, size_px=1600,
            season="June to mid-September, when city trees have all their leaves",
            epochs=(
                _nyc(1985, 1984, 1985, 1986),
                _nyc(1990, 1989, 1990, 1991),
                _nyc(1995, 1994, 1995, 1996),
                _nyc(2000, 1999, 2000, 2001),
                _nyc(2005, 2004, 2005, 2006),
                _nyc(2010, 2009, 2010, 2011),
                _nyc(2015, 2014, 2015, 2016),
                _nyc(2020, 2019, 2020, 2021),
                _nyc(2025, 2024, 2025, 2026),
            ),
            max_scenes=30,
            zones_file="nyc-boroughs.geojson",
        ),
        Area(
            id="rondonia",
            name="Rondônia, Brazil",
            lat=-10.200, lon=-62.700, size_px=1000,
            season="June to mid-August, the dry season, before fire smoke fills the sky",
            epochs=(
                _ron(1985, 1984, 1985),
                _ron(1990), _ron(1995), _ron(2000), _ron(2005),
                _ron(2010), _ron(2015), _ron(2020), _ron(2025),
            ),
        ),
        Area(
            id="quebec",
            name="Québec wildfire, Canada",
            lat=49.045, lon=-76.820, size_px=1000,
            season="July to mid-September, the short northern summer",
            # Slow years are pooled; from 2022 on it is every summer, because the fire
            # (1-7 June 2023) and the regrowth after it are the story. 2022 borrows 2021:
            # on its own it has a cloud gap in the south-east corner.
            epochs=(
                _que(1985, 1984, 1985, 1986, 1987),
                _que(1995, 1994, 1995, 1996),
                _que(2005, 2004, 2005, 2006),
                _que(2015, 2014, 2015, 2016),
                _que(2022, 2021, 2022), _que(2023), _que(2024), _que(2025), _que(2026),
            ),
        ),
    ]
}

_DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "web" / "data"


# --- packing ---------------------------------------------------------------
# Reflectance is stored as 1 + 254*sqrt(r) in a byte, with 0 = no data. The square
# root spends the precision where it matters: dark red/SWIR values, which sit in the
# denominator of every index (the step is ~0.001 at r = 0.03, ~0.004 at r = 0.3).
_DEQUANT = np.concatenate([[np.nan], (np.arange(255) / 254.0) ** 2]).astype("float32")


def quantize(reflectance: np.ndarray) -> np.ndarray:
    r = np.clip(np.nan_to_num(reflectance), 0, 1)
    q = 1 + np.round(254 * np.sqrt(r))
    return np.where(np.isfinite(reflectance), q, 0).astype("uint8")


def dequantize(q: np.ndarray) -> np.ndarray:
    return _DEQUANT[q]


def pack(q: np.ndarray, header: dict) -> bytes:
    """Gzip of: uint32 header length, JSON header, then (bands, H, W) uint8 where each
    row holds the difference from the row above (compresses ~10% better)."""
    planes = np.moveaxis(q, -1, 0)
    delta = planes.copy()
    delta[:, 1:, :] = planes[:, 1:, :] - planes[:, :-1, :]  # wraps mod 256
    head = json.dumps(header, separators=(",", ":")).encode()
    return gzip.compress(struct.pack("<I", len(head)) + head + delta.tobytes(), 6)


def unpack(data: bytes) -> tuple[np.ndarray, dict]:
    raw = gzip.decompress(data)
    (n,) = struct.unpack_from("<I", raw)
    header = json.loads(raw[4 : 4 + n])
    h, w, b = header["height"], header["width"], len(header["bands"])
    delta = np.frombuffer(raw, dtype="uint8", offset=4 + n).reshape(b, h, w)
    planes = np.cumsum(delta, axis=1, dtype="uint8")  # uint8 wraps, undoing the delta
    return np.moveaxis(planes, 0, -1), header


# --- zones and statistics ----------------------------------------------------
def zone_names(area: Area) -> list[dict]:
    if not area.zones_file:
        return [{"id": "all", "name": area.name}]
    features = json.loads((_DATA_DIR / area.zones_file).read_text())["features"]
    return [{"id": f["properties"]["id"], "name": f["properties"]["name"]} for f in features]


def zone_raster(area: Area) -> tuple[np.ndarray, np.ndarray]:
    """``(zones, keep)``: zone number per pixel (0 = none, i+1 = ``zone_names()[i]``),
    and which pixels to keep (the zones, the water between them, and a thin margin)."""
    shape = (area.size_px, area.size_px)
    if not area.zones_file:
        return np.ones(shape, "uint8"), np.ones(shape, bool)

    from affine import Affine
    from rasterio.features import rasterize
    from scipy.ndimage import distance_transform_edt

    def project(coords):
        if isinstance(coords[0], (int, float)):
            return lonlat_to_merc(*coords)
        return [project(c) for c in coords]

    features = json.loads((_DATA_DIR / area.zones_file).read_text())["features"]
    shapes = [
        ({"type": f["geometry"]["type"], "coordinates": project(f["geometry"]["coordinates"])}, i + 1)
        for i, f in enumerate(features)
    ]
    xmin, _, _, ymax = area.extent
    transform = Affine(area.res, 0, xmin, 0, -area.res, ymax)
    zones = rasterize(shapes, out_shape=shape, transform=transform, fill=0, dtype="uint8")

    # Close the gaps between boroughs (harbour, rivers, bays): grow 2.5 km, shrink 2 km.
    pad = 100
    land = np.pad(zones > 0, pad)
    grown = distance_transform_edt(~land) * 30 <= 2500
    keep = distance_transform_edt(grown) * 30 > 2000
    return zones, keep[pad:-pad, pad:-pad]


def index_values(q: np.ndarray, a: str, b: str) -> np.ndarray:
    ra = dequantize(q[..., BANDS.index(a)])
    rb = dequantize(q[..., BANDS.index(b)])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ra - rb) / (ra + rb)  # 0/0 (both bands black) -> NaN


def histograms(q: np.ndarray, zones: np.ndarray, names: list[dict]) -> dict:
    """Per zone and index, how many pixels fall in each 0.02-wide bin of [-1, 1]."""
    values = {k: index_values(q, a, b) for k, (a, b) in INDICES.items()}
    out = {}
    for i, zone in enumerate(names):
        inside = zones == i + 1
        out[zone["id"]] = {
            k: np.histogram(v[inside & np.isfinite(v)], bins=HIST_BINS, range=(-1, 1))[0].tolist()
            for k, v in values.items()
        }
    return out


# --- building (offline) ------------------------------------------------------
def build(area: Area, year: int) -> tuple[bytes, bytes]:
    """Composite one epoch from source. Returns ``(cube, stats)`` ready to store."""
    from odc.geo.geobox import GeoBox

    epoch = area.epoch(year)
    items = imagery.select_scenes(
        imagery.find_scenes(
            area.lonlat_bounds(), list(epoch.dates), imagery.platforms_for(year)
        ),
        area.max_scenes,
    )
    if not items:
        raise NoDataError(f"No usable Landsat scenes for {area.name} {year}.")
    geobox = GeoBox.from_bbox(
        area.extent, crs="EPSG:3857", shape=(area.size_px, area.size_px), tight=True
    )
    arr, _, _ = imagery.median_composite(items, geobox, legacy=year < imagery.OLI_FIRST_YEAR)
    order = [config.LANDSAT_BANDS.index(_ASSET_NAMES.get(b, b)) for b in BANDS]
    arr = arr[..., order]

    zones, keep = zone_raster(area)
    arr[~keep] = np.nan
    arr[~np.isfinite(arr).all(axis=-1)] = np.nan  # all six bands or none
    if not np.isfinite(arr).any():
        raise NoDataError(f"Landsat scenes for {area.name} {year} are all cloud.")

    q = quantize(arr)
    header = {
        "area": area.id,
        "year": year,
        "width": area.size_px,
        "height": area.size_px,
        "bands": BANDS,
        "sensor": "tm" if year < imagery.OLI_FIRST_YEAR else "oli",
        "satellites": sorted({it.properties["platform"] for it in items}),
        "dates": sorted({it.datetime.date().isoformat() for it in items}),
        "coverage": round(float((q[..., 0] > 0)[keep].mean()), 4),
    }
    stats = {"year": year, "zones": histograms(q, zones, zone_names(area))}
    return pack(q, header), json.dumps(stats, separators=(",", ":")).encode()


# --- storage + serving ---------------------------------------------------------
class NotPreparedError(RuntimeError):
    """The epoch isn't in the cache, and this server may not build it on request."""


@dataclass
class SpectralStore:
    """Reads built epochs from the shared cache backend (building them if allowed)."""

    _locks: dict = field(default_factory=lambda: defaultdict(asyncio.Lock))

    @staticmethod
    def key(area: Area, year: int) -> str:
        return f"spectral-{config.SPECTRAL_CACHE_VERSION}_{area.id}_{year}"

    async def _get(self, area: Area, year: int, suffix: str) -> bytes:
        key = self.key(area, year)
        data = await asyncio.to_thread(cache.backend.get, key + suffix)
        if data is not None:
            return data
        if not config.SPECTRAL_BUILD_ON_REQUEST:
            raise NotPreparedError(f"{area.name} {year} has not been prepared on this server yet.")
        async with self._locks[key]:  # one build per epoch, however many ask
            data = await asyncio.to_thread(cache.backend.get, key + suffix)
            if data is None:
                await self.rebuild(area, year)
                data = await asyncio.to_thread(cache.backend.get, key + suffix)
        return data

    async def rebuild(self, area: Area, year: int) -> None:
        cube, stats = await asyncio.to_thread(build, area, year)
        key = self.key(area, year)
        await asyncio.to_thread(cache.backend.put, key + "_stats", stats)
        await asyncio.to_thread(cache.backend.put, key, cube)  # last: marks it complete

    async def cube(self, area: Area, year: int) -> bytes:
        return await self._get(area, year, "")

    async def stats(self, area: Area) -> list[dict]:
        blobs = await asyncio.gather(*(self._get(area, e.year, "_stats") for e in area.epochs))
        return [json.loads(b) for b in blobs]

    async def _window(self, area: Area, year: int) -> EmbeddingWindow:
        """Unpacked epoch, held in the same byte-budgeted RAM cache as the classifier."""
        key = self.key(area, year)
        async with self._locks["window " + key]:  # a whole class asks at once: unpack it once
            win = cache._hot_get(key)
            if win is None:
                q, _ = await asyncio.to_thread(unpack, await self.cube(area, year))
                xmin, _, _, ymax = area.extent
                win = EmbeddingWindow(np.ascontiguousarray(q), xmin, ymax, area.res, 3857)
                cache._hot_put(key, win)
        return win

    async def series(self, area: Area, points: list[tuple[float, float]]) -> list[list]:
        """Reflectance of each (lat, lon) in every epoch: [point][epoch][band] or None."""
        xmin, _, _, ymax = area.extent
        cells = []
        for lat, lon in points:
            x, y = lonlat_to_merc(lon, lat)
            col, row = math.floor((x - xmin) / area.res), math.floor((ymax - y) / area.res)
            ok = 0 <= row < area.size_px and 0 <= col < area.size_px
            cells.append((row, col) if ok else None)

        out: list[list] = [[] for _ in points]
        for epoch in area.epochs:  # one at a time: a cold NYC epoch is ~15 MB unpacked
            win = await self._window(area, epoch.year)
            for i, cell in enumerate(cells):
                q = win.array[cell] if cell else None
                out[i].append(
                    None if q is None or not q.all() else [round(float(v), 4) for v in dequantize(q)]
                )
        return out


store = SpectralStore()


def describe() -> dict:
    """Everything the frontend needs to know about areas, epochs and bands."""
    areas = []
    for a in AREAS.values():
        west, south, east, north = a.lonlat_bounds()
        xmin, ymin, xmax, ymax = a.extent
        areas.append(
            {
                "id": a.id,
                "name": a.name,
                "season": a.season,
                "bounds": [[south, west], [north, east]],
                "extent": [xmin, ymin, xmax, ymax],
                "size_px": a.size_px,
                "years": [e.year for e in a.epochs],
                "zones": zone_names(a),
                "zones_url": f"data/{a.zones_file}" if a.zones_file else None,
            }
        )
    return {
        "version": config.SPECTRAL_CACHE_VERSION,
        "bands": BANDS,
        "band_edges": BAND_EDGES,
        "indices": INDICES,
        "hist_bins": HIST_BINS,
        "areas": areas,
    }
