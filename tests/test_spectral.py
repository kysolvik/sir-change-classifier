"""Spectral mode ("Explore light"): packing, grid, statistics and endpoints (no network)."""
import asyncio
import gzip
import json
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app import config, imagery, spectral
from tests.test_cache import InMemoryBackend

SIZE = 8
PLANT = [0.03, 0.05, 0.03, 0.45, 0.20, 0.08]
WATER = [0.04, 0.04, 0.02, 0.01, 0.005, 0.005]


def _scene(nodata=True):
    """West half plants, east half water, one missing pixel."""
    arr = np.empty((SIZE, SIZE, 6), "float32")
    arr[:, : SIZE // 2] = PLANT
    arr[:, SIZE // 2 :] = WATER
    if nodata:
        arr[0, 0] = np.nan
    return arr


AREA = spectral.Area(
    id="tiny", name="Tiny", lat=40.0, lon=-74.0, size_px=SIZE, season="always",
    epochs=(spectral.Epoch(1990, ("1990-06-01/1990-09-15",)), spectral.Epoch(2020, ("2020-06-01/2020-09-15",))),
)


# --- packing and grid --------------------------------------------------------
def test_pack_round_trip():
    q = np.random.default_rng(0).integers(0, 256, (SIZE, SIZE + 3, 6), dtype="uint8")
    header = {"width": SIZE + 3, "height": SIZE, "bands": spectral.BANDS}
    back, head = spectral.unpack(spectral.pack(q, header))
    assert head == header
    np.testing.assert_array_equal(back, q)


def test_quantize_keeps_dark_values_precise():
    r = np.array([0.0, 0.02, 0.03, 0.3, 0.6, 1.0], "float32")
    back = spectral.dequantize(spectral.quantize(r))
    assert np.abs(back - r)[:3].max() < 0.001
    assert np.abs(back - r).max() < 0.004
    q = spectral.quantize(np.array([np.nan, -0.1, 1.7]))
    assert q.tolist() == [0, 1, 255]  # no data; clipped to 0 and 1


def test_pixels_are_30_m_on_the_ground():
    for area in spectral.AREAS.values():
        west, south, east, north = area.lonlat_bounds()
        height_m = (north - south) * 111_200
        assert abs(height_m / area.size_px - 30) < 0.3, area.id


def test_mercator_round_trip():
    x, y = spectral.lonlat_to_merc(-73.97, 40.78)
    assert spectral.merc_to_lonlat(x, y) == pytest.approx((-73.97, 40.78))


def test_fill_outside_a_footprint_is_masked():
    # QA 0 is fill the loader can write next to reflectance DN 0; 21824 is "clear".
    qa = np.array([0, 1, 21824, 22280], "uint16")  # fill, fill, clear, cloud
    assert imagery.invalid_mask(qa).tolist() == [True, True, False, True]


def test_histogram_matches_the_index():
    q = spectral.quantize(_scene())
    zones = np.ones((SIZE, SIZE), "uint8")
    hist = spectral.histograms(q, zones, [{"id": "all", "name": "x"}])["all"]
    assert sum(hist["ndvi"]) == SIZE * SIZE - 1  # the missing pixel isn't counted
    green_from = round((0.5 + 1) * spectral.HIST_BINS / 2)  # same arithmetic as the page
    assert sum(hist["ndvi"][green_from:]) == SIZE * SIZE // 2 - 1
    assert sum(hist["ndwi"][spectral.HIST_BINS // 2 :]) == SIZE * SIZE // 2


# --- endpoints ---------------------------------------------------------------
@pytest.fixture
def backend(monkeypatch):
    backend = InMemoryBackend()
    monkeypatch.setattr(main.cache, "backend", backend)
    monkeypatch.setattr(spectral, "AREAS", {"tiny": AREA})
    main.cache.clear_hot()
    main.limiter.reset()
    main.cube_cap._stamps.clear()
    return backend


@pytest.fixture
def built(backend):
    for epoch in AREA.epochs:
        q = spectral.quantize(_scene())
        header = {"year": epoch.year, "width": SIZE, "height": SIZE, "bands": spectral.BANDS}
        stats = {"year": epoch.year, "zones": spectral.histograms(q, np.ones((SIZE, SIZE)), spectral.zone_names(AREA))}
        key = spectral.SpectralStore.key(AREA, epoch.year)
        backend.put(key, spectral.pack(q, header))
        backend.put(key + "_stats", json.dumps(stats).encode())
    return backend


@pytest.fixture
def client():
    with TestClient(main.app) as c:
        yield c


def _point(row, col):
    xmin, _, _, ymax = AREA.extent
    lon, lat = spectral.merc_to_lonlat(xmin + (col + 0.5) * AREA.res, ymax - (row + 0.5) * AREA.res)
    return f"{lat:.6f},{lon:.6f}"


def test_cube_is_served_once_gzipped(built, client):
    r = client.get("/api/spectral/cube/tiny/2020")
    assert r.status_code == 200
    assert r.headers["content-encoding"] == "gzip"
    q, header = spectral.unpack(gzip.compress(r.content))  # the client already undid one gzip
    assert header["year"] == 2020
    np.testing.assert_array_equal(q, spectral.quantize(_scene()))


def test_series_reads_the_clicked_pixel(built, client):
    url = f"/api/spectral/series/tiny?points={_point(3, 1)};{_point(3, 6)};{_point(0, 0)};10,10"
    body = client.get(url).json()
    assert body["years"] == [1990, 2020]
    plant, water, missing, outside = body["series"]
    assert plant[0] == pytest.approx(PLANT, abs=0.004)
    assert water[1] == pytest.approx(WATER, abs=0.004)
    assert missing == [None, None] and outside == [None, None]


def test_stats(built, client):
    epochs = client.get("/api/spectral/stats/tiny").json()["epochs"]
    assert [e["year"] for e in epochs] == [1990, 2020]
    assert len(epochs[0]["zones"]["all"]["ndvi"]) == spectral.HIST_BINS


@pytest.mark.parametrize(
    "path, code",
    [
        ("cube/nowhere/2020", 404),
        ("cube/tiny/2019", 404),
        ("series/tiny?points=", 422),
        ("series/tiny?points=1,2,3", 422),
        ("series/tiny?points=nan,5", 422),
        ("series/tiny?points=" + ";".join(["1,1"] * (config.MAX_SERIES_POINTS + 1)), 422),
    ],
)
def test_bad_requests(built, client, path, code):
    assert client.get(f"/api/spectral/{path}").status_code == code


def test_deployed_server_never_builds(backend, client, monkeypatch):
    def boom(*a):
        raise AssertionError("built on request")

    monkeypatch.setattr(spectral, "build", boom)
    monkeypatch.setattr(config, "SPECTRAL_BUILD_ON_REQUEST", False)
    r = client.get("/api/spectral/cube/tiny/2020")
    assert r.status_code == 503 and "not been prepared" in r.json()["detail"]


def test_concurrent_requests_build_once(backend, monkeypatch):
    calls = []

    def fake_build(area, year):
        calls.append(year)
        return b"cube", b"{}"

    monkeypatch.setattr(spectral, "build", fake_build)
    monkeypatch.setattr(config, "SPECTRAL_BUILD_ON_REQUEST", True)

    async def run():
        store = spectral.SpectralStore()
        return await asyncio.gather(*(store.cube(AREA, 2020) for _ in range(5)))

    assert asyncio.run(run()) == [b"cube"] * 5
    assert calls == [2020]


def test_a_class_opening_through_time_unpacks_each_epoch_once(built, monkeypatch):
    real, calls = spectral.unpack, []
    monkeypatch.setattr(spectral, "unpack", lambda data: calls.append(1) or real(data))

    async def run():
        store = spectral.SpectralStore()
        return await asyncio.gather(*(store.series(AREA, [(40.0, -74.0)]) for _ in range(10)))

    results = asyncio.run(run())
    assert all(r == results[0] for r in results) and len(calls) == len(AREA.epochs)


# --- the lesson's places -----------------------------------------------------
def test_lesson_places_are_inside_their_area_and_years_exist():
    """Editing web/spectral-content.js is encouraged; this catches typos in it."""
    text = (main.WEB_DIR / "spectral-content.js").read_text()
    text = text[text.index("const AREA_CONTENT") : text.index("const EXIT_QUESTIONS")]
    parts = re.split(r"\n  (nyc|rondonia|quebec): \{\n", text)[1:]
    assert parts[::2] == list(spectral.AREAS)
    for area_id, block in zip(parts[::2], parts[1::2]):
        area = spectral.AREAS[area_id]
        west, south, east, north = area.lonlat_bounds()
        spots = re.findall(r"lat: (-?[\d.]+), lon: (-?[\d.]+)", block)
        assert len(spots) > 8
        for lat, lon in spots:
            assert south < float(lat) < north and west < float(lon) < east, (area_id, lat, lon)
        years = {e.year for e in area.epochs}
        used = re.findall(r"(?:years|compare): \[(\d+), (\d+)\]", block)
        used += [(y, y) for y in re.findall(r"(?:quizYear|\byear): (\d{4})\b(?!\.)", block)]
        assert {int(y) for pair in used for y in pair} <= years, area_id


def test_every_investigation_has_years_to_open():
    """Each one needs `years: [before, after]` or a single `year`; with neither, the button does nothing."""
    text = (main.WEB_DIR / "spectral-content.js").read_text()
    cases = re.findall(r"\n        title: (.*?)\n        answer:", text, flags=re.S)
    assert len(cases) >= 10
    for case in cases:
        top = case.split("pins:")[0]
        assert re.search(r"\byears: \[\d{4}, \d{4}\]|\byear: \d{4}\b", top), case[:60]


def test_homepage_is_explore_light_and_both_modes_link_to_each_other():
    with TestClient(main.create_app()) as client:
        home, classifier = client.get("/"), client.get("/classifier.html")
        assert "<h1>Explore light</h1>" in home.text and "<h1>Land Cover Classifier</h1>" in classifier.text
        for page in (home, classifier):
            links = re.findall(r'<a href="([^"]+)"', page.text.split("</nav>")[0])
            assert links == ["./", "classifier.html"]
