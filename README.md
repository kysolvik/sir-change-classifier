# sir-change-classifier

An interactive web tool that lets students experiment with remote-sensing
land-cover classification. A student picks a small study area, drops a handful
of labelled points for their own custom classes (water, forest, urban, …), and
the tool trains a simple classifier on **AlphaEarth Foundations satellite
embeddings** and paints the classification over the map. A year slider re-applies
the *same* trained model to any year from **2017–2025**.

No accounts, no rigid class list — inspired by Google Earth's experimental
classifier, built for a classroom.

## How it works

* **Embeddings.** [AlphaEarth Foundations](https://source.coop/tge-labs/aef) publishes
  64-band annual embeddings (10 m, 2017–2025) as int8 Cloud-Optimized GeoTIFFs on
  Source Cooperative. Each pixel is a unit vector in a space that is *consistent
  across years*, which is exactly what makes "train on one year, apply to another"
  valid and lets a few points per class separate cleanly.
* **Backend** (`app/`, FastAPI). Stateless: every `/classify` request carries its
  points and both years. It reads the embedding window for the box (via
  [`aef-loader`](https://pypi.org/project/aef-loader/)), samples the training
  points, fits a scikit-learn random forest (or KNN), applies it to the target
  year, and returns a colourised PNG overlay + stats. The only expensive step —
  reading a window — is cached and shared across all users.
* **Frontend** (`web/`, Leaflet + vanilla JS). Esri World Imagery basemap (free,
  no key), study-area picker, custom-class manager, click-to-label points, a
  year slider, and an opacity control. Projects persist to `localStorage` and can
  be exported/imported as JSON.

See `app/embeddings.py` for the notes learned about the data (multi-tile
mosaicking, the bottom-up y-axis, the int8 dequantization).

### Raw Landsat (second feature source, 1984–2025)

On the example places, students can switch **Features** to **Landsat bands**: six
raw surface-reflectance bands (blue, green, red, NIR, SWIR1, SWIR2) at 30 m,
from annual cloud-masked median composites (`app/imagery.py`) of USGS Collection 2
Level-2 scenes via Microsoft Planetary Computer. This reaches back to **1984**:

* **Sensors by year:** 2013+ uses Landsat 8/9 OLI. 1984–2012 uses Landsat 4/5 TM
  and Landsat 7 ETM+. After Landsat 7's scan-line failure (2003-05-31) its
  striped scenes only fill in behind Landsat 5, and 2012 (Landsat 7 only) takes
  twice the scenes so the stripes average out.
* **Comparing features:** *Compare feature types* (step 4) cross-validates the
  same classifier on every source using the same points and folds
  (`POST /api/evaluate`), overall and per class.
* **Imagery view:** step 3's *Background imagery* overlays the Landsat composite
  for any year (natural colour, false colour, SWIR) on the Esri basemap
  (`GET /api/imagery`), so students can label on the year they train on.

Compositing takes ~15–25 s per (place, year), so Landsat is **preset-only** by
default and the composites are **built offline** by the warm job (below). Adding
another source (e.g. raw Sentinel-2) means a reader in `app/cache.py` and an
entry in `config.FEATURE_SOURCES`; the API and UI are driven by that table.

### Explore light (the introductory mode and homepage, `index.html`)

A guided lesson to use *before* the classifier. Students click a pixel and see how much
of each Landsat band it reflects, build NDVI and NDWI from two bands, and watch both
change. Six steps: the spectrum, spectral signatures (with a mystery-pixel quiz), false
colour, indices and cutoffs, change over time (with investigations), and written answers
they can download. **Start over** clears everything saved in the browser, for the next student. The order follows Knudby's
[*Remote Sensing*](https://geo.libretexts.org/Bookshelves/Geography_(Physical)/Remote_Sensing_(Knudby)).

* **Three fixed areas:** New York City (1985–2025, every 5 years), Rondônia
  (1985–2025) and the 2023 Québec fire near Lebel-sur-Quévillon (1985–2026, yearly from 2022).
* **Same season every time.** Annual composites mix seasons and make NYC look like it is
  greening, so these use summer (or dry-season) scenes only. See `app/spectral.py`.
* **The browser does the math.** The server sends each area + year once as a packed array
  of all six bands (2–6 MB, cached); spectra, indices, cutoffs and change maps are
  computed on the student's machine.
* **Edit the lesson** in `web/spectral-content.js`: places, quiz pixels, investigations,
  questions. `uv run pytest tests/test_spectral.py` catches coordinates outside an area
  and years that don't exist.
* **NDWI means two things.** Here it is green vs NIR (McFeeters 1996, open water). Knudby
  uses the name for NIR vs SWIR (Gao 1996, water in leaves), which this page leaves out.

Build the data once (27 area-years, ~20 min, ~100 MB); locally it is also built on first use:

```bash
uv run python -m scripts.warm_cache --source spectral      # add --area nyc, --years 2025 or --force
```

## Run locally

```bash
uv sync
uv run uvicorn app.main:app --reload      # http://127.0.0.1:8000
```

The homepage is Explore light. For the classifier, choose **Classify land cover**
(`/classifier.html`), pick a preset (or type a lat/lon), add ~5 points per class, and
click **Train & classify**. The first look at a new area takes ~10–40 s while the
embeddings are fetched; after that it is cached and fast.

## Testing

```bash
uv run pytest                 # fast offline suite (data source is stubbed)
uv run pytest -m live         # tests that read the REAL sources (network, ~4 min)
```

## Configuration (environment variables)

| Variable | Default | Purpose |
|----------|---------|---------|
| `BOX_SIZE_KM` | `10` | Study-area size (100 km²). Shrink if performance demands. |
| `GRID_SNAP_M` | `1000` | Snap free-entry boxes to this grid so nearby entries share a cache entry. |
| `GCS_CACHE_BUCKET` | *(unset)* | Shared persistent cache bucket. If unset, falls back to `DISK_CACHE_DIR`. |
| `DISK_CACHE_DIR` | `/tmp/aef_cache` | Local persistent cache when no GCS bucket is set. |
| `AEF_INDEX_DIR` | `/tmp/aef_index` | Where aef-loader stores its tile index. |
| `COLD_FETCH_CONCURRENCY` | `4` | Max simultaneous cold reads from the source. |
| `INPROC_CACHE_SIZE` | `6` | RAM budget per process for hot windows, in 10 km AEF windows (~64 MB each). Landsat windows are ~2.7 MB. |
| `LANDSAT_ANY_AREA` | `0` | `1` offers Landsat everywhere, not just presets (each new box+year composites on request). |
| `LANDSAT_MAX_SCENES` / `LANDSAT_CLOUD_MAX` / `LANDSAT_RES_M` | `12` / `40` / `30` | Compositing knobs. |
| `LANDSAT_LOAD_THREADS` | `16` | Parallel scene reads per composite (~15 s vs ~90 s single-threaded). |
| `LANDSAT_HARMONIZE` | `0` | `1` applies the Roy et al. (2016) TM/ETM+→OLI adjustment (pre-collection coefficients; experimental). |
| `IMAGERY_RATE_LIMIT` | `600/minute` | Per-IP limit on `/api/imagery` and Explore light data (cheap once cached; students flip years fast). |
| `RATE_LIMIT` | `60/minute` | Per-IP limit on `/classify` and `/compare` (a classroom behind one NAT shares an IP). |
| `RATE_LIMIT_DEFAULT` | `1500/minute` | Per-IP limit on every path, static files included (one page load is ~12 requests, and a whole school shares an IP). |
| `CLASSIFY_CONCURRENCY` | `1` | Classifier jobs running at once per worker process; the rest wait. Bounds memory; more is not faster. |
| `GLOBAL_CLASSIFY_PER_HOUR` | `150` | Classify+compare calls per worker process per hour, all IPs combined; beyond it the API returns 503. |
| `SPECTRAL_BUILD_ON_REQUEST` | `1` locally, `0` with a GCS cache | Whether Explore light may build a missing area-year on request (~1 min, >1 GB RAM for NYC). |
| `GLOBAL_CUBES_PER_HOUR` | `1000` | Explore light downloads per worker process per hour, all IPs combined (a class of 25 uses ~500). |
| `MAX_CLASSES` / `MAX_POINTS` | `12` / `500` | Request guard rails. |
| `DEFAULT_CLASSIFIER` | `rf` | `rf` (random forest) or `knn`. |
| `RF_N_ESTIMATORS` | `50` | Trees in the random forest; prediction time scales with it (~3.5 s per 10 km window on 2 vCPU). |
| `WEB_CONCURRENCY` | `2` | gunicorn workers (Docker). |

## Deploy (Google Cloud Run)

```bash
gcloud auth login && gcloud auth application-default login   # once
PROJECT=solvik-montero-sir ./scripts/deploy.sh                 # first deploy & every update
GCS_CACHE_BUCKET=solvik-montero-sir-aef-cache uv run python -m scripts.warm_cache   # once
# Landsat for every preset and year (~252 composites, ~1 h serially):
GCS_CACHE_BUCKET=solvik-montero-sir-aef-cache uv run python -m scripts.warm_cache --source landsat --all-years
# Explore light (27 area-years, ~20 min). Required: a deployed server never builds these itself.
GCS_CACHE_BUCKET=solvik-montero-sir-aef-cache uv run python -m scripts.warm_cache --source spectral
```

Warm Landsat **before** students use it: an unwarmed (preset, year) composites
on the request path, which is slow (~15–25 s) and costs Cloud Run CPU. The total is
bounded, though: each of the 252 (preset, year) pairs is built at most once.

`scripts/deploy.sh` is idempotent. It enables the APIs, creates the GCS cache bucket and a
service account that can only touch that bucket, then builds and deploys from source. On the
first run it also sets up a billing budget and a request-flood alert. On redeploys, set
`SKIP_ALERTS=1` to skip that part. You can override `REGION`, `SERVICE`, `MAX_INSTANCES`,
`MIN_INSTANCES`, `CONCURRENCY`, `BUDGET_USD` and `ALERT_EMAIL`.

## Using it at a school

School laptops often run a web filter. Before class, open **`/check.html`** on a student
laptop, signed in as a student, on the classroom wifi: it shows what works and which address
to ask the school's tech contact to allow. Explore light only needs this site itself. The
satellite photos behind the maps come from `server.arcgisonline.com`; the classifier relies on
them and also looks up photo dates at `services.arcgisonline.com`.

On a class day, keep one instance awake so the first student doesn't wait, and undo it after:

```bash
gcloud run services update sir-classifier --region us-east1 --project solvik-montero-sir --min-instances 1   # then 0
```

## Data & licensing

* AlphaEarth Foundations Satellite Embedding dataset — produced by Google and
  Google DeepMind, **CC-BY 4.0**, accessed via Source Cooperative.
* Landsat Collection 2 Level-2 — courtesy of the U.S. Geological Survey (public
  domain), accessed via Microsoft Planetary Computer.
* Optional harmonisation: Roy, D.P. et al. (2016), "Characterization of Landsat-7 to
  Landsat-8 reflective wavelength and normalized difference vegetation index
  continuity", *Remote Sensing of Environment* 185, 57–70.
* Basemap: Esri World Imagery (attribution required; no API key).
