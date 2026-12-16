"use strict";
// "Explore light": click a pixel, see its spectrum, turn bands into indices, watch change.
// The server sends the reflectance of every pixel (app/spectral.py); everything drawn on
// the map is computed here. Lesson text is in index.html and spectral-content.js.

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
const STORE_KEY = "sir-spectral-state";
const BANDS = {
  blue: { short: "Blue", label: "Blue", color: "#2b62e3" },
  green: { short: "Green", label: "Green", color: "#1f8a3b" },
  red: { short: "Red", label: "Red", color: "#d0342c" },
  nir: { short: "NIR", label: "Near infrared", color: "#7b3fa0" },
  swir1: { short: "SWIR 1", label: "Shortwave infrared 1", color: "#94591d" },
  swir2: { short: "SWIR 2", label: "Shortwave infrared 2", color: "#5d4a3f" },
};
// Pins keep their letter and color for life; the order is colorblind-checked.
const SLOTS = [
  { letter: "A", color: "#257de0" },
  { letter: "B", color: "#f47230" },
  { letter: "C", color: "#00b894" },
  { letter: "D", color: "#f2a600" },
  { letter: "E", color: "#ee7fac" },
];
const MIXES = [
  { id: "natural", label: "Natural color", sub: "red, green, blue: what your eyes would see", rgb: ["red", "green", "blue"] },
  { id: "false", label: "False color: plants", sub: "near infrared shown as red", rgb: ["nir", "red", "green"] },
  { id: "swir", label: "False color: burns and buildings", sub: "shortwave infrared shown as red", rgb: ["swir2", "nir", "red"] },
];
const BAND_SCALE_MAX = 0.5; // single-band pictures: one scale for every band
const GAMMA = 1 / 1.6; // same brightening as the classifier's imagery view
const GRADIENTS = {
  // Light-to-dark green above zero; gray below, where there is no plant signal.
  ndvi: { lo: -0.2, hi: 0.9, stops: [[-0.2, "#8f979f"], [0, "#f3efe2"], [0.2, "#dfe3ad"], [0.4, "#a3cb7c"], [0.6, "#4fa04b"], [0.75, "#1f7337"], [0.9, "#063f20"]] },
  ndwi: { lo: -0.8, hi: 0.8, stops: [[-0.8, "#d9d4c7"], [0, "#f5f4ef"], [0.15, "#a9cdf0"], [0.4, "#3f8fe0"], [0.8, "#0b3a82"]] },
};
const DIFF = { lo: -0.6, hi: 0.6, flat: 0.1, water: "#aebccb", stops: [[-0.6, "#6b3b05"], [-0.3, "#c48a3a"], [-0.1, "#eee6d8"], [0, "#f5f5f5"], [0.1, "#dcece9"], [0.3, "#4fa99e"], [0.6, "#01463f"]] };

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
const CUTOFFS = { ndvi: 0.5, ndwi: 0 }; // where each slider starts
const state = {
  area: "nyc",
  year: null,
  step: 1,
  tab: "spectrum",
  view: { kind: "mix", rgb: ["red", "green", "blue"] }, // or {kind:"band",band} | {kind:"index"} | {kind:"diff"}
  index: "ndvi",
  threshold: { ...CUTOFFS },
  paint: false,
  yearA: null,
  yearB: null,
  pins: {}, // area id -> [{slot, lat, lon, name}]
  selected: null, // slot of the selected pin
  answers: {}, // prediction id -> option number
  exit: {}, // exit question id -> text
};

let config = null;
let map, photoLayer, boxLayer, zoneLayer, overlay, pixelLayer, pinLayer;
let cube = null; // the epoch on the map
let diffCubes = null; // [A, B] while the change map is shown
let quiz = null; // {items, i, score, picked}

const $ = (id) => document.getElementById(id);
const area = () => config.areas.find((a) => a.id === state.area);
const content = () => AREA_CONTENT[state.area];
const pins = () => (state.pins[state.area] ||= []);

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
init();

async function init() {
  try {
    config = await withRetry(async () => (await get("/api/spectral/config")).json());
  } catch (e) {
    return status("Could not reach the server. Reload the page to try again.", true);
  }
  restore();
  setupMap();
  buildStatic();
  await setArea(state.area, state.year);
}

let startingOver = false;
function persist() {
  if (startingOver) return;
  try { localStorage.setItem(STORE_KEY, JSON.stringify(state)); } catch (e) {}
}
function restore() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY));
    for (const k of Object.keys(state)) if (saved && saved[k] != null) state[k] = saved[k];
  } catch (e) {}
  if (!config.areas.some((a) => a.id === state.area)) state.area = config.areas[0].id;
  // Saved by an older version of the page, which had more indices and tabs.
  if (!INDEX_CONTENT[state.index]) state.index = "ndvi";
  if (!["spectrum", "time"].includes(state.tab)) state.tab = "spectrum";
}
// Back to a fresh page, for a new student or a second try.
function startOver() {
  if (!confirm("Start the lesson over?\n\nThis clears your pins, predictions and written answers. Download your notes first (step 6) if you want to keep them.")) return;
  startingOver = true; // a year still loading must not save the old state again
  try { localStorage.removeItem(STORE_KEY); } catch (e) {}
  history.scrollRestoration = "manual";
  location.reload();
}

// ---------------------------------------------------------------------------
// Data: epochs ("cubes") of six-band reflectance
// ---------------------------------------------------------------------------
const cubes = new Map(); // "area/year" -> Promise<cube>, least recently used first
const CUBES_KEPT = 4; // ~15 MB each for NYC once unpacked

// Stored byte -> reflectance (see app/spectral.py quantize()); 0 means no data.
const REFLECTANCE = Float32Array.from({ length: 256 }, (_, q) => (q ? ((q - 1) / 254) ** 2 : NaN));

function loadCube(areaId, year) {
  const key = `${areaId}/${year}`;
  let promise = cubes.get(key);
  cubes.delete(key);
  if (!promise) {
    promise = fetchCube(areaId, year);
    promise.catch(() => cubes.delete(key));
  }
  cubes.set(key, promise); // most recent last
  while (cubes.size > CUBES_KEPT) cubes.delete(cubes.keys().next().value);
  return promise;
}

async function fetchCube(areaId, year) {
  const info = config.areas.find((a) => a.id === areaId);
  const n = info.size_px ** 2;
  const raw = await withRetry(
    () => downloadCube(info, year, n * config.bands.length),
    () => status(`Having trouble loading ${info.name} ${year}. Trying again…`),
  );

  const headLen = new DataView(raw.buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(raw.subarray(4, 4 + headLen)));
  const data = raw.subarray(4 + headLen);
  // Each row was stored as the difference from the row above.
  const w = header.width;
  for (let b = 0; b < header.bands.length; b++) {
    const plane = data.subarray(b * n, (b + 1) * n);
    for (let i = w; i < n; i++) plane[i] += plane[i - w];
  }
  const planes = {};
  header.bands.forEach((name, b) => { planes[name] = data.subarray(b * n, (b + 1) * n); });
  return { area: areaId, year, header, planes, size: w };
}

async function downloadCube(info, year, total) {
  const r = await get(`/api/spectral/cube/${info.id}/${year}?v=${config.version}`);

  // Read in chunks so a slow connection shows progress.
  const reader = r.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    progress(`${info.name} ${year}`, Math.min(99, Math.round((100 * got) / total)));
  }
  // Cut off early, or a web filter's "blocked" page instead of the map.
  if (got <= total) throw new Error("the map data arrived incomplete. Check the connection and pick the year again.");
  const raw = new Uint8Array(got);
  let at = 0;
  for (const c of chunks) { raw.set(c, at); at += c.length; }
  return raw;
}

// Web Mercator, matching the grid the server built.
const EARTH = 6378137;
function cellAt(info, lat, lon) {
  const [xmin, , , ymax] = info.extent;
  const res = (info.extent[2] - xmin) / info.size_px;
  const x = (EARTH * lon * Math.PI) / 180;
  const y = EARTH * Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
  const col = Math.floor((x - xmin) / res), row = Math.floor((ymax - y) / res);
  return col >= 0 && row >= 0 && col < info.size_px && row < info.size_px ? { row, col } : null;
}
function cellBounds(info, { row, col }) {
  const [xmin, , , ymax] = info.extent;
  const res = (info.extent[2] - xmin) / info.size_px;
  const lon = (c) => (((xmin + c * res) / EARTH) * 180) / Math.PI;
  const lat = (r) => ((2 * Math.atan(Math.exp((ymax - r * res) / EARTH)) - Math.PI / 2) * 180) / Math.PI;
  return [[lat(row + 1), lon(col)], [lat(row), lon(col + 1)]];
}
function valuesAt(c, lat, lon) {
  const cell = cellAt(area(), lat, lon);
  if (!cell || !c || c.area !== state.area) return null;
  const i = cell.row * c.size + cell.col;
  if (!c.planes[config.bands[0]][i]) return null; // no data / outside the city
  return config.bands.map((b) => REFLECTANCE[c.planes[b][i]]);
}

// ---------------------------------------------------------------------------
// Indices
// ---------------------------------------------------------------------------
function indexDef(id = state.index) {
  const [a, b] = config.indices[id];
  return { ...INDEX_CONTENT[id], id, a, b };
}
function indexOf(values, def = indexDef()) {
  const a = values[config.bands.indexOf(def.a)], b = values[config.bands.indexOf(def.b)];
  return a + b > 0 ? (a - b) / (a + b) : 0;
}
// Every possible (byte a, byte b) pair -> index value, so a map is one lookup per pixel.
function indexTable() {
  const t = new Float32Array(65536);
  for (let a = 0; a < 256; a++) {
    for (let b = 0; b < 256; b++) {
      const ra = REFLECTANCE[a], rb = REFLECTANCE[b];
      t[a * 256 + b] = a && b ? (ra + rb > 0 ? (ra - rb) / (ra + rb) : 0) : NaN;
    }
  }
  return t;
}
const INDEX_TABLE = indexTable();

function hexRgb(h) { return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); }
function colorAt(stops, v) {
  if (v <= stops[0][0]) return hexRgb(stops[0][1]);
  for (let i = 1; i < stops.length; i++) {
    if (v <= stops[i][0]) {
      const [v0, c0] = stops[i - 1], [v1, c1] = stops[i];
      const f = (v - v0) / (v1 - v0), a = hexRgb(c0), b = hexRgb(c1);
      return a.map((x, k) => Math.round(x + f * (b[k] - x)));
    }
  }
  return hexRgb(stops[stops.length - 1][1]);
}
const packRgb = ([r, g, b]) => (255 << 24) | (b << 16) | (g << 8) | r; // canvas byte order

// ---------------------------------------------------------------------------
// Map
// ---------------------------------------------------------------------------
// An image overlay backed by a canvas we repaint in place (no PNG round trip).
const CanvasOverlay = L.ImageOverlay.extend({
  _initImage() {
    const c = (this._image = this._url);
    L.DomUtil.addClass(c, "leaflet-image-layer pixelated");
    if (this._zoomAnimated) L.DomUtil.addClass(c, "leaflet-zoom-animated");
  },
});

function setupMap() {
  map = L.map("map", { minZoom: 3, maxZoom: 18, zoomControl: true }).setView([40.7, -73.98], 11);
  const esri = "https://server.arcgisonline.com/ArcGIS/rest/services/";
  photoLayer = L.tileLayer(esri + "World_Imagery/MapServer/tile/{z}/{y}/{x}", {
    maxZoom: 19,
    attribution: "Landsat: USGS. Photo &copy; Esri, Maxar, Earthstar Geographics, and the GIS User Community",
  }).addTo(map);
  for (const [name, z] of [["landsat", 250], ["labels", 420]]) {
    map.createPane(name).style.zIndex = z;
    map.getPane(name).style.pointerEvents = "none";
  }
  L.tileLayer(esri + "Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}", {
    maxZoom: 19, pane: "labels",
  }).addTo(map);
  pixelLayer = L.layerGroup().addTo(map);
  pinLayer = L.layerGroup().addTo(map);

  map.on("click", (e) => addPin(e.latlng.lat, e.latlng.lng));
  new ResizeObserver(() => { map.invalidateSize(); renderDock(); }).observe($("stage"));
}

async function setArea(id, year) {
  const changed = id !== state.area, moved = changed || !overlay;
  state.area = id;
  const a = area();
  if (!a.years.includes(year)) year = a.years[a.years.length - 1];
  if (changed || !a.years.includes(state.yearA) || !a.years.includes(state.yearB)) [state.yearA, state.yearB] = content().compare;
  if (!pins().some((p) => p.slot === state.selected)) state.selected = pins().length ? pins()[0].slot : null;
  if (moved) {
    stopQuiz();
    if (overlay) { overlay.remove(); overlay = null; }
    if (zoneLayer) { zoneLayer.remove(); zoneLayer = null; }
    if (boxLayer) { boxLayer.remove(); boxLayer = null; }
    map.fitBounds(a.bounds, { animate: false });
    if (id === "nyc") map.setView([40.728, -73.96], 12, { animate: false }); // start on the city's middle
    if (a.zones_url) {
      fetch(a.zones_url).then((r) => r.json()).then((g) => {
        if (state.area !== id) return;
        zoneLayer = L.geoJSON(g, { interactive: false, style: { color: "#fff", weight: 1.2, opacity: 0.75, fill: false } }).addTo(map);
      }).catch(() => {});
    } else {
      boxLayer = L.rectangle(a.bounds, { color: "#ffd400", weight: 2, dashArray: "6", fill: false, interactive: false }).addTo(map);
    }
  }
  renderArea();
  await setYear(year);
}

async function setYear(year) {
  state.year = year;
  const wanted = state.area;
  if (state.view.kind === "diff") return showDiff();
  renderYears();
  try {
    const c = await loadCube(wanted, year);
    if (state.area !== wanted || state.year !== year) return; // moved on meanwhile
    cube = c;
    hideStatus();
  } catch (e) {
    return status(`Couldn’t load ${year}: ${e.message}`, true);
  }
  repaint();
  renderAll();
}

function setView(view) {
  const wasDiff = state.view.kind === "diff";
  state.view = view;
  if (view.kind === "diff") return showDiff();
  if (wasDiff) return setYear(state.year);
  repaint();
  renderAll();
}

async function showDiff() {
  const { area: id, yearA, yearB } = state;
  renderYears();
  try {
    const pair = await Promise.all([loadCube(id, yearA), loadCube(id, yearB)]);
    if (state.area !== id || state.yearA !== yearA || state.yearB !== yearB || state.view.kind !== "diff") return;
    diffCubes = pair;
    cube = pair[1]; // clicks and the spectrum read the "after" year
    hideStatus();
  } catch (e) {
    return status(`Couldn’t load the two years: ${e.message}`, true);
  }
  repaint();
  renderAll();
}

// --- painting ----------------------------------------------------------------
function repaint() {
  if (!cube || cube.area !== state.area) return;
  const size = cube.size, n = size * size;
  if (!overlay) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    overlay = new CanvasOverlay(canvas, area().bounds, { pane: "landsat", interactive: false, opacity: $("opacity").value / 100 }).addTo(map);
  }
  const ctx = overlay.getElement().getContext("2d");
  const image = ctx.createImageData(size, size);
  const px = new Uint32Array(image.data.buffer);
  const v = state.view;

  if (v.kind === "band" || v.kind === "mix") {
    const rgb = v.kind === "band" ? [v.band, v.band, v.band] : v.rgb;
    const luts = rgb.map((b) => {
      const max = v.kind === "band" ? BAND_SCALE_MAX : ["red", "green", "blue"].includes(b) ? content().naturalMax : 0.5;
      return Uint8Array.from({ length: 256 }, (_, q) => (q ? Math.round(255 * Math.min(1, REFLECTANCE[q] / max) ** GAMMA) : 0));
    });
    const [r, g, b] = rgb.map((name) => cube.planes[name]);
    for (let i = 0; i < n; i++) if (r[i]) px[i] = (255 << 24) | (luts[2][b[i]] << 16) | (luts[1][g[i]] << 8) | luts[0][r[i]];
  } else if (v.kind === "index") {
    const def = indexDef();
    const t = state.threshold[state.index];
    const { stops } = GRADIENTS[state.index];
    const lut = new Uint32Array(65536);
    const on = packRgb(hexRgb(def.paint));
    for (let k = 0; k < 65536; k++) {
      const val = INDEX_TABLE[k];
      if (Number.isNaN(val)) continue;
      lut[k] = state.paint ? (val >= t ? on : 0) : packRgb(colorAt(stops, val));
    }
    const a = cube.planes[def.a], b = cube.planes[def.b], green = cube.planes.green;
    const gray = Uint32Array.from({ length: 256 }, (_, q) => {
      const s = Math.round(60 + 170 * Math.min(1, (REFLECTANCE[q] || 0) / 0.3) ** GAMMA);
      return packRgb([s, s, s]);
    });
    // "Paint" mode: pixels that miss the cutoff fade to a gray picture.
    for (let i = 0; i < n; i++) if (a[i]) px[i] = lut[a[i] * 256 + b[i]] || gray[green[i]];
  } else {
    const def = indexDef();
    const [A, B] = diffCubes;
    const a1 = A.planes[def.a], b1 = A.planes[def.b], a2 = B.planes[def.a], b2 = B.planes[def.b];
    const lut = Uint32Array.from({ length: 801 }, (_, k) => packRgb(colorAt(DIFF.stops, (k - 400) / 200)));
    const isWater = waterTest(A, B), water = packRgb(hexRgb(DIFF.water));
    for (let i = 0; i < n; i++) {
      if (!a1[i] || !a2[i]) continue;
      if (isWater(i)) px[i] = water;
      else {
        const d = INDEX_TABLE[a2[i] * 256 + b2[i]] - INDEX_TABLE[a1[i] * 256 + b1[i]];
        px[i] = lut[Math.round(d * 200) + 400];
      }
    }
  }
  ctx.putImageData(image, 0, 0);
}

// Open water in both years. Its bands are all near zero, so any index of them is mostly
// noise (waves, haze): the change map draws it flat and the totals leave it out.
function waterTest(A, B) {
  const g1 = A.planes.green, n1 = A.planes.nir, g2 = B.planes.green, n2 = B.planes.nir;
  return (i) => g1[i] > n1[i] && g2[i] > n2[i]; // i.e. NDWI > 0
}

// ---------------------------------------------------------------------------
// Pins
// ---------------------------------------------------------------------------
function addPin(lat, lon, name, focusTab = true) {
  if (quiz) stopQuiz();
  const values = valuesAt(cube, lat, lon);
  if (!values) return status(cube ? "No Landsat data there. Click inside the colored area." : "Still loading…", true);
  const b = cellBounds(area(), cellAt(area(), lat, lon));
  const list = pins();
  const here = list.find((p) => p.lat > b[0][0] && p.lat < b[1][0] && p.lon > b[0][1] && p.lon < b[1][1]);
  if (here) { // already pinned: just select it
    state.selected = here.slot;
  } else {
    let slot = SLOTS.findIndex((_, i) => !list.some((p) => p.slot === i));
    if (slot < 0) { // all five in use: move the selected one
      slot = state.selected ?? 0;
      list.splice(list.findIndex((p) => p.slot === slot), 1);
      status(`Five pins is the most, so pin ${SLOTS[slot].letter} moved here.`);
      setTimeout(hideStatus, 2500);
    }
    const p = { slot, lat: (b[0][0] + b[1][0]) / 2, lon: (b[0][1] + b[1][1]) / 2, name: name || null };
    list.push(p);
    list.sort((x, y) => x.slot - y.slot);
    state.selected = slot;
  }
  if (focusTab && state.step <= 2) state.tab = "spectrum";
  renderPins();
  renderDock();
  renderLegend();
  persist();
}

function removePin(slot) {
  state.pins[state.area] = pins().filter((p) => p.slot !== slot);
  if (state.selected === slot) state.selected = pins().length ? pins()[0].slot : null;
  renderPins(); renderDock(); renderLegend(); persist();
}

function selectPin(slot, pan) {
  state.selected = slot;
  const p = pins().find((q) => q.slot === slot);
  if (pan && p && !map.getBounds().contains([p.lat, p.lon])) map.panTo([p.lat, p.lon]);
  renderPins(); renderDock(); renderLegend(); persist();
}

const pinName = (p) => p.name || `Pixel ${SLOTS[p.slot].letter}`;

function renderPins() {
  pixelLayer.clearLayers();
  pinLayer.clearLayers();
  const box = $("pin-list");
  box.replaceChildren();
  for (const p of pins()) {
    const { letter, color } = SLOTS[p.slot];
    const sel = p.slot === state.selected;
    L.rectangle(cellBounds(area(), cellAt(area(), p.lat, p.lon)), {
      color: "#fff", weight: 3, fill: false, interactive: false,
    }).addTo(pixelLayer);
    L.rectangle(cellBounds(area(), cellAt(area(), p.lat, p.lon)), {
      color, weight: 1.5, fill: false, interactive: false,
    }).addTo(pixelLayer);
    const icon = L.divIcon({
      className: "", iconSize: [22, 22], iconAnchor: [11, 34],
      html: `<div class="pin-label${sel ? " sel" : ""}" style="--c:${color}">${letter}</div>`,
    });
    const m = L.marker([p.lat, p.lon], { icon, title: pinName(p), zIndexOffset: sel ? 500 : 0 }).addTo(pinLayer);
    m.on("click", (e) => { L.DomEvent.stopPropagation(e); selectPin(p.slot); });

    box.append(el("span", { className: "pin-chip" + (sel ? " sel" : ""), style: `--c:${color}`, onclick: () => selectPin(p.slot, true) },
      el("b", {}, letter), el("span", {}, pinName(p)),
      el("button", {
        className: "pin-x", type: "button", title: `Remove pin ${letter}`, "aria-label": `Remove pin ${letter}`,
        onclick: (e) => { e.stopPropagation(); removePin(p.slot); },
      }, "×")));
  }
}

async function visit(place) {
  if (place.year && place.year !== state.year && state.view.kind !== "diff") await setYear(place.year);
  map.setView([place.lat, place.lon], place.zoom || 14, { animate: false });
  addPin(place.lat, place.lon, place.name);
}

// ---------------------------------------------------------------------------
// Toolbar, legend
// ---------------------------------------------------------------------------
function renderArea() {
  $("area-tabs").replaceChildren(...config.areas.map((a) =>
    el("button", {
      type: "button", className: a.id === state.area ? "on" : "", "aria-pressed": a.id === state.area,
      onclick: () => a.id !== state.area && setArea(a.id, null),
    }, AREA_CONTENT[a.id].tab)));
  $("season-note").textContent = `Here we only use ${area().season}.`;
  for (const k of ["a", "b"]) {
    const sel = $("year-" + k);
    sel.replaceChildren(...area().years.map((y) => el("option", { value: y }, String(y))));
  }
  renderPlaces();
  renderQuiz();
  renderCases();
  renderPins();
}

function renderYears() {
  const diff = state.view.kind === "diff";
  $("year-pills").replaceChildren(...area().years.map((y) =>
    el("button", {
      type: "button",
      className: (diff ? y === state.yearA || y === state.yearB : y === state.year) ? "on" : "",
      "aria-pressed": y === state.year,
      title: diff ? "Show this year" : "",
      onclick: () => {
        if (state.view.kind === "diff") state.view = { kind: "index" };
        setYear(y);
      },
    }, String(y))));
}

function renderLegend() {
  const box = $("legend-box");
  if (!cube) return box.replaceChildren();
  const v = state.view;
  const when = v.kind === "diff" ? "" : ` · ${cube.year}`;
  const ramp = (stops, lo, hi, marks = [], ticks = []) => {
    const c = el("canvas", { width: 270, height: 1 });
    const ctx = c.getContext("2d");
    for (let i = 0; i < 270; i++) {
      ctx.fillStyle = `rgb(${colorAt(stops, lo + ((hi - lo) * i) / 269).join()})`;
      ctx.fillRect(i, 0, 1, 1);
    }
    return el("div", { className: "ramp" }, c,
      marks.map((m) => el("span", { className: "mark", style: `left:${Math.max(0, Math.min(100, ((m.v - lo) / (hi - lo)) * 100))}%;--c:${m.color}` })),
      el("div", { className: "ticks" }, ticks.map((t) => el("span", {}, t))));
  };
  const pinMarks = (get) => pins().map((p) => ({ color: SLOTS[p.slot].color, v: get(p) })).filter((m) => m.v != null);

  if (v.kind === "band") {
    const stops = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5].map((r) => {
      const h = Math.round(255 * (r / BAND_SCALE_MAX) ** GAMMA).toString(16).padStart(2, "0");
      return [r, `#${h}${h}${h}`];
    });
    const i = config.bands.indexOf(v.band);
    box.replaceChildren(
      el("div", { className: "t" }, `${BANDS[v.band].label} light${when}`),
      ramp(stops, 0, 0.5, pinMarks((p) => valuesAt(cube, p.lat, p.lon)?.[i]), ["0% reflected", "50% or more"]));
  } else if (v.kind === "mix") {
    const mix = MIXES.find((m) => m.rgb.join() === v.rgb.join());
    box.replaceChildren(
      el("div", { className: "t" }, (mix ? mix.label : "Your own mix") + when),
      el("div", { className: "guns" }, ["#e5362c", "#1fa542", "#2b62e3"].map((c, i) =>
        el("span", {}, el("i", { style: `background:${c}` }), BANDS[v.rgb[i]].label))));
  } else if (v.kind === "index") {
    const def = indexDef(), g = GRADIENTS[state.index];
    if (state.paint) {
      box.replaceChildren(
        el("div", { className: "t" }, `${def.name} of ${fmtIndex(state.threshold[state.index])} or more${when}`),
        el("div", { className: "guns" }, el("span", {}, el("i", { style: `background:${def.paint}` }), def.paintLabel),
          el("span", {}, el("i", { style: "background:#a9a9a9" }), "everything else")));
    } else {
      box.replaceChildren(
        el("div", { className: "t" }, `${def.name}: ${def.measures}${when}`),
        ramp(g.stops, g.lo, g.hi, pinMarks((p) => {
          const q = valuesAt(cube, p.lat, p.lon);
          return q && indexOf(q, def);
        }), [`${fmtIndex(g.lo)} ${def.low}`, `${def.high} ${fmtIndex(g.hi)}`]));
    }
  } else {
    const def = indexDef();
    box.replaceChildren(
      el("div", { className: "t" }, `Change in ${def.name}, ${state.yearA} to ${state.yearB}`),
      ramp(DIFF.stops, DIFF.lo, DIFF.hi, [], ["went down", "no clear change", "went up"]),
      el("div", { className: "guns", style: "margin-top:5px" }, el("span", {}, el("i", { style: `background:${DIFF.water}` }), "water in both years (skipped)")));
  }
}

// ---------------------------------------------------------------------------
// Dock: spectrum, time
// ---------------------------------------------------------------------------
let dockPending = false;
function renderDock() {
  if (dockPending || !config) return;
  dockPending = true;
  requestAnimationFrame(() => { dockPending = false; drawDock(); });
}

function drawDock() {
  document.querySelectorAll("#dock-tabs button").forEach((b) =>
    b.setAttribute("aria-selected", String(b.dataset.tab === state.tab)));
  const body = $("dock-body");
  if (!cube) return body.replaceChildren(el("p", { className: "dock-empty" }, "Loading the satellite data…"));
  if (state.tab === "spectrum") drawSpectrumTab(body);
  else drawTimeTab(body);
}

function bandList() {
  const edges = config.band_edges[cube.header.sensor];
  return config.bands.map((id) => ({ id, ...BANDS[id], lo: edges[id][0], hi: edges[id][1] }));
}

function drawSpectrumTab(body) {
  const mystery = quiz && quiz.i < quiz.items.length ? quiz.items[quiz.i] : null;
  const series = mystery
    ? [{ name: "Mystery pixel", color: "#191919", values: mystery.values, selected: true }]
    : pins().map((p) => ({ name: pinName(p), color: SLOTS[p.slot].color, values: valuesAt(cube, p.lat, p.lon), selected: p.slot === state.selected }))
      .filter((s) => s.values);
  if (!series.length) return body.replaceChildren(el("p", { className: "dock-empty" }, "Click the map to see how much of each kind of light that pixel reflects. You can compare up to five."));

  const plot = el("div", { className: "plot" });
  body.replaceChildren(el("div", { className: "chart" },
    el("h3", {}, mystery ? "Mystery pixel" : "Light reflected by each pixel ", el("span", {}, mystery ? "" : `· ${cube.year}`)), plot));
  drawSpectrum(plot, { bands: bandList(), series });
}

const bandTag = (b, text) => el("span", { className: "band-tag", style: `--c:${BANDS[b].color}` }, text || BANDS[b].short);
const frac = (top, bottom) => el("span", { className: "frac" }, el("span", {}, ...top), el("span", {}, ...bottom));

// --- through time --------------------------------------------------------------
const seriesMemo = new Map(); // "area/lat,lon" -> [epoch][band]
const statsMemo = new Map(); // area -> Promise<epochs>

async function ensureSeries() {
  const id = state.area;
  const key = (p) => `${id}/${p.lat.toFixed(5)},${p.lon.toFixed(5)}`;
  const missing = pins().filter((p) => !seriesMemo.has(key(p)));
  if (missing.length) {
    const pts = missing.map((p) => `${p.lat.toFixed(5)},${p.lon.toFixed(5)}`).join(";");
    const d = await withRetry(async () =>
      (await get(`/api/spectral/series/${id}?points=${encodeURIComponent(pts)}`)).json());
    missing.forEach((p, i) => seriesMemo.set(key(p), d.series[i]));
  }
  return pins().map((p) => ({ p, epochs: seriesMemo.get(key(p)) }));
}
function ensureStats() {
  const id = state.area;
  if (!statsMemo.has(id)) {
    const promise = withRetry(async () =>
      (await (await get(`/api/spectral/stats/${id}?v=${config.version}`)).json()).epochs);
    promise.catch(() => statsMemo.delete(id));
    statsMemo.set(id, promise);
  }
  return statsMemo.get(id);
}
// Share of a zone's pixels at or above the threshold, from the 0.02-wide histogram.
function shareAbove(hist, t) {
  const from = Math.round((t + 1) * (config.hist_bins / 2));
  let hit = 0, all = 0;
  hist.forEach((n, i) => { all += n; if (i >= from) hit += n; });
  return all ? hit / all : 0;
}

let timeReq = 0;
async function drawTimeTab(body) {
  const req = ++timeReq;
  const def = indexDef();
  const a = area();
  const t = state.threshold[state.index];
  const plotA = el("div", { className: "plot" }), plotB = el("div", { className: "plot" });
  const left = el("div", { className: "chart" }, el("h3", {}, `${def.name} of your pixels`), plotA);
  const right = el("div", { className: "chart" },
    el("h3", {}, `${def.areaTitle} `, el("span", {}, `· ${def.name} of ${fmtIndex(t)} or more`)), plotB);
  body.replaceChildren(left, right);
  const note = (plot, text) => plot.replaceChildren(el("p", { className: "dock-empty", style: "padding-top:50px" }, text));
  const marks = content().events || [];

  if (!pins().length) note(plotA, "Click the map to follow a pixel through time.");
  else {
    ensureSeries().then((rows) => {
      if (req !== timeReq || state.tab !== "time") return;
      drawTimeLines(plotA, {
        years: a.years, label: `${def.name} over time`, fmt: fmtIndex, marks, endWidth: 34,
        series: rows.map(({ p, epochs }) => ({
          name: pinName(p), endLabel: SLOTS[p.slot].letter, color: SLOTS[p.slot].color, dots: true,
          width: p.slot === state.selected ? 3 : 2,
          values: epochs.map((q) => (q ? indexOf(q, def) : null)),
        })),
      });
    }).catch((e) => note(plotA, e.message));
  }

  ensureStats().then((epochs) => {
    if (req !== timeReq || state.tab !== "time") return;
    const zones = a.zones;
    const series = zones.map((z) => ({
      name: z.name, color: zones.length > 1 ? "#9aa2ab" : "#257de0", dots: zones.length === 1,
      values: epochs.map((e) => shareAbove(e.zones[z.id][state.index], t)),
      endLabel: zones.length > 1 ? z.name : " ",
    }));
    if (zones.length > 1) {
      const sum = (e) => e.reduce((acc, h) => acc.map((x, i) => x + h[i]));
      series.push({
        name: "Whole city", color: "#257de0", width: 3, dots: true,
        values: epochs.map((e) => shareAbove(sum(zones.map((z) => e.zones[z.id][state.index])), t)),
      });
    }
    const p1 = (v) => Math.round(v * 100) + "%";
    drawTimeLines(plotB, {
      years: a.years, series, marks, fmt: p1, fmtTip: (v) => (v * 100).toFixed(1) + "%",
      domain: [0, Math.max(0.1, ...series.flatMap((s) => s.values))],
      endWidth: zones.length > 1 ? 100 : 20, label: `Share of area with ${def.name} above the cutoff`,
    });
  }).catch((e) => note(plotB, e.message));
}

// ---------------------------------------------------------------------------
// Lesson panel
// ---------------------------------------------------------------------------
// What each step shows when you open it.
const STEP_SETUP = {
  1: { view: { kind: "mix", rgb: ["red", "green", "blue"] }, tab: "spectrum" },
  2: { view: { kind: "mix", rgb: ["red", "green", "blue"] }, tab: "spectrum" },
  3: { view: { kind: "mix", rgb: ["nir", "red", "green"] }, tab: "spectrum" },
  4: { view: { kind: "index" }, tab: "spectrum" },
  5: { view: { kind: "diff" }, tab: "time" },
};

function buildStatic() {
  // Steps: one open at a time.
  document.querySelectorAll(".step-card").forEach((card) => {
    const n = +card.dataset.step, h2 = card.querySelector("h2");
    const num = h2.querySelector(".step");
    num.replaceChildren(el("span", { className: "num" }, num.textContent));
    h2.append(el("span", { className: "chev", "aria-hidden": "true" }, "▼"));
    h2.tabIndex = 0;
    h2.setAttribute("role", "button");
    const toggle = () => openStep(state.step === n ? null : n);
    h2.addEventListener("click", toggle);
    h2.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
    if (n < 6) card.querySelector(".step-body").append(
      el("button", { type: "button", className: "btn small ghost step-next", onclick: () => openStep(n + 1) }, "Next step ▸"));
  });
  syncSteps();

  const oli = config.band_edges.oli;
  drawEmDiagram($("em-diagram"), config.bands.map((id) => ({ id, ...BANDS[id], lo: oli[id][0], hi: oli[id][1] })));

  $("band-buttons").replaceChildren(...config.bands.map((b) =>
    el("button", { type: "button", className: "band-btn", "data-band": b, style: `--c:${BANDS[b].color}`, onclick: () => setView({ kind: "band", band: b }) },
      BANDS[b].short, el("small", {}, `${oli[b][0].toFixed(2)}–${oli[b][1].toFixed(2)} µm`))));
  $("mix-buttons").replaceChildren(...MIXES.map((m) =>
    el("button", { type: "button", className: "mix-btn", "data-rgb": m.rgb.join(), onclick: () => setView({ kind: "mix", rgb: m.rgb }) },
      m.label, el("small", {}, m.sub))));
  $("mixer").replaceChildren(...[["Red", "#e5362c"], ["Green", "#1fa542"], ["Blue", "#2b62e3"]].map(([name, c], i) =>
    el("label", {}, el("span", { className: "gun", style: `background:${c}` }), `${name} shows`,
      el("select", {
        "data-gun": i,
        onchange: (e) => {
          const rgb = [...(state.view.rgb || MIXES[0].rgb)];
          rgb[i] = e.target.value;
          setView({ kind: "mix", rgb });
        },
      }, config.bands.map((b) => el("option", { value: b }, BANDS[b].short))))));
  $("index-buttons").replaceChildren(...Object.keys(INDEX_CONTENT).map((id) =>
    el("button", { type: "button", className: "index-btn", "data-index": id, onclick: () => setIndex(id) },
      INDEX_CONTENT[id].name, el("small", {}, INDEX_CONTENT[id].measures))));

  $("threshold").addEventListener("input", (e) => {
    state.threshold[state.index] = +(+e.target.value).toFixed(2);
    state.paint = true;
    if (state.view.kind !== "index") state.view = { kind: "index" };
    scheduleRepaint();
  });
  $("paint-on").addEventListener("change", (e) => {
    state.paint = e.target.checked;
    setView({ kind: "index" });
  });
  $("year-a").addEventListener("change", (e) => { state.yearA = +e.target.value; setView({ kind: "diff" }); });
  $("year-b").addEventListener("change", (e) => { state.yearB = +e.target.value; setView({ kind: "diff" }); });
  $("opacity").addEventListener("input", fadeLandsat);
  fadeLandsat();
  document.querySelectorAll("#dock-tabs button").forEach((b) =>
    b.addEventListener("click", () => { state.tab = b.dataset.tab; renderDock(); persist(); }));

  document.querySelectorAll("[data-predict]").forEach(renderPrediction);
  $("exit-questions").replaceChildren(...EXIT_QUESTIONS.map((q, i) =>
    el("label", { className: "exit-q" }, `${i + 1}. ${q.text}`,
      el("textarea", { value: state.exit[q.id] || "", oninput: (e) => { state.exit[q.id] = e.target.value; persist(); } }))));
  $("download-notes").addEventListener("click", downloadNotes);
  $("download-csv").addEventListener("click", downloadCsv);
  $("start-over").addEventListener("click", startOver);
}

// The photo underneath is dimmed while Landsat is on top, so the data's edge is easy to see.
function fadeLandsat() {
  const f = $("opacity").value / 100;
  if (overlay) overlay.setOpacity(f);
  photoLayer.setOpacity(1 - 0.5 * f);
}

let repaintQueued = false;
function scheduleRepaint() {
  if (repaintQueued) return;
  repaintQueued = true;
  requestAnimationFrame(() => { repaintQueued = false; repaint(); renderAll(); });
}

function syncSteps() {
  document.querySelectorAll(".step-card").forEach((card) => {
    const open = +card.dataset.step === state.step;
    card.classList.toggle("collapsed", !open);
    card.querySelector("h2").setAttribute("aria-expanded", String(open));
  });
}

function openStep(n) {
  state.step = n;
  syncSteps();
  if (n == null) return persist();
  if (n !== 2) stopQuiz();
  const setup = STEP_SETUP[n];
  if (setup) {
    state.tab = setup.tab;
    state.paint = false;
    setView(setup.view);
  }
  document.querySelector(`.step-card[data-step="${n}"]`).scrollIntoView({ block: "start", behavior: "smooth" });
  persist();
}

function setIndex(id) {
  state.index = id;
  setView({ kind: state.view.kind === "diff" ? "diff" : "index" });
}

// Everything that reflects state but isn't the map's pixels.
function renderAll() {
  renderYears();
  renderLegend();
  renderDock();
  const v = state.view;
  document.querySelectorAll(".band-btn").forEach((b) => b.classList.toggle("on", v.kind === "band" && b.dataset.band === v.band));
  document.querySelectorAll(".mix-btn").forEach((b) => b.classList.toggle("on", v.kind === "mix" && b.dataset.rgb === v.rgb.join()));
  document.querySelectorAll("#mixer select").forEach((s) => { if (v.kind === "mix") s.value = v.rgb[s.dataset.gun]; });
  document.querySelectorAll(".index-btn").forEach((b) => b.classList.toggle("on", b.dataset.index === state.index));
  renderIndexCard();
  renderThreshold();
  renderChange();
  persist();
}

function renderIndexCard() {
  const def = indexDef();
  const parts = [
    el("div", { className: "formula" }, el("b", {}, def.name), "=",
      frac([bandTag(def.a), " − ", bandTag(def.b)], [bandTag(def.a), " + ", bandTag(def.b)])),
  ];
  parts.push(...def.why.map((html) => el("p", { html })));
  $("index-card").replaceChildren(...parts);
}

function renderThreshold() {
  const def = indexDef(), t = state.threshold[state.index], slider = $("threshold");
  const g = GRADIENTS[state.index];
  slider.min = Math.max(-0.8, g.lo); slider.max = g.hi;
  slider.value = t;
  $("paint-on").checked = state.paint;
  $("paint-label").textContent = `Paint only pixels with ${def.name} of ${fmtIndex(t)} or more`;
  const out = $("paint-result");
  if (!cube) return;
  const lut = new Uint8Array(65536);
  for (let k = 0; k < 65536; k++) lut[k] = INDEX_TABLE[k] >= t ? 1 : 0;
  const a = cube.planes[def.a], b = cube.planes[def.b];
  let all = 0, hit = 0;
  for (let i = 0; i < a.length; i++) if (a[i]) { all++; hit += lut[a[i] * 256 + b[i]]; }
  const km2 = (hit * 0.0009).toLocaleString("en-US", { maximumFractionDigits: 0 });
  out.textContent = `${((100 * hit) / all).toFixed(1)}% of this map in ${cube.year}, about ${km2} km². ${def.thresholdHint}`;
}

// ---------------------------------------------------------------------------
// Predict first, then look
// ---------------------------------------------------------------------------
function renderPrediction(box) {
  const id = box.dataset.predict, p = PREDICTIONS[id], picked = state.answers[id];
  const kids = [
    el("span", { className: "tag" }, p.tag || "Predict first"),
    el("p", { className: "q" }, p.question),
    el("div", { className: "options" }, p.options.map((o, i) =>
      el("button", {
        type: "button", disabled: picked != null,
        className: "option" + (picked === i ? " picked" : "") + (picked != null && i === p.right ? " right" : ""),
        onclick: () => { state.answers[id] = i; persist(); renderPrediction(box); if (p.show) runShow(p.show); },
      }, o))),
  ];
  if (picked != null) {
    kids.push(el("div", { className: "feedback" },
      el("b", {}, picked === p.right ? "Yes. " : `The answer is “${p.options[p.right]}.” `),
      el("span", { html: p.explain }),
      p.show ? el("button", { type: "button", className: "btn small", onclick: () => runShow(p.show) }, p.show.label) : null));
  }
  box.replaceChildren(...kids);
}

async function runShow(show) {
  if (show.area && show.area !== state.area) await setArea(show.area, show.year || null);
  if (show.center) map.setView(show.center, show.zoom || 14, { animate: false });
  setView(show.view);
}

// ---------------------------------------------------------------------------
// Places, mystery pixels, investigations (per area)
// ---------------------------------------------------------------------------
function renderPlaces() {
  $("place-chips").replaceChildren(...content().places.map((p) =>
    el("button", { type: "button", className: "chip", onclick: () => visit(p) }, p.name)));
}

function stopQuiz() {
  if (!quiz) return;
  quiz = null;
  if (cube) { renderQuiz(); renderDock(); }
}

async function startQuiz() {
  const items = [...content().quiz];
  for (let i = items.length - 1; i > 0; i--) { // shuffle
    const j = Math.floor(Math.random() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  const year = content().quizYear;
  if (state.view.kind === "diff") state.view = { kind: "mix", rgb: ["red", "green", "blue"] };
  if (state.year !== year || !cube || cube.year !== year) await setYear(year);
  items.forEach((it) => { it.values = valuesAt(cube, it.lat, it.lon); });
  quiz = { items: items.filter((it) => it.values), i: 0, score: 0, picked: null };
  state.tab = "spectrum";
  renderQuiz();
  renderDock();
}

function renderQuiz() {
  const box = $("quiz");
  if (!quiz) {
    return box.replaceChildren(
      el("span", { className: "tag" }, "Check yourself"),
      el("p", { className: "q" }, "Can you name a surface from its curve alone? No peeking at the map."),
      el("button", { type: "button", className: "btn small", style: "width:100%", onclick: startQuiz }, "Start the mystery pixels"));
  }
  if (quiz.i >= quiz.items.length) {
    return box.replaceChildren(
      el("span", { className: "tag" }, "Check yourself"),
      el("p", { className: "q" }, `You named ${quiz.score} of ${quiz.items.length} mystery pixels.`),
      el("button", { type: "button", className: "btn small", style: "width:100%", onclick: startQuiz }, "Try again"));
  }
  const it = quiz.items[quiz.i], picked = quiz.picked;
  const kids = [
    el("span", { className: "tag" }, `Mystery pixel ${quiz.i + 1} of ${quiz.items.length}`),
    el("p", { className: "q" }, "Look at the curve in the chart. What is this?"),
    el("div", { className: "options" }, Object.entries(SURFACES).filter(([k]) => content().surfaces.includes(k)).map(([k, label]) =>
      el("button", {
        type: "button", disabled: picked != null,
        className: "option" + (picked === k ? " picked" : "") + (picked != null && k === it.answer ? " right" : ""),
        onclick: () => { quiz.picked = k; if (k === it.answer) quiz.score++; renderQuiz(); map.setView([it.lat, it.lon], it.zoom || 15, { animate: false }); showMystery(it); },
      }, label))),
  ];
  if (picked != null) {
    kids.push(el("div", { className: "feedback" },
      el("b", {}, picked === it.answer ? "Yes. " : "Not quite. "), `This is ${it.name}. ${it.explain}`,
      el("button", { type: "button", className: "btn small", style: "width:100%", onclick: () => { quiz.i++; quiz.picked = null; renderPins(); renderQuiz(); renderDock(); } },
        quiz.i + 1 < quiz.items.length ? "Next pixel" : "See my score")));
  }
  box.replaceChildren(...kids);
}
function showMystery(it) {
  const b = cellBounds(area(), cellAt(area(), it.lat, it.lon));
  L.rectangle(b, { color: "#fff", weight: 4, fill: false, interactive: false }).addTo(pixelLayer);
  L.rectangle(b, { color: "#191919", weight: 2, fill: false, interactive: false }).addTo(pixelLayer);
}

function renderCases() {
  $("cases").replaceChildren(...content().cases.map((c) =>
    el("div", { className: "case" },
      el("h3", {}, c.title), el("p", {}, c.question),
      el("button", { type: "button", className: "btn small", style: "width:100%", onclick: () => openCase(c) }, "Take me there"),
      el("details", {}, el("summary", {}, "What happened?"), el("p", { html: c.answer })))));
}

async function openCase(c) {
  const wanted = c.pins || [{ lat: c.lat, lon: c.lon, name: c.pin }];
  state.index = "ndvi";
  state.threshold.ndvi = c.cutoff ?? CUTOFFS.ndvi;
  state.paint = false;
  map.setView([c.lat, c.lon], c.zoom || 14, { animate: false });
  if (c.year) { // a place to look at one year at a time, not a before and after
    [state.yearA, state.yearB] = content().compare; // what "Change" shows if they try it
    state.view = { kind: "index" };
    await setYear(c.year);
  } else {
    [state.yearA, state.yearB] = c.years;
    state.view = { kind: "diff" };
    await showDiff();
  }
  // Clear the last case's pins, and make room: all of this one's have to fit.
  state.pins[state.area] = pins().filter((p) => !p.fromCase).slice(0, SLOTS.length - wanted.length);
  let first = null;
  for (const w of wanted) {
    addPin(w.lat, w.lon, w.name, false);
    const added = pins().find((q) => q.slot === state.selected);
    if (added && added.name === w.name) added.fromCase = true;
    first ??= state.selected;
  }
  state.tab = "time";
  if (first != null) state.selected = first;
  renderPins();
  renderDock();
  renderLegend();
  persist();
}

function renderChange() {
  $("year-a").value = state.yearA;
  $("year-b").value = state.yearB;
  const v = state.view;
  const opts = [
    [String(state.yearA), v.kind !== "diff" && state.year === state.yearA, () => showYear(state.yearA)],
    ["Change", v.kind === "diff", () => setView({ kind: "diff" })],
    [String(state.yearB), v.kind !== "diff" && state.year === state.yearB, () => showYear(state.yearB)],
  ];
  $("change-view").replaceChildren(...opts.map(([label, on, go]) =>
    el("button", { type: "button", className: on ? "on" : "", "aria-pressed": on, onclick: go }, label)));

  const out = $("change-result");
  if (v.kind !== "diff" || !diffCubes || diffCubes[0].area !== state.area) {
    out.textContent = "Flip between the two years, then press Change.";
    return;
  }
  const def = indexDef(), [A, B] = diffCubes;
  const a1 = A.planes[def.a], b1 = A.planes[def.b], a2 = B.planes[def.a], b2 = B.planes[def.b];
  const isWater = waterTest(A, B);
  let land = 0, up = 0, down = 0;
  for (let i = 0; i < a1.length; i++) {
    if (!a1[i] || !a2[i] || isWater(i)) continue;
    land++;
    const d = INDEX_TABLE[a2[i] * 256 + b2[i]] - INDEX_TABLE[a1[i] * 256 + b1[i]];
    if (d >= DIFF.flat) up++;
    else if (d <= -DIFF.flat) down++;
  }
  const share = (n) => ((100 * n) / land).toFixed(0) + "%";
  out.textContent = `${state.yearA} to ${state.yearB}: ${def.name} went down on ${share(down)} of the land, up on ${share(up)}, and shows no clear change on the rest.`;
}
function showYear(y) {
  state.view = { kind: "index" };
  state.paint = false;
  setYear(y);
}

// ---------------------------------------------------------------------------
// Downloads
// ---------------------------------------------------------------------------
function download(name, text, type) {
  const a = el("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  a.click();
  URL.revokeObjectURL(a.href);
}

function downloadNotes() {
  const lines = ["EXPLORE LIGHT: MY NOTES", new Date().toLocaleDateString("en-US", { dateStyle: "long" }), "", "PREDICTIONS", ""];
  for (const [id, p] of Object.entries(PREDICTIONS)) {
    const got = state.answers[id];
    lines.push(p.question, `  I said: ${got == null ? "(not answered)" : p.options[got]}`, `  Answer: ${p.options[p.right]}`, "");
  }
  lines.push("MY ANSWERS", "");
  EXIT_QUESTIONS.forEach((q, i) => lines.push(`${i + 1}. ${q.text}`, state.exit[q.id] || "(blank)", ""));
  lines.push("PIXELS I PINNED", "");
  for (const a of config.areas) {
    for (const p of state.pins[a.id] || []) lines.push(`${a.name}: ${pinName(p)} (${p.lat.toFixed(5)}, ${p.lon.toFixed(5)})`);
  }
  download("explore-light-notes.txt", lines.join("\n"), "text/plain");
}

// One row per pinned pixel and year, so students can redo the index math in a spreadsheet.
async function downloadCsv() {
  if (!pins().length) return status("Pin at least one pixel first (step 2).", true);
  let rows;
  try { rows = await ensureSeries(); } catch (e) { return status(e.message, true); }
  const quote = (s) => `"${s.replace(/"/g, '""')}"`;
  const out = [["place", "pixel", "latitude", "longitude", "year", ...config.bands].join()];
  for (const { p, epochs } of rows) {
    area().years.forEach((y, i) => {
      if (epochs[i]) out.push([quote(area().name), quote(pinName(p)), p.lat.toFixed(5), p.lon.toFixed(5), y, ...epochs[i]].join());
    });
  }
  download(`landsat-pixels-${state.area}.csv`, out.join("\n"), "text/csv");
}

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------
let statusTimer = null;
function status(msg, isError) {
  clearTimeout(statusTimer);
  const s = $("status");
  s.textContent = msg;
  s.className = "status" + (isError ? " error" : "");
  s.hidden = false;
  if (isError) statusTimer = setTimeout(hideStatus, 5000);
}
function hideStatus() { $("status").hidden = true; }
function progress(what, percent) { status(`Loading ${what}… ${percent}%`); }

// A whole class shares one wifi and one server, so a busy moment or a dropped connection
// is normal: wait a little (not all at the same time) and try twice more.
const RETRY_WAITS = [1000, 3000]; // ms
async function withRetry(task, onRetry = () => {}) {
  for (let i = 0; ; i++) {
    try {
      return await task();
    } catch (e) {
      if (e.final) throw e;
      if (i === RETRY_WAITS.length) {
        // fetch() reports every lost connection as a TypeError with a cryptic message.
        throw e instanceof TypeError ? new Error("the connection dropped. Check the wifi and try again.") : e;
      }
      onRetry();
      await new Promise((done) => setTimeout(done, RETRY_WAITS[i] * (0.5 + Math.random())));
    }
  }
}
async function get(url) {
  const r = await fetch(url);
  if (r.ok) return r;
  const e = new Error(await errorMessage(r));
  e.final = ![429, 500, 502, 503, 504].includes(r.status); // trying again won't help
  throw e;
}

async function errorMessage(r) {
  if (r.status === 429) return "Too many requests. Wait a moment and try again.";
  try {
    const j = await r.json();
    if (typeof j.detail === "string") return j.detail;
  } catch (e) {}
  return `request failed (${r.status})`;
}
