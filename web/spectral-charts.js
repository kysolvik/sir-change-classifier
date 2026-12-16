"use strict";
// Small SVG charts for the "Explore light" mode. No app state in here: each function
// takes data and draws it into a container.

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs, ...children) {
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) n.setAttribute(k, v);
  for (const c of children) n.append(c);
  return n;
}

function el(tag, props, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null) continue;
    if (k === "style") n.style.cssText = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "html") n.innerHTML = v; // lesson text from our own files only
    else if (k in n && k !== "list") n[k] = v;
    else n.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c != null && c !== false) n.append(c);
  return n;
}

const linear = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

// --- tooltip ---------------------------------------------------------------
function showTooltip(evt, heading, rows) {
  const t = document.getElementById("tooltip");
  t.replaceChildren(
    el("div", { className: "h" }, heading),
    ...rows.map((r) =>
      el("div", { className: "r", style: `--c:${r.color}` }, el("i"), el("b", {}, r.value), el("span", {}, r.name))
    )
  );
  t.hidden = false;
  const w = t.offsetWidth, h = t.offsetHeight;
  t.style.left = Math.min(evt.clientX + 14, innerWidth - w - 8) + "px";
  t.style.top = Math.max(8, Math.min(evt.clientY - h - 12, innerHeight - h - 8)) + "px";
}
function hideTooltip() { document.getElementById("tooltip").hidden = true; }

// --- spectral signature ------------------------------------------------------
// opts: {bands:[{id,short,label,lo,hi}], series:[{name,color,values:[6]}]}
const SPECTRUM = { x0: 0.4, x1: 2.4 };

function drawSpectrum(box, opts) {
  const W = box.clientWidth, H = box.clientHeight;
  if (W < 50 || H < 50) return;
  const m = { l: 40, r: 14, t: 18, b: 36 };
  const peak = Math.max(0.4, ...opts.series.flatMap((s) => s.values));
  const top = Math.min(1, Math.ceil(peak * 10 + 0.2) / 10);
  const x = linear(SPECTRUM.x0, SPECTRUM.x1, m.l, W - m.r);
  const y = linear(0, top, H - m.b, m.t);
  const svg = svgEl("svg", { role: "img", "aria-label": "Reflectance in each Landsat band" });

  // Light that water vapour in the air blocks: satellites can't use it.
  for (const [lo, hi] of [[1.35, 1.46], [1.8, 1.96]]) {
    svg.append(svgEl("rect", { x: x(lo), width: x(hi) - x(lo), y: m.t, height: H - m.b - m.t, fill: "#f1f2f4" }));
  }
  for (let v = 0; v <= top + 1e-6; v += top > 0.6 ? 0.2 : 0.1) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: "#e7e7e7" }));
    const t = svgEl("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" });
    t.textContent = Math.round(v * 100) + "%";
    svg.append(t);
  }

  // Visible light drawn in its own colors along the axis; infrared has none.
  const grad = svgEl("linearGradient", { id: "rainbow" });
  [[0, "#6a3fc4"], [0.17, "#2b62e3"], [0.33, "#19b3c9"], [0.45, "#2fae3f"], [0.6, "#e6d21f"], [0.72, "#f08a1d"], [0.85, "#e02d1f"], [1, "#8f1210"]]
    .forEach(([o, c]) => grad.append(svgEl("stop", { offset: o, "stop-color": c })));
  svg.append(svgEl("defs", {}, grad));
  svg.append(svgEl("rect", { x: x(0.4), width: x(0.7) - x(0.4), y: H - m.b + 1, height: 6, fill: "url(#rainbow)" }));
  svg.append(svgEl("rect", { x: x(0.7) + 1, width: x(2.4) - x(0.7) - 1, y: H - m.b + 1, height: 6, fill: "#c9ced5" }));

  const roomy = x(0.56) - x(0.48) >= 23;
  for (const b of opts.bands) {
    const x0 = x(b.lo), w = Math.max(3, x(b.hi) - x(b.lo));
    svg.append(svgEl("rect", { x: x0, width: w, y: m.t, height: H - m.b - m.t, fill: "#257de0", opacity: 0.09 }));
    // Blue, green and red sit close together: lean the outer two away from the middle one,
    // or fall back to B, G, R when there is no room at all.
    const lean = { blue: ["end", 5], red: ["start", -6] }[b.id] || ["middle", 0];
    const t = svgEl("text", { x: x0 + w / 2 + (roomy ? lean[1] : 0), y: m.t - 6, "text-anchor": roomy ? lean[0] : "middle", class: "strong" });
    t.textContent = roomy || !["blue", "green", "red"].includes(b.id) ? b.short : b.short[0];
    svg.append(t);
  }
  for (const v of [0.5, 1, 1.5, 2]) {
    const t = svgEl("text", { x: x(v), y: H - m.b + 19, "text-anchor": "middle" });
    t.textContent = v + " µm";
    svg.append(t);
  }
  const vis = svgEl("text", { x: x(0.4), y: H - 3 }); vis.textContent = "visible";
  const ir = svgEl("text", { x: x(0.74), y: H - 3 }); ir.textContent = "infrared: invisible to us →";
  const ax = svgEl("text", { x: W - m.r, y: H - 3, "text-anchor": "end" }); ax.textContent = "wavelength";
  svg.append(vis, ir, ax);

  const mid = opts.bands.map((b) => (b.lo + b.hi) / 2);
  const path = (vals) => vals.map((v, i) => `${i ? "L" : "M"}${x(mid[i]).toFixed(1)},${y(v).toFixed(1)}`).join("");

  for (const s of opts.series) {
    svg.append(svgEl("path", { d: path(s.values), fill: "none", stroke: s.color, "stroke-width": s.selected ? 3 : 2, "stroke-linejoin": "round" }));
    s.values.forEach((v, i) =>
      svg.append(svgEl("circle", { cx: x(mid[i]), cy: y(v), r: 4.5, fill: s.color, stroke: "#fff", "stroke-width": 2 })));
  }

  // Crosshair: snaps to the nearest band.
  const cross = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "#666", "stroke-width": 1, visibility: "hidden" });
  svg.append(cross);
  svg.addEventListener("pointermove", (e) => {
    const px = e.clientX - svg.getBoundingClientRect().left;
    let best = 0;
    mid.forEach((w, i) => { if (Math.abs(x(w) - px) < Math.abs(x(mid[best]) - px)) best = i; });
    cross.setAttribute("x1", x(mid[best])); cross.setAttribute("x2", x(mid[best]));
    cross.setAttribute("visibility", "visible");
    const b = opts.bands[best];
    if (opts.series.length) {
      showTooltip(e, `${b.label} (${b.lo}–${b.hi} µm)`, opts.series.map((s) => ({
        color: s.color, name: s.name, value: (s.values[best] * 100).toFixed(1) + "%",
      })));
    }
  });
  svg.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTooltip(); });

  box.replaceChildren(svg);
}

// --- lines over time -----------------------------------------------------------
// opts: {years, series:[{name,color,width,values:[..|null],endLabel}], domain:[lo,hi]|null,
//        fmt, marks:[{year,label}], label}
function drawTimeLines(box, opts) {
  const W = box.clientWidth, H = box.clientHeight;
  if (W < 50 || H < 50) return;
  const m = { l: 40, r: opts.endWidth || 30, t: 16, b: 22 };
  const vals = opts.series.flatMap((s) => s.values).filter((v) => v != null);
  let [lo, hi] = opts.domain || [Math.min(...vals), Math.max(...vals)];
  const step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5].find((s) => (hi - lo) / s <= 5) || 0.5;
  lo = Math.floor(lo / step + 1e-9) * step; hi = Math.ceil(hi / step - 1e-9) * step;
  if (hi - lo < step) hi = lo + step;
  const years = opts.years;
  const x = linear(years[0], years[years.length - 1], m.l + 6, W - m.r);
  const y = linear(lo, hi, H - m.b, m.t);
  const svg = svgEl("svg", { role: "img", "aria-label": opts.label });

  for (let v = lo; v <= hi + 1e-6; v += step) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: Math.abs(v) < 1e-6 && lo < 0 ? "#b9bfc6" : "#e7e7e7" }));
    const t = svgEl("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" });
    t.textContent = opts.fmt(Math.abs(v) < 1e-6 ? 0 : v);
    svg.append(t);
  }
  let lastX = -99;
  years.forEach((yr) => {
    if (x(yr) - lastX < 34) return;
    lastX = x(yr);
    const t = svgEl("text", { x: x(yr), y: H - 5, "text-anchor": "middle" });
    t.textContent = yr;
    svg.append(t);
  });
  for (const mk of opts.marks || []) {
    svg.append(svgEl("line", { x1: x(mk.year), x2: x(mk.year), y1: m.t, y2: H - m.b, stroke: "#666", "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
    const t = svgEl("text", { x: x(mk.year) - 5, y: m.t + 4, "text-anchor": "end", class: "strong" });
    t.textContent = mk.label;
    svg.append(t);
  }

  for (const s of opts.series) {
    let d = "", pen = false;
    s.values.forEach((v, i) => {
      if (v == null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${x(years[i]).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    svg.append(svgEl("path", { d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    if (s.dots) s.values.forEach((v, i) => {
      if (v != null) svg.append(svgEl("circle", { cx: x(years[i]), cy: y(v), r: 4, fill: s.color, stroke: "#fff", "stroke-width": 2 }));
    });
  }

  // End labels, pushed apart where lines finish close together (with leader lines).
  const ends = opts.series
    .map((s) => ({ s, v: s.values[s.values.length - 1] }))
    .filter((e) => e.v != null)
    .map((e) => ({ ...e, at: y(e.v), ly: y(e.v) }))
    .sort((a, b) => a.at - b.at);
  for (let i = 1; i < ends.length; i++) ends[i].ly = Math.max(ends[i].ly, ends[i - 1].ly + 14);
  const over = ends.length ? ends[ends.length - 1].ly - (H - m.b + 4) : 0;
  if (over > 0) for (let i = ends.length - 1, lim = H - m.b + 4; i >= 0; i--) { ends[i].ly = Math.min(ends[i].ly, lim); lim = ends[i].ly - 14; }
  ends.forEach(({ s, at, ly }) => {
    const ex = W - m.r;
    if (Math.abs(ly - at) > 3) svg.append(svgEl("line", { x1: ex + 5, x2: ex + 13, y1: at, y2: ly, stroke: "#b9bfc6" }));
    const t = svgEl("text", { x: ex + (Math.abs(ly - at) > 3 ? 16 : 9), y: ly + 4, class: "strong" });
    t.textContent = s.endLabel || s.name;
    svg.append(t);
  });

  const cross = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "#666", visibility: "hidden" });
  svg.append(cross);
  svg.addEventListener("pointermove", (e) => {
    const px = e.clientX - svg.getBoundingClientRect().left;
    let i = 0;
    years.forEach((yr, k) => { if (Math.abs(x(yr) - px) < Math.abs(x(years[i]) - px)) i = k; });
    cross.setAttribute("x1", x(years[i])); cross.setAttribute("x2", x(years[i]));
    cross.setAttribute("visibility", "visible");
    showTooltip(e, String(years[i]), opts.series
      .filter((s) => s.values[i] != null)
      .sort((a, b) => b.values[i] - a.values[i])
      .map((s) => ({ color: s.color, name: s.name, value: opts.fmtTip ? opts.fmtTip(s.values[i]) : opts.fmt(s.values[i]) })));
  });
  svg.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTooltip(); });
  box.replaceChildren(svg);
}

function fmtIndex(v) {
  return (v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
}

// --- the electromagnetic spectrum, with a zoom into Landsat's bands -----------------
function drawEmDiagram(box, bands) {
  const W = 350, svg = svgEl("svg", {
    viewBox: `0 0 ${W} 200`, role: "img",
    "aria-label": "The electromagnetic spectrum from gamma rays to radio waves, zoomed in to show Landsat's six bands between 0.4 and 2.4 micrometres",
  });
  const text = (x, y, s, cls, anchor = "middle") => {
    const t = svgEl("text", { x, y, "text-anchor": anchor, class: cls });
    t.textContent = s;
    svg.append(t);
  };
  const kinds = [["gamma", 42], ["X-ray", 48], ["UV", 34], ["", 12], ["infrared", 76], ["microwave", 70], ["radio", 68]];
  let cx = 0, visX = 0, irX = 0;
  text(0, 10, "shorter waves, more energy", "", "start");
  text(W, 10, "longer waves", "", "end");
  const grad = svgEl("linearGradient", { id: "rainbow-em" });
  ["#6a3fc4", "#2b62e3", "#2fae3f", "#e6d21f", "#e02d1f"].forEach((c, i) =>
    grad.append(svgEl("stop", { offset: i / 4, "stop-color": c })));
  svg.append(svgEl("defs", {}, grad));
  kinds.forEach(([name, w]) => {
    if (!name) visX = cx;
    if (name === "infrared") irX = cx;
    svg.append(svgEl("rect", { x: cx + 1, y: 17, width: w - 2, height: 22, rx: 3, fill: name ? (name === "infrared" ? "#d9dee5" : "#eceff3") : "url(#rainbow-em)" }));
    if (name) text(cx + w / 2, 32, name);
    cx += w;
  });
  // Zoom wedge: visible + the near end of infrared.
  svg.append(svgEl("path", { d: `M${visX},41 L${irX + 22},41 L${W},74 L0,74 Z`, fill: "#f1f4f8" }));
  text(visX + 5, 57, "zoom in");

  const x = linear(0.4, 2.4, 8, W - 8);
  svg.append(svgEl("rect", { x: x(0.4), y: 122, width: x(0.7) - x(0.4), height: 9, fill: "url(#rainbow-em)" }));
  svg.append(svgEl("rect", { x: x(0.7) + 1, y: 122, width: x(2.4) - x(0.7) - 1, height: 9, fill: "#d9dee5" }));
  bands.forEach((b) => {
    const w = Math.max(4, x(b.hi) - x(b.lo));
    svg.append(svgEl("rect", { x: x(b.lo), y: 104, width: w, height: 36, rx: 2, fill: b.color }));
    text(x(b.lo) + w / 2 + ({ blue: -5, red: 5 }[b.id] || 0), b.id === "green" ? 87 : 100, b.short, "strong"); // staggered: they'd collide
  });
  text(x(0.55), 155, "visible");
  text(x(0.865), 155, "near");
  text(x(1.92), 155, "shortwave infrared");
  text(x(0.4), 176, "0.4 µm", "", "start");
  text(x(1), 176, "1 µm"); text(x(1.5), 176, "1.5 µm"); text(x(2), 176, "2 µm");
  text(W / 2, 195, "1 µm (micrometer) is a thousandth of a millimeter");
  box.replaceChildren(svg);
}
