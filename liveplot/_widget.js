// liveplot's JavaScript backend (an anywidget front end), the default in notebooks.
//
// _js.py puts uPlot's minified IIFE (liveplot/_vendor/uPlot.iife.min.js, MIT) in front of this file,
// so `uPlot` is a module-level name here and nothing is fetched at runtime.
//
// Python sends:
//   - the `spec` trait (panels, grid, x range, vertical lines): rare, the whole thing each time;
//   - custom messages {t: "d", names, counts, x} with only the points logged since the last message:
//     buffers[0] is a Float32Array of every metric's new values, metric after metric; x[k] is
//     [first, spacing] when metric k's new xs are evenly spaced (x_i = first + i * spacing, computed
//     in float64 exactly as Python checked it), else null, and those xs are in buffers[1]
//     (Float64Array), again metric after metric.
// The history lives on the model (initialize), not the view, so a view created later (a second
// output of the same widget, a re-render) draws everything received so far.

const PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];
const REF = "#737373"; // _REF_LINE_STYLE's color "0.45"
const GAP = 24; // px between panels, so a right-hand axis title doesn't meet the next panel's left one
const STORES = new Map(); // widget uid -> {hist, listeners, stats}

function storeFor(model) {
  const uid = model.get("uid");
  if (!STORES.has(uid)) STORES.set(uid, { hist: new Map(), listeners: new Set(), stats: { msgs: 0, bytes: 0, points: 0, draws: 0, drawMs: [] } });
  return STORES.get(uid);
}

// wandb's time-weighted EMA, exactly as liveplot.py's _twema
function twema(xs, ys, weight, xRange) {
  const w = Math.min(Math.sqrt(Math.max(weight, 0)), 0.999);
  const out = new Array(ys.length);
  let last = 0, debias = 0;
  const scale = 1000 / Math.max(xRange, 1e-12);
  for (let i = 0; i < ys.length; i++) {
    const d = Math.pow(w, (i === 0 ? 0 : xs[i] - xs[i - 1]) * scale);
    last = last * d + ys[i];
    debias = debias * d + 1;
    out[i] = last / debias;
  }
  return out;
}

function withAlpha(color, alpha) {
  if (/^#[0-9a-f]{6}$/i.test(color)) return color + Math.round(alpha * 255).toString(16).padStart(2, "0");
  return color;
}

// matplotlib markers, drawn on the canvas at markersize 4 (the PNG's), radius r in device pixels.
// Filled shapes are added to one path and filled; "x" and "+" are stroked. Anything else: a dot.
const GLYPHS = { o: "\u25cf", ".": "\u2022", s: "\u25a0", "^": "\u25b2", v: "\u25bc", "<": "\u25c0", ">": "\u25b6", D: "\u25c6", d: "\u25c6", x: "\u00d7", "+": "+" };
function markerPath(ctx, m, x, y, r) {
  switch (m) {
    case ".": ctx.moveTo(x + r / 2, y); ctx.arc(x, y, r / 2, 0, 2 * Math.PI); return true;
    case "s": ctx.rect(x - r * 0.85, y - r * 0.85, r * 1.7, r * 1.7); return true;
    case "^": ctx.moveTo(x, y - r); ctx.lineTo(x + r, y + r * 0.75); ctx.lineTo(x - r, y + r * 0.75); ctx.closePath(); return true;
    case "v": ctx.moveTo(x, y + r); ctx.lineTo(x + r, y - r * 0.75); ctx.lineTo(x - r, y - r * 0.75); ctx.closePath(); return true;
    case "<": ctx.moveTo(x - r, y); ctx.lineTo(x + r * 0.75, y - r); ctx.lineTo(x + r * 0.75, y + r); ctx.closePath(); return true;
    case ">": ctx.moveTo(x + r, y); ctx.lineTo(x - r * 0.75, y - r); ctx.lineTo(x - r * 0.75, y + r); ctx.closePath(); return true;
    case "D": case "d": ctx.moveTo(x, y - r * 1.1); ctx.lineTo(x + r * (m === "d" ? 0.7 : 1), y); ctx.lineTo(x, y + r * 1.1); ctx.lineTo(x - r * (m === "d" ? 0.7 : 1), y); ctx.closePath(); return true;
    case "x": ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x - r, y + r); ctx.lineTo(x + r, y - r); return false;
    case "+": ctx.moveTo(x - r * 1.2, y); ctx.lineTo(x + r * 1.2, y); ctx.moveTo(x, y - r * 1.2); ctx.lineTo(x, y + r * 1.2); return false;
    default: ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, 2 * Math.PI); return true;
  }
}

// Tick labels the way matplotlib writes them: as many decimals as the tick spacing needs (uPlot's
// default stops at 3, so 0.00098 and 0.00100 both read "0.001"), no thousands separators, and
// scientific notation for very large or small values. si: SI prefixes, as si_xticks=True.
function decimals(x) {
  let d = 0;
  while (d < 12 && Math.abs(Math.round(x * 10 ** d) - x * 10 ** d) > 1e-6 * Math.max(1, Math.abs(x * 10 ** d))) d++;
  return d;
}
function tickFormat(log, si) {
  return (u, splits, ai, space, incr) => {
    const max = Math.max(0, ...splits.filter((v) => v != null && Number.isFinite(v)).map(Math.abs));
    const show = (f) => splits.map((v) => (v == null ? "" : f(v)));
    if (si && max >= 1e4 && max < 1e15) {
      const [div, p] = max >= 1e12 ? [1e12, "T"] : max >= 1e9 ? [1e9, "G"] : max >= 1e6 ? [1e6, "M"] : [1e3, "k"];
      return show((v) => (v === 0 ? "0" : +(v / div).toPrecision(4) + p));
    }
    if (log) return show((v) => (v !== 0 && (Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3) ? v.toExponential(0).replace("e+", "e") : +v.toPrecision(3) + ""));
    if (max >= 1e6 || (max > 0 && max < 1e-4)) {
      const d = Math.min(6, Math.max(0, Math.floor(Math.log10(max)) - Math.floor(Math.log10(incr))));
      return show((v) => (v === 0 ? "0" : v.toExponential(d).replace("e+", "e")));
    }
    const d = decimals(incr);
    return show((v) => v.toFixed(d));
  };
}

function fmt(v) {
  if (v == null || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  return a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(3) : +v.toPrecision(4) + "";
}

function initialize({ model }) {
  const store = storeFor(model);
  model.on("msg:custom", (msg, buffers) => {
    if (msg.t !== "d") return;
    const raw = (b) => (b.buffer ? b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) : b);
    const values = new Float32Array(raw(buffers[0]));
    const explicit = buffers.length > 1 ? new Float64Array(raw(buffers[1])) : null;
    let vo = 0, xo = 0;
    msg.names.forEach((name, k) => {
      const n = msg.counts[k], even = msg.x[k];
      if (!store.hist.has(name)) store.hist.set(name, [[], []]);
      const [xs, ys] = store.hist.get(name);
      if (even) for (let i = 0; i < n; i++) xs.push(even[0] + i * even[1]);
      else { for (let i = 0; i < n; i++) xs.push(explicit[xo + i]); xo += n; }
      for (let i = 0; i < n; i++) ys.push(values[vo + i]);
      vo += n;
      store.stats.points += n;
    });
    store.stats.msgs += 1;
    store.stats.bytes += buffers.reduce((s, b) => s + b.byteLength, 0) + JSON.stringify(msg).length;
    store.listeners.forEach((fn) => fn());
  });
}

// The x values of all the panel's metrics, merged (metrics logged at different rates leave nulls,
// which spanGaps draws through), and each series placed on them.
function aligned(hist, names) {
  const lists = names.map((n) => hist.get(n) || [[], []]);
  let xs;
  const first = lists[0][0];
  if (lists.every(([x]) => x.length === first.length && (x.length === 0 || (x[0] === first[0] && x[x.length - 1] === first[first.length - 1])))) {
    xs = first; // the usual case: every metric of the panel logged at the same steps
  } else {
    const all = new Float64Array(lists.reduce((s, [x]) => s + x.length, 0));
    let k = 0;
    for (const [x] of lists) for (let i = 0; i < x.length; i++) all[k++] = x[i];
    all.sort();
    xs = [];
    for (let i = 0; i < all.length; i++) if (i === 0 || all[i] !== all[i - 1]) xs.push(all[i]);
  }
  const index = xs === first ? null : new Map(xs.map((x, i) => [x, i]));
  const place = (x, y) => {
    if (index === null) return y;
    const out = new Array(xs.length).fill(null);
    for (let i = 0; i < x.length; i++) out[index.get(x[i])] = y[i];
    return out;
  };
  return { xs, lists, place };
}

function render({ model, el }) {
  const store = storeFor(model);
  const root = document.createElement("div");
  root.className = "lp-root";
  el.appendChild(root);
  let charts = [];
  const fg = () => getComputedStyle(root).color || "#000";

  function build() {
    charts.forEach((c) => c.u && c.u.destroy());
    charts = [];
    root.innerHTML = "";
    const spec = model.get("spec");
    if (!spec || !spec.panels) return;
    const [rows, cols] = spec.grid;
    const [cellW, cellH] = cellSize(spec);
    root.style.gridTemplateColumns = `repeat(${cols}, ${cellW}px)`;
    root.style.columnGap = `${GAP}px`;
    spec.panels.forEach((panel, pi) => {
      const box = document.createElement("div");
      box.className = "lp-panel";
      const title = document.createElement("div");
      title.className = "lp-title";
      title.textContent = panel.title;
      box.append(title);
      root.appendChild(box);
      if (panel.kind !== "curve") {
        const p = document.createElement("div");
        p.className = "lp-note";
        p.textContent = "(image panels are drawn by the PNG backend only)";
        box.appendChild(p);
        charts.push({ panel, u: null });
        return;
      }
      charts.push(makeChart(spec, panel, box, title, cellW, cellH - 20));
    });
  }

  // Like the PNG (which the notebook scales down to fit), shrink the panels to the output's width
  function cellSize(spec) {
    const cols = spec.grid[1], avail = (el.clientWidth || cols * spec.cell[0]) - (cols - 1) * GAP;
    const k = Math.min(1, avail / (cols * spec.cell[0]));
    return [Math.floor(spec.cell[0] * k), Math.floor(spec.cell[1] * k)];
  }

  function makeChart(spec, panel, box, title, w, h) {
    const names = panel.metrics.concat(panel.secondary);
    const smooth = panel.smooth && panel.smooth > 0 ? panel.smooth : null;
    const series = [{ label: spec.xlabel }];
    const plan = []; // per metric: {name, raw: series index or -1, line: series index}
    names.forEach((name, j) => {
      const color = PALETTE[j % PALETTE.length];
      const scale = panel.secondary.includes(name) ? "y2" : "y";
      const marker = scale === "y2" ? panel.marker2 : panel.marker;
      let raw = -1;
      if (smooth) {
        raw = series.length;
        series.push({ label: name + " (raw)", scale, stroke: withAlpha(color, 0.25), width: 1, spanGaps: true, points: { show: false } });
      }
      const line = series.length;
      series.push({ label: name, scale, stroke: color, width: 1.5, spanGaps: true, points: { show: false } });
      const m = marker && !["none", "None", " ", ""].includes(marker) ? marker : null; // markers: drawn by the draw hook
      plan.push({ name, color, scale, raw, line, marker: m, yerr: (panel.errorbars || {})[name] });
    });
    const hlines = { y: panel.axhlines || [], y2: panel.axhlines2 || [] };
    const xlim = panel.xlim || spec.xlim;
    // matplotlib's autoscale: data (and reference lines, and error-bar ends) plus a 5% margin
    const extra = { y: [], y2: [] };
    const yrange = (key, lim, log) => (u, lo, hi) => {
      if (lim) return lim;
      for (const v of extra[key]) { if (v < lo || lo == null) lo = v; if (v > hi || hi == null) hi = v; }
      if (log) { // nothing yet, or values <= 0 (which a log axis can't show): a range that is still valid
        if (!(hi > 0)) return [1, 10];
        if (!(lo > 0)) lo = hi / 1e3;
        return [lo / 1.2, hi * 1.2];
      }
      if (lo == null || hi == null) return [0, 1];
      const pad = hi > lo ? (hi - lo) * 0.05 : Math.abs(hi) * 0.05 || 0.5;
      return [lo - pad, hi + pad];
    };
    const color = fg();
    // y-axes as wide as their longest tick label (uPlot's default is a fixed 50 px, which leaves the
    // axis title floating away from short labels and overlapping long ones)
    const fit = (u, values, i, cycle) => {
      const a = u.axes[i];
      if (cycle > 1) return a._size;
      const longest = (values || []).reduce((l, v) => (v.length > l.length ? v : l), "");
      u.ctx.font = a.font[0];
      return Math.ceil(a.ticks.size + a.gap + (longest ? u.ctx.measureText(longest).width / (devicePixelRatio || 1) : 10));
    };
    const axis = (o) => ({ stroke: color, grid: { stroke: "rgba(128,128,128,0.15)", width: 1 }, ticks: { stroke: color, width: 1, size: 4 }, font: "11px sans-serif", labelFont: "12px sans-serif", ...o });
    const scales = {
      x: { time: false, ...(xlim ? { range: xlim } : {}) },
      y: { distr: panel.yscale === "log" ? 3 : 1, range: yrange("y", panel.ylim, panel.yscale === "log") },
    };
    const axes = [axis({ label: panel.xlabel || spec.xlabel, size: 42, labelSize: 16, values: tickFormat(false, panel.si_xticks) }), axis({ scale: "y", size: fit, values: tickFormat(panel.yscale === "log", false), gap: 4, label: panel.ylabel || (panel.secondary.length ? panel.metrics.join(", ") : undefined), labelSize: 16, labelGap: 0 })];
    if (panel.secondary.length) {
      scales.y2 = { distr: panel.yscale2 === "log" ? 3 : 1, range: yrange("y2", panel.ylim2, panel.yscale2 === "log") };
      axes.push(axis({ scale: "y2", side: 1, size: fit, values: tickFormat(panel.yscale2 === "log", false), gap: 4, grid: { show: false }, label: panel.ylabel2 || panel.secondary.join(", "), labelSize: 16, labelGap: 0 }));
    }
    const vlines = (panel.axvlines || []).concat(spec.axvlines || []);
    const legend = document.createElement("div");
    legend.className = "lp-legend";
    const glyph = (p) => (p.marker ? `<b style="color:${p.color}">${GLYPHS[p.marker] || GLYPHS.o}</b>` : "");
    const entries = plan.map((p) => `<span><i style="border-color:${p.color}">${glyph(p)}</i>${p.name}</span>`);
    for (const key of ["y", "y2"]) for (const l of hlines[key]) entries.push(`<span><i class="lp-dash" style="border-color:${l.color || REF}"></i>${l.label}</span>`);
    legend.innerHTML = entries.join("");

    const draw = (u) => {
      const ctx = u.ctx, { left, top, width, height } = u.bbox, dpr = devicePixelRatio || 1;
      ctx.save();
      ctx.beginPath();
      ctx.rect(left, top, width, height);
      ctx.clip();
      for (const key of ["y", "y2"]) {
        if (!u.scales[key]) continue;
        for (const l of hlines[key]) {
          const y = Math.round(u.valToPos(l.y, key, true)) + 0.5;
          ctx.strokeStyle = l.color || REF;
          ctx.lineWidth = (l.linewidth || 1) * dpr;
          ctx.setLineDash([4 * dpr, 2 * dpr]);
          ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + width, y); ctx.stroke();
        }
      }
      for (const l of vlines) {
        const x = Math.round(u.valToPos(l.x, "x", true)) + 0.5;
        ctx.strokeStyle = l.color || REF;
        ctx.lineWidth = dpr;
        ctx.setLineDash([1.5 * dpr, 2 * dpr]);
        ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke();
        if (l.label) {
          ctx.save(); ctx.translate(x + 3 * dpr, top + 4 * dpr); ctx.rotate(Math.PI / 2);
          ctx.fillStyle = "#4d4d4d"; ctx.font = `${10 * dpr}px sans-serif`; ctx.textBaseline = "bottom";
          ctx.fillText(l.label, 0, 0); ctx.restore();
        }
      }
      ctx.setLineDash([]);
      for (const p of plan) {
        if (!p.yerr) continue;
        const [ex, ey] = store.hist.get(p.yerr) || [[], []];
        const [mx, my] = store.hist.get(p.name) || [[], []];
        const err = new Map();
        for (let i = 0; i < ex.length; i++) err.set(ex[i], Math.abs(ey[i]));
        ctx.strokeStyle = p.color;
        ctx.lineWidth = 1.2 * dpr;
        ctx.beginPath();
        for (let i = 0; i < mx.length; i++) {
          const e = err.get(mx[i]);
          if (e === undefined || Number.isNaN(e)) continue;
          const x = u.valToPos(mx[i], "x", true), y0 = u.valToPos(my[i] - e, p.scale, true), y1 = u.valToPos(my[i] + e, p.scale, true);
          ctx.moveTo(x, y0); ctx.lineTo(x, y1);
          ctx.moveTo(x - 2.5 * dpr, y0); ctx.lineTo(x + 2.5 * dpr, y0);
          ctx.moveTo(x - 2.5 * dpr, y1); ctx.lineTo(x + 2.5 * dpr, y1);
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
      const r = 2.8 * dpr; // matplotlib's markersize=4 (points) at 100 dpi, in device pixels
      const [i0, i1] = u.series[0].idxs || [0, u.data[0].length - 1];
      for (const p of plan) {
        if (!p.marker) continue;
        const xs = u.data[0], ys = u.data[p.line];
        ctx.fillStyle = ctx.strokeStyle = p.color;
        ctx.lineWidth = 1.2 * dpr;
        ctx.beginPath();
        let filled = true;
        for (let i = i0; i <= i1; i++) {
          if (ys[i] == null || Number.isNaN(ys[i])) continue;
          filled = markerPath(ctx, p.marker, u.valToPos(xs[i], "x", true), u.valToPos(ys[i], p.scale, true), r);
        }
        if (filled) ctx.fill(); else ctx.stroke();
      }
      ctx.restore();
      placeLegend(u);
    };

    // matplotlib's loc="best", roughly: the corner whose box covers the fewest points. Coordinates are
    // CSS pixels within the plot area (u.over), which is what valToPos(..., false) returns.
    const placeLegend = (u) => {
      const lw = legend.offsetWidth, lh = legend.offsetHeight;
      const W = u.over.clientWidth, H = u.over.clientHeight;
      const corners = [[W - lw - 4, 4], [4, 4], [W - lw - 4, H - lh - 4], [4, H - lh - 4]];
      const counts = corners.map(() => 0);
      for (let s = 1; s < u.series.length; s++) {
        const d = u.data[s], stride = Math.max(1, Math.floor(d.length / 300));
        for (let i = 0; i < d.length; i += stride) {
          if (d[i] == null) continue;
          const px = u.valToPos(u.data[0][i], "x"), py = u.valToPos(d[i], u.series[s].scale);
          corners.forEach(([cx, cy], k) => { if (px >= cx && px <= cx + lw && py >= cy && py <= cy + lh) counts[k]++; });
        }
      }
      const best = counts.indexOf(Math.min(...counts));
      legend.style.left = corners[best][0] + "px";
      legend.style.top = corners[best][1] + "px";
    };

    const opts = {
      width: w, height: h, series, scales, axes,
      legend: { show: false },
      cursor: { drag: { x: false, y: false }, points: { size: 6 } },
      hooks: {
        draw: [draw],
        setCursor: [(u) => {
          const i = u.cursor.idx;
          if (i == null) { title.textContent = panel.title; title.classList.remove("lp-hover"); return; }
          const parts = [`${spec.xlabel} ${fmt(u.data[0][i])}`];
          for (const p of plan) parts.push(`${p.name} ${fmt(u.data[p.line][i])}`);
          title.textContent = parts.join("   "); // hover values replace the title while the cursor is on the plot
          title.classList.add("lp-hover");
        }],
      },
    };
    const u = new uPlot(opts, [[]].concat(series.slice(1).map(() => [])), box);
    u.over.appendChild(legend); // over the plot area, positioned by placeLegend
    return {
      panel, u, plan, smooth, extra,
      update() {
        const { xs, lists, place } = aligned(store.hist, names);
        const data = [xs];
        extra.y = hlines.y.map((l) => l.y);
        extra.y2 = hlines.y2.map((l) => l.y);
        plan.forEach((p, k) => {
          const [mx, my] = lists[k];
          if (p.raw >= 0) {
            data.push(place(mx, my));
            const range = spec.xlim ? spec.xlim[1] - spec.xlim[0] : mx.length ? mx[mx.length - 1] - mx[0] : 0;
            data.push(place(mx, mx.length > 1 ? twema(mx, my, smooth, range) : my));
          } else {
            data.push(place(mx, my));
          }
          if (p.yerr) { // error-bar ends count in the autoscaled range, as the caps do in matplotlib
            const [ex, ey] = store.hist.get(p.yerr) || [[], []];
            const err = new Map(ex.map((x, i) => [x, Math.abs(ey[i])]));
            for (let i = 0; i < mx.length; i++) { const e = err.get(mx[i]); if (e !== undefined && !Number.isNaN(e)) extra[p.scale].push(my[i] - e, my[i] + e); }
          }
        });
        u.setData(data);
      },
    };
  }

  function draw() {
    const t0 = performance.now();
    for (const c of charts) if (c.u) c.update();
    // uPlot redraws in a microtask queued by setData; this one runs after it, so the time includes the drawing
    queueMicrotask(() => {
      store.stats.draws += 1;
      store.stats.drawMs.push(performance.now() - t0);
      (window.__liveplot = window.__liveplot || {})[model.get("uid")] = store.stats;
    });
  }

  let queued = false;
  const onData = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; draw(); }); // at most one redraw per frame; none in a hidden tab
  };
  store.listeners.add(onData);
  const onSpec = () => { build(); draw(); };
  model.on("change:spec", onSpec);
  build();
  draw();
  let lastW = el.clientWidth;
  const ro = new ResizeObserver(() => {
    if (Math.abs(el.clientWidth - lastW) < 8) return;
    lastW = el.clientWidth;
    build();
    draw();
  });
  ro.observe(el);
  return () => {
    ro.disconnect();
    store.listeners.delete(onData);
    model.off("change:spec", onSpec);
    charts.forEach((c) => c.u && c.u.destroy());
  };
}

export default { initialize, render };
