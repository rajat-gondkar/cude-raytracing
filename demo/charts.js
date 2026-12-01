// Tiny dependency-free SVG charts (line + bar) with hover tooltips, a legend
// and a data-table view. Colours are CSS custom properties (see style.css).
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs || {}) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  };
  const fmtNum = (v) => {
    if (v == null || isNaN(v)) return "–";
    const a = Math.abs(v);
    if (Number.isInteger(v)) return v.toLocaleString();
    if (a >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 0 });
    if (a >= 100) return v.toFixed(0);
    if (a >= 10) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    if (a === 0) return "0";
    return String(parseFloat(v.toPrecision(2)));
  };

  // ---- shared tooltip ----------------------------------------------------
  let tip;
  function showTip(evt, html) {
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "chart-tip";
      document.body.appendChild(tip);
    }
    tip.innerHTML = html;
    tip.style.display = "block";
    const pad = 14, r = tip.getBoundingClientRect();
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - pad;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }
  function hideTip() { if (tip) tip.style.display = "none"; }

  // ---- scales --------------------------------------------------------------
  function scale(domain, range, log) {
    const [d0, d1] = log ? domain.map(Math.log10) : domain;
    const f = (v) => range[0] + ((log ? Math.log10(v) : v) - d0) / (d1 - d0 || 1) * (range[1] - range[0]);
    return f;
  }
  function niceTicks(min, max, count) {
    const span = max - min || 1;
    const step0 = Math.pow(10, Math.floor(Math.log10(span / count)));
    const err = span / count / step0;
    const step = step0 * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1);
    const out = [];
    for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function logTicks(min, max) {
    const out = [];
    for (let e = Math.floor(Math.log10(min)); e <= Math.ceil(Math.log10(max)); e++) {
      for (const m of [1, 2, 5]) {
        const v = m * Math.pow(10, e);
        if (v >= min * 0.999 && v <= max * 1.001) out.push(v);
      }
    }
    return out;
  }

  function frame(container, opts) {
    container.innerHTML = "";
    container.classList.add("chart");
    if (opts.legend !== false && opts.series && opts.series.length > 1) {
      const lg = document.createElement("div");
      lg.className = "chart-legend";
      for (const s of opts.series) {
        const it = document.createElement("span");
        it.className = "lg-item";
        it.innerHTML = `<svg width="22" height="10"><line x1="1" y1="5" x2="21" y2="5" stroke="var(${s.color})" stroke-width="${s.bar ? 8 : 2.5}" ${s.dash ? 'stroke-dasharray="4 3"' : ""} stroke-linecap="round"/></svg>${s.name}`;
        lg.appendChild(it);
      }
      container.appendChild(lg);
    }
    const wrap = document.createElement("div");
    wrap.className = "chart-plot";
    container.appendChild(wrap);
    const W = Math.max(280, wrap.clientWidth || container.clientWidth || 600);
    const H = opts.height || 300;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", height: H, role: "img" }, wrap);
    if (opts.title) el("title", {}, svg).textContent = opts.title;
    return { svg, W, H, wrap };
  }

  function tableView(container, headers, rows) {
    const d = document.createElement("details");
    d.className = "chart-table";
    d.innerHTML = `<summary>Show data table</summary>`;
    const t = document.createElement("table");
    t.innerHTML = `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows
      .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`)
      .join("")}</tbody>`;
    d.appendChild(t);
    container.appendChild(d);
  }

  // ---- line chart ----------------------------------------------------------
  // opts: { series:[{name,color,dash,points:[{x,y,label,tip}]}], xLog, yLog,
  //         xLabel, yLabel, xFmt, yFmt, refLines:[{y,label}], height, yMin }
  function line(container, opts) {
    const draw = () => {
      const { svg, W, H } = frame(container, opts);
      const m = { l: 56, r: 18, t: 14, b: 44 };
      const pts = opts.series.flatMap((s) => s.points);
      if (!pts.length) {
        el("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "axis-label" }, svg).textContent =
          opts.empty || "No data yet";
        return;
      }
      let xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
      (opts.refLines || []).forEach((r) => ys.push(r.y));
      let x0 = Math.min(...xs), x1 = Math.max(...xs);
      let y0 = opts.yMin != null ? opts.yMin : Math.min(...ys), y1 = Math.max(...ys);
      if (opts.xLog) { x0 /= 1.4; x1 *= 1.4; } else { const p = (x1 - x0) * 0.05 || 1; x0 = Math.max(opts.xMin ?? -Infinity, x0 - p); x1 += p; }
      if (opts.yLog) { y0 /= 1.5; y1 *= 1.5; } else { y1 += (y1 - y0) * 0.08 || 1; if (opts.yMin == null) y0 = Math.min(0, y0); }
      const sx = scale([x0, x1], [m.l, W - m.r], opts.xLog);
      const sy = scale([y0, y1], [H - m.b, m.t], opts.yLog);
      const g = el("g", { class: "grid" }, svg);
      const yt = opts.yLog ? logTicks(y0, y1) : niceTicks(y0, y1, 5);
      for (const v of yt) {
        el("line", { x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, g);
        el("text", { x: m.l - 8, y: sy(v) + 4, "text-anchor": "end", class: "tick" }, svg).textContent = (opts.yFmt || fmtNum)(v);
      }
      let xt = opts.xTicks || (opts.xLog ? logTicks(x0, x1) : niceTicks(x0, x1, Math.max(3, Math.floor(W / 90))));
      if (opts.xLog && xt.length > W / 45) xt = xt.filter((v) => /^1/.test(String(v)));
      for (const v of xt) {
        el("text", { x: sx(v), y: H - m.b + 18, "text-anchor": "middle", class: "tick" }, svg).textContent = (opts.xFmt || fmtNum)(v);
      }
      el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, svg);
      if (opts.xLabel) el("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", class: "axis-label" }, svg).textContent = opts.xLabel;
      if (opts.yLabel) el("text", { x: 14, y: (m.t + H - m.b) / 2, "text-anchor": "middle", class: "axis-label", transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})` }, svg).textContent = opts.yLabel;
      for (const r of opts.refLines || []) {
        el("line", { x1: m.l, x2: W - m.r, y1: sy(r.y), y2: sy(r.y), class: "ref-line" }, svg);
        el("text", { x: W - m.r - 4, y: sy(r.y) - 6, "text-anchor": "end", class: "ref-label" }, svg).textContent = r.label;
      }
      for (const s of opts.series) {
        const ps = s.points.slice().sort((a, b) => a.x - b.x);
        if (ps.length > 1 && !s.noLine)
          el("path", { d: ps.map((p, i) => `${i ? "L" : "M"}${sx(p.x)},${sy(p.y)}`).join(""), fill: "none", stroke: `var(${s.color})`, "stroke-width": 2, "stroke-dasharray": s.dash ? "6 4" : "", "stroke-linejoin": "round" }, svg);
        for (const p of ps) {
          el("circle", { cx: sx(p.x), cy: sy(p.y), r: p.highlight ? 6 : 4, fill: s.dash ? "var(--surface-1)" : `var(${s.color})`, stroke: s.dash ? `var(${s.color})` : "var(--surface-1)", "stroke-width": 2 }, svg);
          if (p.label) el("text", { x: sx(p.x) + 8, y: sy(p.y) - 8, class: "point-label" }, svg).textContent = p.label;
          const hit = el("circle", { cx: sx(p.x), cy: sy(p.y), r: 12, fill: "transparent", class: "hit" }, svg);
          hit.addEventListener("mousemove", (e) => showTip(e, `<b>${s.name}</b><br>${p.tip || `${opts.xName || "x"}: ${fmtNum(p.x)}<br>${opts.yName || "y"}: ${fmtNum(p.y)}`}`));
          hit.addEventListener("mouseleave", hideTip);
        }
        if (s.endLabel && ps.length) {
          const p = ps[ps.length - 1];
          el("text", { x: Math.min(sx(p.x) + 8, W - m.r - 4), y: sy(p.y) + 16, class: "series-label", "text-anchor": sx(p.x) > W - 90 ? "end" : "start" }, svg).textContent = s.name;
        }
      }
      if (opts.table !== false) {
        const xsAll = [...new Set(pts.map((p) => p.x))].sort((a, b) => a - b);
        tableView(container, [opts.xName || "x", ...opts.series.map((s) => s.name)],
          xsAll.map((x) => [fmtNum(x), ...opts.series.map((s) => { const p = s.points.find((q) => q.x === x); return p ? fmtNum(p.y) : "–"; })]));
      }
    };
    draw();
    observe(container, draw);
  }

  // ---- (grouped) bar chart ------------------------------------------------
  // opts: { categories:[..], series:[{name,color,values:[..],labels:[..]}],
  //         yLabel, yFmt, valueFmt, height, annotate:(ci,si)=>string }
  function bars(container, opts) {
    const draw = () => {
      const series = opts.series.map((s) => ({ ...s, bar: true }));
      const { svg, W, H } = frame(container, { ...opts, series });
      const m = { l: 52, r: 12, t: 22, b: opts.xLabel ? 50 : 34 };
      const vals = series.flatMap((s) => s.values.filter((v) => v != null));
      const yMax = Math.max(...vals, 0) * 1.12 || 1;
      const sy = scale([0, yMax], [H - m.b, m.t]);
      const g = el("g", { class: "grid" }, svg);
      for (const v of niceTicks(0, yMax, 5)) {
        el("line", { x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, g);
        el("text", { x: m.l - 8, y: sy(v) + 4, "text-anchor": "end", class: "tick" }, svg).textContent = (opts.yFmt || fmtNum)(v);
      }
      const n = opts.categories.length, k = series.length;
      const band = (W - m.l - m.r) / n;
      const gap = 2, bw = Math.min(56, (band * 0.7 - gap * (k - 1)) / k);
      opts.categories.forEach((c, ci) => {
        const cx = m.l + band * ci + band / 2;
        el("text", { x: cx, y: H - m.b + 18, "text-anchor": "middle", class: "tick" }, svg).textContent = c;
        series.forEach((s, si) => {
          const v = s.values[ci];
          if (v == null) return;
          const x = cx - (k * bw + (k - 1) * gap) / 2 + si * (bw + gap);
          const y = sy(v), h = Math.max(1, H - m.b - y), r = Math.min(4, bw / 2, h);
          // rounded top, square base
          el("path", { d: `M${x},${H - m.b} V${y + r} Q${x},${y} ${x + r},${y} H${x + bw - r} Q${x + bw},${y} ${x + bw},${y + r} V${H - m.b} Z`, fill: `var(${s.color})`, opacity: s.dim ? 0.45 : 1 }, svg);
          const lbl = s.labels ? s.labels[ci] : (opts.valueFmt || fmtNum)(v);
          if (lbl && opts.showValues !== false) el("text", { x: x + bw / 2, y: y - 6, "text-anchor": "middle", class: "bar-label" }, svg).textContent = lbl;
          const hit = el("rect", { x: x - 2, y: m.t, width: bw + 4, height: H - m.b - m.t, fill: "transparent", class: "hit" }, svg);
          hit.addEventListener("mousemove", (e) => showTip(e, `<b>${c}</b><br>${s.name}: ${(opts.valueFmt || fmtNum)(v)}${opts.annotate ? "<br>" + opts.annotate(ci, si) : ""}`));
          hit.addEventListener("mouseleave", hideTip);
        });
      });
      el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, svg);
      if (opts.yLabel) el("text", { x: 14, y: (m.t + H - m.b) / 2, "text-anchor": "middle", class: "axis-label", transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})` }, svg).textContent = opts.yLabel;
      if (opts.xLabel) el("text", { x: (m.l + W - m.r) / 2, y: H - 8, "text-anchor": "middle", class: "axis-label" }, svg).textContent = opts.xLabel;
      if (opts.table !== false)
        tableView(container, [opts.xName || "", ...series.map((s) => s.name)],
          opts.categories.map((c, ci) => [c, ...series.map((s) => (s.values[ci] == null ? "–" : fmtNum(s.values[ci])))]));
    };
    draw();
    observe(container, draw);
  }

  const observers = new WeakMap();
  function observe(container, draw) {
    if (!window.ResizeObserver) return;
    const old = observers.get(container);
    if (old) old.disconnect();
    let w = container.clientWidth, raf = 0;
    const ro = new ResizeObserver(() => {
      if (Math.abs(container.clientWidth - w) < 4) return;
      w = container.clientWidth;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => { const open = container.querySelector("details[open]"); draw(); if (open) { const d = container.querySelector("details"); if (d) d.open = true; } });
    });
    ro.observe(container);
    observers.set(container, ro);
  }

  window.Charts = { line, bars, fmtNum, showTip, hideTip };
})();
