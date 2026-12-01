(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const R = window.REPORT;
  const C = window.Charts;
  const fmt = C.fmtNum;
  const PIXELS = 1024 * 768;

  const store = {
    get(k, d) { try { const v = localStorage.getItem("pt." + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem("pt." + k, JSON.stringify(v)); } catch (e) { /* ignore */ } },
  };

  const state = {
    online: false, status: null, scenes: [], runs: [],
    engine: "gpu", kernel: "report", rng: "row", spp: 200, scene: "cornell", sceneEdited: false,
    current: null, compare: "reference", zoom: false, polling: false, jobType: null,
  };

  // ---------------------------------------------------------------- routing
  const pages = ["overview", "render", "benchmark", "findings"];
  let findingsDrawn = false;
  function route() {
    const p = (location.hash || "#overview").slice(1);
    const page = pages.includes(p) ? p : "overview";
    $$("section.page").forEach((s) => s.classList.toggle("active", s.id === "page-" + page));
    $$("nav.tabs a").forEach((a) => a.classList.toggle("active", a.dataset.page === page));
    if (page === "findings" && !findingsDrawn) { findingsDrawn = true; drawFindings(); }
    if (page === "benchmark") drawBenchmark();
    window.scrollTo({ top: 0 });
  }
  window.addEventListener("hashchange", route);

  // ------------------------------------------------------------------ theme
  const savedTheme = store.get("theme", null);
  if (savedTheme) document.documentElement.dataset.theme = savedTheme;
  $("#themeBtn").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    store.set("theme", next);
  });

  // -------------------------------------------------------------------- api
  async function api(path, body) {
    const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  }

  async function init() {
    route();
    setupStudio();
    setupBenchmark();
    setupLightbox();
    if (location.protocol === "file:") return goOffline();
    try {
      const [status, scenes, runs] = await Promise.all([api("/api/status"), api("/api/scenes"), api("/api/runs")]);
      state.online = true;
      state.status = status;
      state.scenes = scenes;
      state.runs = runs;
      applyStatus();
      fillScenes();
      renderHistory();
      if (runs.length) showRun(runs[0]);
      const job = await api("/api/job");
      if (job.status === "running") { state.jobType = job.type; startPolling(); }
      updateEstimate();
      drawBenchmark();
    } catch (e) {
      goOffline();
    }
  }

  function goOffline() {
    state.online = false;
    $("#offlineBanner").classList.add("on");
    setPill("bad", "Offline: findings only");
    $("#renderBtn").disabled = true;
    $("#benchBtn").disabled = true;
    $("#estimate").textContent = "Start the demo server (run_demo.bat) to render.";
    $("#benchEstimate").textContent = "Start the demo server (run_demo.bat) to benchmark.";
    state.scenes = [{ id: "cornell", name: "Classic Cornell box", description: "", text: "" }];
    fillScenes();
    drawBenchmark();
  }

  function setPill(kind, text, title) {
    const p = $("#statusPill");
    p.innerHTML = `<span class="dot ${kind}"></span><span></span>`;
    p.lastChild.textContent = text;
    p.title = title || text;
  }

  function applyStatus() {
    const s = state.status;
    const g = s.gpu || {};
    if (g.ok) {
      setPill("ok", `${g.name} · CC ${g.cc}`, `${g.name} · compute capability ${g.cc} · ${g.sms} SMs · ${g.memory_mb} MB · CUDA runtime ${g.runtime} / driver ${g.driver}` +
        (g.watchdog ? " · Windows display watchdog active: kernels are split into short launches" : " · no display watchdog"));
    } else if (s.cpu_exe) {
      setPill("warn", "GPU unavailable: CPU only", g.error || "");
    } else {
      setPill("bad", "Renderers not built: run build.bat", g.error || "");
    }
    const gpuOk = !!g.ok;
    $('#engineSeg button[data-v="gpu"]').disabled = !gpuOk;
    $('#engineSeg button[data-v="cpu"]').disabled = !s.cpu_exe;
    if (!gpuOk && s.cpu_exe) setSeg("engineSeg", "cpu");
    if (!gpuOk && !s.cpu_exe) $("#renderBtn").disabled = true;
    $$("#benchEngines .chip").forEach((c) => {
      const ok = c.dataset.v === "cpu" ? !!s.cpu_exe : gpuOk;
      if (!ok) { c.classList.remove("on"); c.disabled = true; }
    });
    const fp64 = /RTX|GeForce|Quadro T|MX/i.test(g.name || "");
    $("#kernelHint").textContent = fp64
      ? "GeForce/RTX GPUs run FP64 at 1/64 rate. Fast (FP32) is much quicker here."
      : "Report = the published kernel. Fast = FP32 version.";
  }

  // --------------------------------------------------------------- studio
  const SPP_CHIPS = [8, 40, 200, 1000, 1100, 2000, 5000];
  function setSeg(id, v) {
    $$(`#${id} button`).forEach((b) => b.classList.toggle("on", b.dataset.v === v));
  }
  function setupStudio() {
    const segs = { engineSeg: "engine", kernelSeg: "kernel", rngSeg: "rng" };
    for (const id in segs) {
      $(`#${id}`).addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (!b || b.disabled) return;
        state[segs[id]] = b.dataset.v;
        setSeg(id, b.dataset.v);
        if (id === "kernelSeg") { state.rng = b.dataset.v === "fast" ? "pixel" : "row"; setSeg("rngSeg", state.rng); }
        syncEngine();
        updateEstimate();
      });
    }
    const chips = $("#sppChips");
    SPP_CHIPS.forEach((v) => {
      const c = document.createElement("button");
      c.className = "chip"; c.textContent = v; c.dataset.v = v;
      c.addEventListener("click", () => { state.spp = v; $("#sppInput").value = v; syncSpp(); });
      chips.appendChild(c);
    });
    $("#sppInput").addEventListener("input", () => { state.spp = Math.max(4, parseInt($("#sppInput").value || "4", 10)); syncSpp(); });
    $("#sceneSelect").addEventListener("change", () => { state.scene = $("#sceneSelect").value; loadSceneText(); updateEstimate(); });
    $("#sceneText").addEventListener("input", () => { state.sceneEdited = true; $("#sceneHint").textContent = "Edited scene. MSE is only computed for the unmodified classic scene."; });
    $("#sceneReset").addEventListener("click", (e) => { e.preventDefault(); loadSceneText(); });
    $("#renderBtn").addEventListener("click", startRender);
    $("#cancelBtn").addEventListener("click", () => api("/api/cancel", {}).catch(() => {}));
    $("#zoomBtn").addEventListener("click", () => { state.zoom = !state.zoom; $("#stage").classList.toggle("zoom", state.zoom); $("#zoomBtn").classList.toggle("on", state.zoom); $("#zoomBtn").textContent = state.zoom ? "Fit" : "1:1 pixels"; });
    $("#compareSelect").addEventListener("change", () => { state.compare = $("#compareSelect").value; drawStage(); });
    $("#clearRuns").addEventListener("click", async () => {
      if (!state.online || !state.runs.length) return;
      if (!confirm("Delete all " + state.runs.length + " saved renders?")) return;
      await api("/api/runs/delete", { all: true });
      state.runs = []; state.current = null; renderHistory(); drawStage(); fillMetrics(null); drawBenchmark();
    });
    syncSpp();
    syncEngine();
  }
  function syncSpp() {
    $$("#sppChips .chip").forEach((c) => c.classList.toggle("on", +c.dataset.v === state.spp));
    updateEstimate();
  }
  function syncEngine() {
    const gpu = state.engine === "gpu";
    $("#kernelGroup").style.display = gpu ? "" : "none";
    $("#rngGroup").style.display = gpu ? "" : "none";
  }
  function fillScenes() {
    const sel = $("#sceneSelect");
    sel.innerHTML = state.scenes.map((s) => `<option value="${s.id}">${s.name}</option>`).join("");
    sel.value = state.scene;
    loadSceneText();
  }
  function loadSceneText() {
    const s = state.scenes.find((x) => x.id === state.scene) || state.scenes[0];
    if (!s) return;
    $("#sceneText").value = s.text || "";
    $("#sceneHint").textContent = s.description || "";
    state.sceneEdited = false;
  }

  function engineKey(r) { return r.engine === "cpu" ? "cpu" : "gpu-" + r.kernel; }
  function throughputFor(key) {
    const r = state.runs.find((x) => engineKey(x) === key && x.msamples_per_s > 0 && x.scene === "cornell") ||
      state.runs.find((x) => engineKey(x) === key && x.msamples_per_s > 0);
    return r ? r.msamples_per_s : null;
  }
  function estimateSeconds(key, spp) {
    const t = throughputFor(key);
    if (!t) return null;
    return (PIXELS * spp) / (t * 1e6) + (key === "cpu" ? 0 : 0.4);
  }
  function fmtDur(s) {
    if (s == null) return "?";
    if (s < 1) return s.toFixed(2) + " s";
    if (s < 90) return s.toFixed(1) + " s";
    if (s < 5400) return (s / 60).toFixed(1) + " min";
    return (s / 3600).toFixed(1) + " h";
  }
  function updateEstimate() {
    if (!state.online) return;
    const key = state.engine === "cpu" ? "cpu" : "gpu-" + state.kernel;
    const est = estimateSeconds(key, state.spp);
    const el = $("#estimate");
    el.classList.toggle("warn", est != null && est > 120);
    el.textContent = est == null
      ? "Estimated time: unknown until your first render with this engine. Start small (e.g. 40 spp)."
      : `Estimated time on this machine: ≈ ${fmtDur(est)}` + (est > 120 ? "  (long: consider fewer samples)" : "");
  }

  async function startRender() {
    if (!state.online) return;
    const body = { engine: state.engine, kernel: state.kernel, rng: state.rng, spp: state.spp, scene: state.scene };
    if (state.sceneEdited) body.scene_text = $("#sceneText").value;
    try {
      await api("/api/render", body);
      state.jobType = "render";
      $("#log").textContent = "";
      startPolling();
    } catch (e) {
      alert("Could not start render: " + e.message);
    }
  }

  function setBusy(busy) {
    $("#renderBtn").style.display = busy ? "none" : "";
    $("#cancelBtn").style.display = busy ? "" : "none";
    $("#benchBtn").textContent = busy ? "Cancel" : "Run benchmark";
    $("#benchBtn").classList.toggle("danger", busy);
    $("#benchBtn").classList.toggle("primary", !busy);
  }

  let pollTimer = null;
  function startPolling() {
    if (state.polling) return;
    state.polling = true;
    setBusy(true);
    const seen = new Set();
    const tick = async () => {
      let job;
      try { job = await api("/api/job"); } catch (e) { pollTimer = setTimeout(tick, 1000); return; }
      const pct = job.progress || 0;
      $("#progressBar").style.width = pct + "%";
      $("#benchBar").style.width = (job.type === "benchmark" ? pct : 0) + "%";
      if (job.log) { const log = $("#log"); log.textContent = job.log.join("\n"); log.scrollTop = log.scrollHeight; }
      const cur = job.current;
      if (cur) {
        const label = `${cur.engine === "cpu" ? "CPU" : "GPU · " + cur.kernel} · ${cur.spp} spp`;
        $("#viewTitle").textContent = `Rendering ${label}… ${Math.round(cur.progress)}%`;
        if (job.type === "benchmark") $("#benchStatus").textContent = `Run ${cur.step} of ${cur.of}: ${label} (${Math.round(cur.progress)}%)`;
      }
      for (const r of job.results || []) {
        if (seen.has(r.id)) continue;
        seen.add(r.id);
        if (!state.runs.find((x) => x.id === r.id)) state.runs.unshift(r);
        renderHistory();
        if (job.type === "render") showRun(r);
        drawBenchmark();
      }
      if (job.status === "running") { pollTimer = setTimeout(tick, 400); return; }
      state.polling = false;
      setBusy(false);
      $("#progressBar").style.width = job.status === "done" ? "100%" : "0%";
      setTimeout(() => { $("#progressBar").style.width = "0%"; }, 1200);
      if (job.status === "error") {
        $("#viewTitle").textContent = "Render failed";
        $("#benchStatus").textContent = "Error: " + job.error;
        alert("Render failed:\n" + job.error + "\n\nSee 'Renderer log' below the history for details.");
      } else if (job.status === "cancelled") {
        $("#viewTitle").textContent = "Cancelled";
        $("#benchStatus").textContent = "Cancelled.";
      } else if (job.type === "benchmark") {
        $("#benchStatus").textContent = `Finished ${job.results.length} runs.`;
      }
      if (state.current) $("#viewTitle").textContent = runTitle(state.current);
      updateEstimate();
      updateBenchPlan();
    };
    tick();
  }

  function runTitle(r) {
    return `${r.engine === "cpu" ? "CPU · OpenMP" : "GPU · " + (r.kernel === "fast" ? "fast FP32" : "report FP64")} · ${r.spp} spp · ${sceneName(r.scene)}`;
  }
  function sceneName(id) {
    const s = state.scenes.find((x) => x.id === id);
    return s ? s.name : id;
  }

  function showRun(r) {
    state.current = r;
    $("#viewTitle").textContent = runTitle(r);
    fillCompare();
    drawStage();
    fillMetrics(r);
    $$("#history .run").forEach((el) => el.classList.toggle("sel", el.dataset.id === r.id));
  }

  function fillCompare() {
    const cur = state.current;
    const opts = [`<option value="none">Nothing</option>`, `<option value="reference">25k-spp reference</option>`];
    for (const r of state.runs) if (!cur || r.id !== cur.id) opts.push(`<option value="${r.id}">${runTitle(r)}</option>`);
    const sel = $("#compareSelect");
    sel.innerHTML = opts.join("");
    if (!sel.querySelector(`option[value="${state.compare}"]`)) state.compare = cur && cur.scene === "cornell" ? "reference" : "none";
    sel.value = state.compare;
  }

  function imgUrl(r) { return "/runs/" + encodeURIComponent(r.image); }

  function drawStage() {
    const stage = $("#stage");
    const cur = state.current;
    stage.innerHTML = "";
    if (!cur) {
      stage.innerHTML = `<div class="empty">Your render appears here.<br>Try GPU · 200 spp on the classic scene.</div>`;
      return;
    }
    let other = null, otherLabel = "";
    if (state.compare === "reference") { other = "assets/reference.jpg"; otherLabel = "Reference · 25k spp"; }
    else if (state.compare !== "none") {
      const o = state.runs.find((x) => x.id === state.compare);
      if (o) { other = imgUrl(o); otherLabel = runTitle(o); }
    }
    const cmp = document.createElement("div");
    cmp.className = "cmp";
    if (!other) {
      cmp.innerHTML = `<img src="${imgUrl(cur)}" alt="Rendered image">`;
    } else {
      const pos = store.get("cmpPos", 50);
      cmp.style.setProperty("--pos", pos + "%");
      cmp.innerHTML = `<img class="b" src="${other}" alt="Comparison image"><div class="a"><img src="${imgUrl(cur)}" alt="Rendered image"></div>
        <div class="handle"></div><span class="tag l">This render</span><span class="tag r"></span>
        <input type="range" min="0" max="100" step="0.1" value="${pos}" aria-label="Comparison slider">`;
      cmp.querySelector(".tag.r").textContent = otherLabel;
      const range = cmp.querySelector("input");
      range.addEventListener("input", () => { cmp.style.setProperty("--pos", range.value + "%"); store.set("cmpPos", +range.value); });
    }
    stage.appendChild(cmp);
  }

  function fillMetrics(r) {
    const set = (id, v) => { $(id).textContent = v; };
    if (!r) { ["#mTime", "#mRate", "#mMse", "#mTrue", "#mDevice"].forEach((i) => set(i, "–")); return; }
    set("#mTime", fmtDur(r.kernel_s));
    $("#mTotal").textContent = r.engine === "gpu" ? `${fmtDur(r.total_s)} incl. setup · ${r.launches} launches` : "wall clock";
    set("#mRate", fmt(r.msamples_per_s));
    set("#mMse", r.mse_course == null ? "n/a" : r.mse_course.toFixed(2));
    $("#mMse").style.color = r.mse_course == null ? "" : r.mse_course < 52 ? "var(--good)" : "";
    set("#mTrue", r.mse_true == null ? "n/a" : fmt(r.mse_true));
    $("#mPsnr").textContent = r.psnr_db == null ? "only for the classic scene" : `PSNR ${r.psnr_db.toFixed(2)} dB`;
    set("#mDevice", r.device || "–");
    $("#mKernel").textContent = r.engine === "gpu" ? `${r.kernel} kernel · ${r.rng} seeds` : "OpenMP";
  }

  function renderHistory() {
    const h = $("#history");
    if (!state.runs.length) {
      h.innerHTML = `<p class="muted small">Renders you make are kept here (stored in <code>demo/runs</code>).</p>`;
      return;
    }
    h.innerHTML = "";
    for (const r of state.runs.slice(0, 60)) {
      const d = document.createElement("div");
      d.className = "run" + (state.current && state.current.id === r.id ? " sel" : "");
      d.dataset.id = r.id;
      const badge = r.engine === "cpu" ? `<span class="badge cpu">CPU</span>` : r.kernel === "fast" ? `<span class="badge fast">FP32</span>` : `<span class="badge gpu">FP64</span>`;
      d.innerHTML = `<img loading="lazy" src="${imgUrl(r)}" alt=""><div class="meta">${badge}<b>${r.spp} spp</b> · ${fmtDur(r.kernel_s)}<br>
        <span class="muted">${sceneName(r.scene)}${r.mse_course != null ? " · MSE " + r.mse_course.toFixed(1) : ""}</span></div>`;
      d.addEventListener("click", () => { showRun(r); window.scrollTo({ top: 0, behavior: "smooth" }); });
      h.appendChild(d);
    }
  }

  // ------------------------------------------------------------ benchmark
  const BENCH_SPP = [8, 40, 200, 1000, 2000, 5000];
  const bench = { engines: new Set(["gpu-report", "gpu-fast", "cpu"]), spp: new Set([8, 40, 200, 1000]) };
  function setupBenchmark() {
    const c = $("#benchSpp");
    BENCH_SPP.forEach((v) => {
      const b = document.createElement("button");
      b.className = "chip" + (bench.spp.has(v) ? " on" : ""); b.textContent = v; b.dataset.v = v;
      b.addEventListener("click", () => { bench.spp.has(v) ? bench.spp.delete(v) : bench.spp.add(v); b.classList.toggle("on"); updateBenchPlan(); });
      c.appendChild(b);
    });
    $$("#benchEngines .chip").forEach((b) => b.addEventListener("click", () => {
      if (b.disabled) return;
      const v = b.dataset.v;
      bench.engines.has(v) ? bench.engines.delete(v) : bench.engines.add(v);
      b.classList.toggle("on", bench.engines.has(v));
      updateBenchPlan();
    }));
    $("#cpuCap").addEventListener("change", updateBenchPlan);
    $("#benchBtn").addEventListener("click", async () => {
      if (state.polling) { api("/api/cancel", {}).catch(() => {}); return; }
      const runs = benchRuns();
      if (!runs.length) return;
      try {
        await api("/api/benchmark", { runs });
        state.jobType = "benchmark";
        $("#benchStatus").textContent = "Starting…";
        startPolling();
      } catch (e) { alert("Could not start benchmark: " + e.message); }
    });
    updateBenchPlan();
  }
  function benchRuns() {
    const cap = +$("#cpuCap").value;
    const spps = [...bench.spp].sort((a, b) => a - b);
    const out = [];
    const ok = (k) => bench.engines.has(k) && !($(`#benchEngines .chip[data-v="${k}"]`) || {}).disabled;
    for (const spp of spps) {
      if (ok("gpu-report")) out.push({ engine: "gpu", kernel: "report", rng: "row", spp });
      if (ok("gpu-fast")) out.push({ engine: "gpu", kernel: "fast", rng: "pixel", spp });
    }
    if (ok("cpu")) for (const spp of spps) if (spp <= cap) out.push({ engine: "cpu", spp });
    return out;
  }
  function updateBenchPlan() {
    const runs = benchRuns();
    $("#benchPlan").innerHTML = runs.length
      ? `${runs.length} renders: ` + runs.map((r) => `${r.engine === "cpu" ? "CPU" : r.kernel === "fast" ? "FP32" : "FP64"} ${r.spp}`).join(", ")
      : "Select at least one engine and sample count.";
    if (!state.online) return;
    let total = 0, unknown = false;
    for (const r of runs) {
      const e = estimateSeconds(r.engine === "cpu" ? "cpu" : "gpu-" + r.kernel, r.spp);
      if (e == null) unknown = true; else total += e;
    }
    const el = $("#benchEstimate");
    el.classList.toggle("warn", total > 600);
    el.textContent = unknown
      ? `Estimated time: ${total ? "≥ " + fmtDur(total) : "unknown"}. Some engines have no timing yet (render something small first for a better estimate).`
      : `Estimated time: ≈ ${fmtDur(total)}`;
  }

  function latestByKeySpp() {
    const map = new Map();
    for (const r of state.runs) {
      if (r.scene !== "cornell") continue;
      const k = engineKey(r) + "|" + r.spp;
      if (!map.has(k)) map.set(k, r); // runs are newest-first
    }
    return map;
  }

  function drawBenchmark() {
    if (!$("#page-benchmark").classList.contains("active")) return;
    const latest = latestByKeySpp();
    const pick = (key) => [...latest.values()].filter((r) => engineKey(r) === key).sort((a, b) => a.spp - b.spp);
    const mine = { report: pick("gpu-report"), fast: pick("gpu-fast"), cpu: pick("cpu") };
    const t = (r) => r.total_s;
    const gpuName = (state.status && state.status.gpu && state.status.gpu.name) || "your GPU";
    const series = [];
    if (mine.report.length) series.push({ name: "GPU FP64 (yours)", color: "--series-1", points: mine.report.map((r) => ({ x: r.spp, y: t(r), tip: `${r.spp} spp: ${fmtDur(t(r))}<br>${fmt(r.msamples_per_s)} Msamples/s` })) });
    if (mine.fast.length) series.push({ name: "GPU FP32 (yours)", color: "--series-3", points: mine.fast.map((r) => ({ x: r.spp, y: t(r), tip: `${r.spp} spp: ${fmtDur(t(r))}<br>${fmt(r.msamples_per_s)} Msamples/s` })) });
    if (mine.cpu.length) series.push({ name: "CPU (yours)", color: "--series-2", points: mine.cpu.map((r) => ({ x: r.spp, y: t(r), tip: `${r.spp} spp: ${fmtDur(t(r))}<br>${r.device}` })) });
    series.push({ name: "GPU (report)", color: "--series-1", dash: true, points: R.spp.map((s, i) => ({ x: s, y: R.gpuOptimized[i], tip: `${s} spp: ${R.gpuOptimized[i]} s (published)` })) });
    series.push({ name: "CPU (report)", color: "--series-2", dash: true, points: R.spp.map((s, i) => ({ x: s, y: R.cpu[i], tip: `${s} spp: ${R.cpu[i]} s (published)` })) });
    C.line($("#chBenchTime"), { series, xLog: true, yLog: true, xLabel: "samples per pixel", yLabel: "seconds", xName: "spp", yName: "seconds", xTicks: [8, 40, 200, 1000, 5000], height: 300 });

    // speedup
    const cpuBy = new Map(mine.cpu.map((r) => [r.spp, t(r)]));
    const spps = [...new Set([...mine.report, ...mine.fast].map((r) => r.spp))].filter((s) => cpuBy.has(s)).sort((a, b) => a - b);
    const bySpp = (arr) => new Map(arr.map((r) => [r.spp, t(r)]));
    const rep = bySpp(mine.report), fast = bySpp(mine.fast);
    const sp = (m, s) => (m.has(s) ? cpuBy.get(s) / m.get(s) : null);
    const pubIdx = (s) => R.spp.indexOf(s);
    const spSeries = [
      { name: "Published (report GPU)", color: "--series-1", dim: true, values: spps.map((s) => (pubIdx(s) >= 0 ? R.speedupOptimized[pubIdx(s)] : null)) },
      { name: `${gpuName} FP64`, color: "--series-1", values: spps.map((s) => sp(rep, s)) },
      { name: `${gpuName} FP32`, color: "--series-3", values: spps.map((s) => sp(fast, s)) },
    ].filter((s) => s.values.some((v) => v != null));
    if (spps.length) {
      C.bars($("#chBenchSpeedup"), { categories: spps.map((s) => s + " spp"), series: spSeries, valueFmt: (v) => fmt(v) + "×", yLabel: "speedup (×)", xName: "spp", height: 300 });
    } else {
      $("#chBenchSpeedup").innerHTML = `<p class="muted small">Run the CPU and at least one GPU kernel at the same sample count to see the speedup.</p>`;
    }

    // error vs time
    const mseS = [];
    const mk = (arr, name, color) => { const pts = arr.filter((r) => r.mse_course != null).map((r) => ({ x: t(r), y: r.mse_course, tip: `${r.spp} spp · ${fmtDur(t(r))}<br>course MSE ${r.mse_course.toFixed(2)} · true ${fmt(r.mse_true)}` })); if (pts.length) mseS.push({ name, color, points: pts }); };
    mk(mine.report, "GPU FP64 (yours)", "--series-1");
    mk(mine.fast, "GPU FP32 (yours)", "--series-3");
    mk(mine.cpu, "CPU (yours)", "--series-2");
    mseS.push({ name: "Report GPU (approx.)", color: "--series-1", dash: true, points: R.mseCurve.map((p) => ({ x: Math.max(p.t, 0.05), y: p.mse, tip: `${p.spp} spp · ≈${p.t} s · MSE ≈${p.mse}` })) });
    C.line($("#chBenchMse"), { series: mseS, xLog: true, xLabel: "seconds", yLabel: "course MSE", xName: "seconds", yName: "MSE", yMin: 0, refLines: [{ y: 52, label: "goal < 52" }], height: 300, table: false });

    // table
    const rows = [...mine.report, ...mine.fast, ...mine.cpu].sort((a, b) => a.spp - b.spp || engineKey(a).localeCompare(engineKey(b)));
    $("#benchTable").innerHTML = rows.length
      ? `<thead><tr><th>Engine</th><th>spp</th><th>Time</th><th>Msamples/s</th><th>Course MSE</th><th>True MSE</th><th>vs CPU</th></tr></thead><tbody>` +
        rows.map((r) => { const s = r.engine !== "cpu" && cpuBy.has(r.spp) ? (cpuBy.get(r.spp) / t(r)).toFixed(1) + "×" : "–";
          return `<tr><td>${r.engine === "cpu" ? "CPU" : "GPU " + (r.kernel === "fast" ? "FP32" : "FP64")}</td><td>${r.spp}</td><td>${fmtDur(t(r))}</td><td>${fmt(r.msamples_per_s)}</td><td>${r.mse_course == null ? "–" : r.mse_course.toFixed(2)}</td><td>${r.mse_true == null ? "–" : fmt(r.mse_true)}</td><td>${s}</td></tr>`; }).join("") + "</tbody>"
      : `<tbody><tr><td class="muted">No benchmark results yet.</td></tr></tbody>`;
  }

  // ------------------------------------------------------------- findings
  function drawFindings() {
    C.line($("#chTime"), {
      xLog: true, yLog: true, xLabel: "samples per pixel", yLabel: "seconds", xName: "spp", yName: "seconds", xTicks: R.spp, height: 300,
      series: [
        { name: "CPU (OpenMP)", color: "--series-2", endLabel: true, points: R.spp.map((s, i) => ({ x: s, y: R.cpu[i], tip: `${s} spp: ${R.cpu[i]} s` })) },
        { name: "GPU baseline", color: "--series-1", dash: true, points: R.spp.map((s, i) => ({ x: s, y: R.gpuBaseline[i], tip: `${s} spp: ${R.gpuBaseline[i]} s` })) },
        { name: "GPU optimized", color: "--series-1", endLabel: true, points: R.spp.map((s, i) => ({ x: s, y: R.gpuOptimized[i], tip: `${s} spp: ${R.gpuOptimized[i]} s<br>${R.speedupOptimized[i]}× faster than CPU` })) },
      ],
    });
    C.bars($("#chSpeedup"), {
      categories: R.spp.map((s) => String(s)), xLabel: "samples per pixel", xName: "spp", yLabel: "speedup (×)", height: 300,
      series: [{ name: "Optimized GPU vs CPU", color: "--series-1", values: R.speedupOptimized }],
      valueFmt: (v) => v.toFixed(1) + "×",
    });
    C.bars($("#chSteps"), {
      categories: R.steps.map((s) => s.short), yLabel: "seconds", xName: "step", height: 280,
      series: [{ name: "Kernel time", color: "--series-1", values: R.steps.map((s) => s.time),
        labels: R.steps.map((s, i) => i ? `${s.time} s (${(((s.time - R.steps[i - 1].time) / R.steps[i - 1].time) * 100).toFixed(1)}%)` : `${s.time} s`) }],
      valueFmt: (v) => v + " s", annotate: (ci) => R.steps[ci].name,
    });
    C.bars($("#chSol"), {
      categories: R.steps.map((s) => s.short), yLabel: "% of peak", xName: "step", height: 280,
      series: [
        { name: "SM (compute)", color: "--series-1", values: R.steps.map((s) => s.sm) },
        { name: "Memory", color: "--series-3", values: R.steps.map((s) => s.mem) },
      ],
      valueFmt: (v) => v.toFixed(0) + "%",
    });
    // nsight table
    let html = `<thead><tr><th>Metric</th><th>Baseline</th><th>Optimized</th><th>Change</th></tr></thead><tbody>`;
    let group = "";
    for (const [g, name, a, b, unit, higher] of R.nsight) {
      if (g !== group) { group = g; html += `<tr class="group"><td colspan="4">${g}</td></tr>`; }
      const ch = a === 0 ? 0 : ((b - a) / a) * 100;
      const better = higher == null ? null : higher ? b > a : b < a;
      const cls = higher == null || Math.abs(ch) < 2 ? "flat" : better ? "up" : "down";
      const arrow = Math.abs(ch) < 0.05 ? "" : ch > 0 ? "▲ " : "▼ ";
      const u = unit ? " " + unit : "";
      html += `<tr><td>${name}</td><td>${fmt(a)}${u}</td><td>${fmt(b)}${u}</td><td class="delta ${cls}">${arrow}${ch > 0 ? "+" : ""}${ch.toFixed(ch > -100 && Math.abs(ch) < 10 ? 1 : 0)}%</td></tr>`;
    }
    $("#nsightTable").innerHTML = html + "</tbody>";

    const fin = R.final;
    C.line($("#chMse"), {
      xLabel: "execution time (s), log scale", yLabel: "course MSE", xName: "seconds", yName: "MSE", yMin: 0, height: 300, xLog: true, xTicks: [0.05, 0.1, 0.5, 1, 5, 10, 50],
      refLines: [{ y: fin.target, label: "goal < 52" }],
      series: [
        { name: "GPU, varying spp", color: "--series-1", points: R.mseCurve.map((p) => ({ x: p.t, y: p.mse, label: [8, 200, 2000, 20000].includes(p.spp) ? p.spp + " spp" : "", tip: `${p.spp} spp<br>≈ ${p.t} s · MSE ≈ ${p.mse}` })) },
        { name: "Final: 1100 spp", color: "--series-3", noLine: true, points: [{ x: fin.time, y: fin.mse, highlight: true, label: "1100 spp", tip: `1100 spp<br>${fin.time} s · MSE ${fin.mse}` }] },
      ],
    });
    // gallery
    $("#gallery").innerHTML = R.spp.map((s) => `<figure><img loading="lazy" src="assets/report/spp_${s}.jpg" alt="Report render at ${s} samples per pixel" data-cap="GPU render from the report, ${s} samples per pixel"><figcaption>${s} spp</figcaption></figure>`).join("");
    // wrap-around chart
    const pts = [];
    for (let d = 0; d <= 40; d++) pts.push({ x: d, y: (d * d) % 256, tip: `|difference| = ${d}<br>counted as ${(d * d) % 256} (true: ${d * d})` });
    C.line($("#chWrap"), {
      xLabel: "pixel difference |a − b| (0–255 scale)", yLabel: "value added to 'MSE'", xName: "difference", yName: "counted", height: 230, table: false,
      series: [{ name: "evaluate.py (uint8)", color: "--series-2", points: pts }],
    });
    $("#mseTable").innerHTML = `<thead><tr><th>spp</th><th>Course MSE</th><th>True MSE</th><th>Source</th></tr></thead><tbody>` +
      R.portMse.map((r) => `<tr><td>${r.spp}</td><td>${r.course.toFixed(2)}</td><td>${fmt(r.trueMse)}</td><td>${r.src}</td></tr>`).join("") +
      `</tbody>`;
    $("#precTable").innerHTML = `<thead><tr><th>Sphere</th><th>Naïve FP32</th><th>Anchored FP32</th></tr></thead><tbody>` +
      R.precision.map((r) => `<tr><td>${r.sphere}</td><td>${r.naive}</td><td>${r.anchored}</td></tr>`).join("") + `</tbody>`;
    const figs = [
      ["chart_cpu_vs_gpu_speedup.png", "Speedup with CUDA (baseline kernel)"],
      ["chart_speed_of_light.png", "GPU utilization (Nsight): optimized (blue) vs baseline (brown)"],
      ["chart_memory.png", "Memory workload analysis"],
      ["chart_warp_stalls.png", "Warp state statistics"],
      ["chart_final_speedup.png", "Final speedup (optimized kernel)"],
      ["chart_mse_vs_time.png", "MSE vs. execution time"],
    ];
    $("#reportFigures").innerHTML = figs.map(([f, c]) => `<figure class="card" style="padding:10px;margin:0"><img loading="lazy" src="assets/report/${f}" alt="${c}" data-cap="${c}" style="aspect-ratio:auto;object-fit:contain;background:#fff"><figcaption>${c}</figcaption></figure>`).join("");
  }

  // ------------------------------------------------------------- lightbox
  function setupLightbox() {
    const lb = $("#lightbox");
    document.addEventListener("click", (e) => {
      const img = e.target.closest(".gallery img, .crops img");
      if (img) {
        lb.querySelector("img").src = img.src;
        lb.querySelector("p").textContent = img.dataset.cap || img.alt;
        lb.classList.add("on");
      } else if (e.target.closest("#lightbox")) {
        lb.classList.remove("on");
      }
    });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") lb.classList.remove("on"); });
  }

  init();
})();
