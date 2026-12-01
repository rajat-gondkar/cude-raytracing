"""Local web demo for the CUDA path tracer.

Serves the demo UI and runs the renderers (cu_smallpt / smallpt_cpu) on
request. Python 3.8+ standard library only - nothing to pip install.

    python demo/server.py            (or double-click run_demo.bat on Windows)

Options:
    --port N         port to listen on (default 8765, next free one is used)
    --no-browser     do not open the browser automatically
    --gpu PATH       path to the cu_smallpt executable (auto-detected)
    --cpu PATH       path to the CPU baseline executable (auto-detected)
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

DEMO = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DEMO)
RUNS = os.path.join(DEMO, "runs")
SCENES = os.path.join(DEMO, "scenes")
HISTORY = os.path.join(RUNS, "history.json")
REF_PPM = os.path.join(ROOT, "smallpt", "result_25k.ppm")
REF_PNG = os.path.join(ROOT, "smallpt", "result_25k.png")
EXE = ".exe" if os.name == "nt" else ""

SCENE_INFO = {
    "cornell": ("Classic Cornell box",
                "The project's scene (smallpt/input.txt). The only scene with a 25k-spp reference, so MSE is reported."),
    "trio": ("Mirror, glass, diffuse", "Three smaller spheres in the same room."),
    "gallery": ("Sphere gallery", "Tinted glass, mirror and coloured diffuse spheres."),
    "small_light": ("Small light bulb",
                    "A small bright bulb replaces the ceiling light. Pure path tracing rarely hits small "
                    "lights, so this stays noisy for much longer - a good stress test."),
}
SCENE_ORDER = ["cornell", "trio", "gallery", "small_light"]

GPU_CANDIDATES = [
    "bin/cu_smallpt" + EXE, "smallpt/build/Release/cu_smallpt" + EXE, "build/Release/cu_smallpt" + EXE,
    "smallpt/build/cu_smallpt" + EXE, "build/cu_smallpt" + EXE, "smallpt/cu_smallpt" + EXE,
]
CPU_CANDIDATES = [
    "bin/smallpt_cpu" + EXE, "smallpt/build/Release/smallpt_cpu" + EXE, "build/Release/smallpt_cpu" + EXE,
    "smallpt/build/smallpt_cpu" + EXE, "build/smallpt_cpu" + EXE, "smallpt/smallpt" + EXE,
]


def rel(path):
    """Path relative to the project root when possible (relpath fails across Windows drives)."""
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:
        return path


def find_exe(override, candidates):
    if override:
        p = os.path.abspath(override)
        return p if os.path.isfile(p) else None
    for c in candidates:
        p = os.path.join(ROOT, c)
        if os.path.isfile(p):
            return p
    return None


class State:
    def __init__(self, gpu, cpu):
        self.gpu = gpu
        self.cpu = cpu
        self.lock = threading.Lock()
        self.job = None          # dict describing the current/last job
        self.proc = None
        self.cancel = False
        self.gpu_info = None
        self.history = self._load_history()

    # ---- history -------------------------------------------------------------
    def _load_history(self):
        try:
            with open(HISTORY, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [r for r in data if os.path.exists(os.path.join(RUNS, r.get("image", "")))]
        except (OSError, ValueError):
            return []

    def save_history(self):
        os.makedirs(RUNS, exist_ok=True)
        tmp = HISTORY + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=1)
        os.replace(tmp, HISTORY)

    # ---- device info -----------------------------------------------------------
    def query_gpu(self):
        if not self.gpu:
            return {"ok": False, "error": "cu_smallpt executable not found - run build.bat first"}
        try:
            out = subprocess.run([self.gpu, "--info"], capture_output=True, text=True, timeout=60, cwd=ROOT)
            line = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
            return json.loads(line) if line else {"ok": False, "error": out.stderr.strip() or "no output"}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}


def scene_list():
    out = []
    for sid in SCENE_ORDER:
        path = os.path.join(SCENES, sid + ".txt")
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        name, desc = SCENE_INFO[sid]
        out.append({"id": sid, "name": name, "description": desc, "text": text, "has_reference": sid == "cornell"})
    return out


def normalize_scene(text):
    lines = []
    for ln in text.replace("\r", "").split("\n"):
        ln = ln.split("#", 1)[0].strip()
        if ln:
            lines.append(re.sub(r"[\s,]+", ",", ln))
    return "\n".join(lines)


CORNELL_NORMALIZED = None


def run_one(state, job, spec, step_index, step_count):
    """Runs a single render. Returns the result record (or raises)."""
    engine = spec["engine"]
    exe = state.gpu if engine == "gpu" else state.cpu
    if not exe:
        raise RuntimeError(("GPU" if engine == "gpu" else "CPU") + " executable not found - run build.bat first")
    os.makedirs(RUNS, exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    image_name = run_id + ".bmp"
    scene_id = spec.get("scene", "cornell")
    scene_text = spec.get("scene_text")
    if scene_text is not None and scene_text.strip():
        scene_path = os.path.join(RUNS, run_id + "_scene.txt")
        with open(scene_path, "w", encoding="utf-8") as f:
            f.write(scene_text)
        is_cornell = normalize_scene(scene_text) == CORNELL_NORMALIZED
        if not is_cornell:
            scene_id = "custom" if scene_id == "cornell" else scene_id + " (edited)"
        elif scene_id != "cornell":
            scene_id = "cornell"
    else:
        scene_path = os.path.join(SCENES, scene_id + ".txt")
        is_cornell = scene_id == "cornell"
    spp = max(1, min(int(spec.get("spp", 40)), 100000))
    cmd = [exe, str(spp), scene_path, "-o", os.path.join(RUNS, image_name), "--json", "--progress"]
    if is_cornell and os.path.exists(REF_PPM):
        cmd += ["--ref", REF_PPM]
    if engine == "gpu":
        cmd += ["--kernel", spec.get("kernel", "report"), "--rng", spec.get("rng", "row")]
        if spec.get("target_ms"):
            cmd += ["--target-ms", str(int(spec["target_ms"]))]
    elif spec.get("threads"):
        cmd += ["--threads", str(int(spec["threads"]))]

    with state.lock:
        job["current"] = {"engine": engine, "spp": spp, "kernel": spec.get("kernel"), "step": step_index + 1,
                          "of": step_count, "progress": 0}
        job["log"].append("$ " + " ".join(rel(c) if os.path.isabs(c) else c for c in cmd))

    flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, creationflags=flags)
    with state.lock:
        state.proc = proc
    result = None
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith("PROGRESS "):
            try:
                pct = float(line.split()[1])
            except ValueError:
                continue
            with state.lock:
                job["current"]["progress"] = pct
                job["progress"] = (step_index + pct / 100.0) / step_count * 100.0
        elif line.startswith("RESULT_JSON "):
            try:
                result = json.loads(line[len("RESULT_JSON "):])
            except ValueError:
                pass
        elif line:
            with state.lock:
                job["log"].append(line)
                del job["log"][:-200]
    proc.wait()
    with state.lock:
        state.proc = None
    failed = state.cancel or not result or not result.get("ok")
    if failed:  # don't leave half-written files behind
        for f in (image_name, run_id + "_scene.txt"):
            try:
                os.remove(os.path.join(RUNS, f))
            except OSError:
                pass
    if state.cancel:
        raise RuntimeError("cancelled")
    if not result or not result.get("ok"):
        err = (result or {}).get("error") or "renderer exited with code %d" % proc.returncode
        if proc.returncode and os.name == "nt" and proc.returncode in (3221225781, -1073741515):
            err += " (a required DLL is missing - rebuild with build.bat)"
        raise RuntimeError(err)
    record = {
        "id": run_id, "created": time.time(), "image": image_name, "scene": scene_id,
        "engine": engine, "kernel": result.get("kernel"), "rng": result.get("rng"),
        "spp": result.get("spp"), "device": result.get("device"),
        "kernel_s": result.get("kernel_s"), "total_s": result.get("total_s"),
        "launches": result.get("launches"), "msamples_per_s": result.get("msamples_per_s"),
        "mse_course": result.get("mse_course") if result.get("mse_course", -1) >= 0 else None,
        "mse_true": result.get("mse_true") if result.get("mse_true", -1) >= 0 else None,
        "psnr_db": result.get("psnr_db") if result.get("psnr_db", -1) >= 0 else None,
        "benchmark": job.get("benchmark_id"),
    }
    with state.lock:
        state.history.insert(0, record)
        state.save_history()
        job["results"].append(record)
    return record


def job_worker(state, job, specs):
    try:
        for i, spec in enumerate(specs):
            if state.cancel:
                raise RuntimeError("cancelled")
            run_one(state, job, spec, i, len(specs))
        with state.lock:
            job["status"] = "done"
            job["progress"] = 100
    except Exception as exc:  # noqa: BLE001
        with state.lock:
            job["status"] = "cancelled" if str(exc) == "cancelled" else "error"
            job["error"] = str(exc)
            job["log"].append("error: " + str(exc))
    finally:
        with state.lock:
            job["finished"] = time.time()


class Handler(SimpleHTTPRequestHandler):
    state = None  # set in main()

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=DEMO, **kw)

    def log_message(self, fmt, *args):  # keep the console quiet
        if not self.path.startswith("/api/job"):
            sys.stderr.write("  %s\n" % (fmt % args))

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except ValueError:
            return {}

    def send_file(self, path, ctype):
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        st = self.state
        path = urlparse(self.path).path
        if path == "/api/status":
            with st.lock:
                busy = bool(st.job and st.job["status"] == "running")
            if st.gpu_info is None:
                st.gpu_info = st.query_gpu()
            return self.send_json({
                "gpu_exe": rel(st.gpu) if st.gpu else None,
                "cpu_exe": rel(st.cpu) if st.cpu else None,
                "gpu": st.gpu_info, "cpu_threads": os.cpu_count(),
                "platform": platform.platform(), "cpu_name": platform.processor() or platform.machine(),
                "busy": busy, "has_reference": os.path.exists(REF_PPM),
            })
        if path == "/api/scenes":
            return self.send_json(scene_list())
        if path == "/api/runs":
            with st.lock:
                return self.send_json(st.history)
        if path == "/api/job":
            with st.lock:
                return self.send_json(st.job or {"status": "idle"})
        if path.startswith("/runs/"):
            name = os.path.basename(unquote(path[len("/runs/"):]))
            if not re.fullmatch(r"[\w.-]+\.bmp", name):
                return self.send_error(404)
            return self.send_file(os.path.join(RUNS, name), "image/bmp")
        if path == "/reference.png":
            return self.send_file(REF_PNG, "image/png")
        if path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        st = self.state
        path = urlparse(self.path).path
        body = self.read_json()
        if path in ("/api/render", "/api/benchmark"):
            if path == "/api/render":
                specs = [body]
                bench_id = None
            else:
                specs = body.get("runs") or []
                bench_id = "bench-" + uuid.uuid4().hex[:8]
                for s in specs:
                    s.setdefault("scene", "cornell")
            if not specs:
                return self.send_json({"error": "nothing to run"}, 400)
            with st.lock:
                if st.job and st.job["status"] == "running":
                    return self.send_json({"error": "a render is already running"}, 409)
                st.cancel = False
                st.job = {"id": uuid.uuid4().hex[:8], "type": "benchmark" if bench_id else "render",
                          "benchmark_id": bench_id, "status": "running", "progress": 0, "started": time.time(),
                          "log": [], "results": [], "current": None, "total": len(specs)}
                job = st.job
            threading.Thread(target=job_worker, args=(st, job, specs), daemon=True).start()
            return self.send_json({"ok": True, "job": job["id"]})
        if path == "/api/cancel":
            with st.lock:
                st.cancel = True
                if st.proc:
                    try:
                        st.proc.kill()
                    except OSError:
                        pass
            return self.send_json({"ok": True})
        if path == "/api/runs/delete":
            ids = set(body.get("ids") or [])
            with st.lock:
                keep = []
                for r in st.history:
                    if r["id"] in ids or body.get("all"):
                        for f in (r.get("image"), r["id"] + "_scene.txt"):
                            try:
                                os.remove(os.path.join(RUNS, f))
                            except OSError:
                                pass
                    else:
                        keep.append(r)
                st.history = keep
                st.save_history()
            return self.send_json({"ok": True})
        self.send_error(404)


def main():
    global CORNELL_NORMALIZED
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--gpu", default=os.environ.get("CU_SMALLPT"))
    ap.add_argument("--cpu", default=os.environ.get("SMALLPT_CPU"))
    args = ap.parse_args()

    with open(os.path.join(SCENES, "cornell.txt"), "r", encoding="utf-8") as f:
        CORNELL_NORMALIZED = normalize_scene(f.read())

    gpu = find_exe(args.gpu, GPU_CANDIDATES)
    cpu = find_exe(args.cpu, CPU_CANDIDATES)
    Handler.state = State(gpu, cpu)
    print("GPU renderer :", gpu or "NOT FOUND (run build.bat)")
    print("CPU renderer :", cpu or "NOT FOUND (run build.bat)")

    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        print("could not find a free port")
        return 1
    url = "http://127.0.0.1:%d/" % server.server_address[1]
    print("\n  Demo running at %s   (Ctrl+C to stop)\n" % url)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        st = Handler.state
        if st.proc:
            st.proc.kill()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
