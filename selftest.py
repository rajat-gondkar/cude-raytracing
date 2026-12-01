"""End-to-end self test for the renderers (standard library only).

    python selftest.py                 # Windows: after build.bat
    python selftest.py --quick         # fewer samples

Checks:
  1. the GPU is visible to cu_smallpt (--info)
  2. chunked launches are exact: rendering with tiny launches (--target-ms 20)
     gives a byte-identical image to big launches (--target-ms 5000)
  3. both GPU kernels converge to the reference (course MSE close to the
     values measured for the project: ~85.5 at 200 spp)
  4. FP32 and FP64 kernels agree
  5. the CPU baseline runs and agrees too
"""
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
EXE = ".exe" if os.name == "nt" else ""
OUT = os.path.join(ROOT, "build", "selftest")


def find(names):
    for n in names:
        p = os.path.join(ROOT, n + EXE)
        if os.path.isfile(p):
            return p
    return None


GPU = find(["bin/cu_smallpt", "smallpt/build/Release/cu_smallpt", "smallpt/build/cu_smallpt", "build/cu_smallpt", "smallpt/cu_smallpt"])
CPU = find(["bin/smallpt_cpu", "smallpt/build/Release/smallpt_cpu", "smallpt/build/smallpt_cpu", "build/smallpt_cpu", "smallpt/smallpt"])
SCENE = os.path.join(ROOT, "smallpt", "input.txt")
REF = os.path.join(ROOT, "smallpt", "result_25k.ppm")

failures = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        failures.append(msg)


def render(exe, spp, out, *extra):
    cmd = [exe, str(spp), SCENE, "-o", out, "--ref", REF, "--json"] + list(extra)
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON ")]
    if not line:
        print(p.stdout, p.stderr)
        raise RuntimeError("no result from " + " ".join(cmd))
    r = json.loads(line[-1][len("RESULT_JSON "):])
    if not r.get("ok"):
        raise RuntimeError(r.get("error"))
    print("        %-34s %7.2f s  course MSE %6.2f  true MSE %8.1f  (%d launches)" % (
        " ".join(extra) or "default", r["kernel_s"], r["mse_course"], r["mse_true"], r.get("launches", 0)))
    r["wall"] = time.time() - t
    return r


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def main():
    quick = "--quick" in sys.argv
    os.makedirs(OUT, exist_ok=True)
    spp = 40 if quick else 200
    expect = 100.6 if quick else 85.5  # course MSE measured for this scene/spp

    print("GPU renderer:", GPU or "NOT FOUND")
    print("CPU renderer:", CPU or "NOT FOUND")
    if not GPU:
        print("Build first (build.bat on Windows, or make / CMake on Linux).")
        return 1

    print("\n[1] GPU info")
    p = subprocess.run([GPU, "--info"], capture_output=True, text=True)
    print("       ", p.stdout.strip())
    info = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {}
    check(info.get("ok") is True, "CUDA device found")
    if not info.get("ok"):
        return 1

    print("\n[2] chunked launches are exact (report kernel, 16 spp)")
    a = os.path.join(OUT, "chunk_small.bmp")
    b = os.path.join(OUT, "chunk_big.bmp")
    ra = render(GPU, 16, a, "--target-ms", "20")
    rb = render(GPU, 16, b, "--target-ms", "5000")
    check(md5(a) == md5(b), "image identical for %d vs %d launches" % (ra["launches"], rb["launches"]))

    print("\n[3] convergence at %d spp (expected course MSE ~%.1f)" % (spp, expect))
    rep = render(GPU, spp, os.path.join(OUT, "report.bmp"), "--kernel", "report")
    fast = render(GPU, spp, os.path.join(OUT, "fast.bmp"), "--kernel", "fast")
    pix = render(GPU, spp, os.path.join(OUT, "report_pixel.bmp"), "--kernel", "report", "--rng", "pixel")
    for name, r in (("report", rep), ("fast", fast), ("report/pixel", pix)):
        check(abs(r["mse_course"] - expect) < 3.0, "%s kernel course MSE %.2f within 3 of %.1f" % (name, r["mse_course"], expect))

    print("\n[4] FP32 vs FP64 agreement")
    rel = abs(fast["mse_true"] - pix["mse_true"]) / pix["mse_true"]
    check(rel < 0.05, "true MSE differs by %.2f%% (same seeding, different precision)" % (rel * 100))
    print("        speed: FP64 %.2f s, FP32 %.2f s  ->  FP32 is %.1fx faster" % (
        rep["kernel_s"], fast["kernel_s"], rep["kernel_s"] / max(fast["kernel_s"], 1e-9)))

    if CPU:
        print("\n[5] CPU baseline (8 spp)")
        c = render(CPU, 8, os.path.join(OUT, "cpu.bmp"))
        check(abs(c["mse_course"] - 102.9) < 1.5, "CPU course MSE %.2f close to 102.9" % c["mse_course"])

    print("\nAll checks passed." if not failures else "\n%d check(s) FAILED." % len(failures))
    print("Images written to", OUT)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
