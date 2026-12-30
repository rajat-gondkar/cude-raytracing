# Project explained: GPU Ray Tracing with CUDA

## What is this project?

A **path tracer** draws a realistic image by simulating light: for every pixel it fires random light rays into a 3D scene, bounces them around, and averages the colour it collects. More rays per pixel (**spp**, samples per pixel) means a cleaner image but a longer render.

This is slow on a CPU because there are about 786,000 pixels (1024 x 768), each needing hundreds of rays. The project ports the small C++ path tracer **smallpt** to a **GPU with CUDA**, where thousands of threads each trace one pixel at the same time.

The scene is the classic **Cornell box**: coloured walls, a mirror ball, a glass ball and a ceiling light.

**Headline result:** the GPU renders about **37x faster** than the CPU (at around 1000+ spp) with the same image quality.

## How it works (the short version)

1. **CPU version** (`smallpt_cpu.exe`): loops over pixels using OpenMP threads. This is the baseline.
2. **GPU version** (`cu_smallpt.exe`): one GPU thread per pixel. Two kernels:
   - **FP64 ("report")**: the original, uses `double` precision. Slow on GeForce cards (FP64 runs at 1/64 speed).
   - **FP32 ("fast")**: all single precision. Much faster, and the image matches the FP64 one to within 0.1%.
3. **Quality check**: every render is compared against a 25,000 spp reference image using MSE (mean squared error, lower is better) and PSNR (higher is better).

## Explaining the website

Open http://127.0.0.1:8765. Walk through the four tabs in this order:

### 1. Overview: "what and why"
- Say what a path tracer is and why it suits GPUs: **one thread per pixel**, and the pixels are independent.
- Mention what the original project did (CUDA port plus profiling with Nsight Compute) and what this version adds (Windows support, a live demo).

### 2. Render studio: "see it live"
- Pick a scene, a sample count, and an engine (GPU or CPU), then click render.
- Show the **time**, the **throughput** (million samples per second) and the **error** against the reference.
- Use the **comparison slider** to show your render against the 25k spp reference. Low spp looks noisy, high spp looks clean.
- Try the same render on GPU and CPU to show the speed difference.
- Mention you can edit the scene file and re-render.

### 3. Benchmark: "prove the speedup"
- Choose engines (GPU FP64, GPU FP32, CPU) and sample counts, then click **Run benchmark**.
- The charts show:
  - **Render time vs spp**: lower is better.
  - **GPU speedup over CPU**: how many times faster.
  - **Error vs time**: the noise falls as you spend more time.
- Point out that at very low spp (8) the GPU's fixed start-up cost hides its advantage. From about 1000 spp the speedup settles near 37x.

### 4. Findings: "what we learned"
- **Three profiler-guided optimization steps**, with kernel time after each step and the Nsight Compute before/after.
- **Noise vs time**, with sample renders from the report.
- **New findings from porting to Windows:**
  1. **Per-row random seeding causes horizontal streaks.** Seeding per pixel fixes it.
  2. **The original "MSE" metric wraps around at 256**, so it under-reports error. We print the true MSE and PSNR too.
  3. **Laptop GPUs need the FP32 kernel**, because FP64 is 1/64 speed.
  4. **Windows kills long GPU kernels (about 2 s watchdog).** We split the work into about 200 ms launches, and the image is identical.
  5. **CPU stack overflow (found while testing):** near-mirror light paths could recurse thousands of levels deep and crash the CPU renderer at 40+ spp. We cap the depth at 64.

## Suggested talking order (about 3 minutes)

1. The problem: ray tracing is slow on the CPU.
2. The idea: one GPU thread per pixel.
3. Demo: render the same scene on CPU and GPU and compare the times.
4. Benchmark: the 37x speedup chart.
5. Findings: FP32 vs FP64, the streak fix, the watchdog fix.
6. Conclusion: same quality, far faster, and now it runs on a normal Windows laptop.

## Key numbers to remember

| Item | Value |
|---|---|
| Image size | 1024 x 768 |
| GPU used | RTX 3050 Ti Laptop |
| GPU speedup over CPU | about 37x at 1000+ spp |
| FP32 vs FP64 speed (self-test) | about 12.8x faster |
| FP32 vs FP64 image difference | under 0.1% |

---

## Prompt to run it

Run from the project folder (`cude-raytracing`) in PowerShell.

**One-time setup (only if not already built):**

```powershell
.\build.bat
```

**Every time you want the demo:**

```powershell
.\.venv\Scripts\Activate.ps1
python demo\server.py
```

Then open **http://127.0.0.1:8765** in your browser. Press `Ctrl+C` in the terminal to stop the server.

**Optional checks:**

```powershell
python selftest.py --quick
```

It should end with `All checks passed.`
