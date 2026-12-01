# Running the project

Target: Windows 10/11 with an NVIDIA GPU (tested setup: RTX 3050 Ti, 16 GB RAM).

## 1. Requirements

| Tool | Notes |
|---|---|
| NVIDIA driver + **CUDA Toolkit** (11.x or 12.x) | `nvcc --version` should work |
| **Visual Studio 2019/2022** (or Build Tools) | install the "Desktop development with C++" workload |
| **Python 3.8+** | standard library only, no `pip install` needed |

## 2. Get the code

```bat
git clone https://github.com/rajat-gondkar/cude-raytracing.git
cd cude-raytracing
```

## 3. Build

```bat
build.bat
```

This produces:

- `bin\cu_smallpt.exe`, the CUDA path tracer
- `bin\smallpt_cpu.exe`, the CPU (OpenMP) baseline

## 4. Check it works (optional, ~1 min)

```bat
python selftest.py --quick
```

It should end with `All checks passed.`

## 5. Run the demo

```bat
run_demo.bat
```

Open **http://127.0.0.1:8765** in a browser. There are four tabs:

| Tab | What it does |
|---|---|
| Overview | project summary |
| Render studio | render a scene live on the GPU and compare it with the reference |
| Benchmark | GPU FP64 vs GPU FP32 vs CPU timings and error |
| Findings | results and observations |

To stop the server, press `Ctrl+C` in the terminal.

## 6. Command line (without the demo)

```bat
bin\cu_smallpt.exe 1000 smallpt\input.txt -o out.bmp
bin\cu_smallpt.exe 1000 smallpt\input.txt -o out.bmp --kernel fast --ref smallpt\result_25k.ppm
bin\smallpt_cpu.exe 8 smallpt\input.txt -o cpu.bmp
bin\cu_smallpt.exe --info
```

| Option | Meaning |
|---|---|
| first number | samples per pixel (more = cleaner, slower) |
| `--kernel report` | original FP64 kernel |
| `--kernel fast` | FP32 kernel, much faster on GeForce cards |
| `--ref file.ppm` | also print the error (MSE/PSNR) against a reference image |
| `--info` | show the detected GPU |

## Linux / Kaggle

```bash
cd smallpt && make cu_smallpt ARCH=sm_75 && cd ..
./run_demo.sh
```

On Kaggle (T4 GPU), upload and run `kaggle_gpu_check.ipynb`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `nvcc not found` | install the CUDA Toolkit, then reopen the terminal |
| `cl.exe` / Visual Studio not found | install the "Desktop development with C++" workload |
| "unsupported Microsoft Visual Studio version" | `build.bat` retries automatically; if it still fails, use VS 2022 |
| Display flickers or the driver resets during a render | run with a lower launch time: `--target-ms 100` |
| `python` not found | install Python from python.org and tick "Add to PATH" |
| Port 8765 is busy | the server picks the next free port automatically; use the URL it prints |
