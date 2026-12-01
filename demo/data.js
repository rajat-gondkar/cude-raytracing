// Numbers published in the project report (README.md / report.pdf), plus
// measurements taken while porting the code. Used by the Findings page and as
// an overlay on the live benchmark charts.
window.REPORT = {
  spp: [8, 40, 200, 1000, 2000, 5000],
  // Table "Final Performance Results" (seconds)
  cpu: [0.99, 4.24, 20.0, 98.58, 201.15, 510.22],
  gpuBaseline: [0.68, 0.83, 1.3, 3.5, 6.32, 14.63],
  gpuOptimized: [0.57, 0.7, 1.07, 2.95, 5.36, 13.6],
  speedupBaseline: [1.46, 5.11, 15.38, 28.17, 31.83, 34.87],
  speedupOptimized: [1.74, 6.06, 18.69, 33.42, 37.53, 37.52],

  // Nsight Compute, kernel at 1000 spp
  steps: [
    { name: "Baseline", short: "Baseline", time: 3.03, sm: 38.48, mem: 67.18 },
    { name: "1. Iterative radiance (no stack)", short: "+ Iterative", time: 2.74, sm: 69.24, mem: 15.11 },
    { name: "2. Double → float where safe", short: "+ Float", time: 2.58, sm: 65.79, mem: 15.03 },
    { name: "3. Block size 16×16 → 32×16", short: "+ 32×16", time: 2.48, sm: 67.66, mem: 15.57 },
  ],
  nsight: [
    // [group, metric, baseline, optimized, unit, higherIsBetter]
    ["Speed of light", "Kernel time", 3.03, 2.48, "s", false],
    ["Speed of light", "SM throughput (SoL SM)", 38.48, 67.66, "%", true],
    ["Speed of light", "Memory throughput (SoL Mem)", 67.18, 15.57, "%", null],
    ["Memory", "DRAM bandwidth used", 437.63, 0.211, "GB/s", false],
    ["Memory", "L1 hit rate", 64.13, 99.99, "%", true],
    ["Memory", "Local loads (register spills)", 4.89, 0, "G", false],
    ["Memory", "Local stores", 4.09, 0.77, "G", false],
    ["Scheduler", "Eligible warps / scheduler", 0.29, 0.73, "", true],
    ["Scheduler", "Issued warps / scheduler", 0.22, 0.43, "", true],
    ["Warp state", "Cycles per issued instruction", 17.42, 9.03, "", false],
    ["Warp state", "Stall: no instruction", 10.95, 2.19, "cycles", false],
    ["Occupancy", "Achieved occupancy", 24.58, 24.11, "%", true],
    ["Occupancy", "Registers per thread", 110, 112, "", false],
  ],

  // "MSE vs. Execution Time" figure (values read off the report's plot, so
  // approximate) - MSE is the course metric of evaluate.py.
  mseCurve: [
    { spp: 8, t: 0.05, mse: 102.7 },
    { spp: 40, t: 0.15, mse: 100.6 },
    { spp: 200, t: 0.5, mse: 85.5 },
    { spp: 1000, t: 2.3, mse: 53.5 },
    { spp: 2000, t: 4.8, mse: 37.0 },
    { spp: 5000, t: 11.7, mse: 19.7 },
    { spp: 10000, t: 30.0, mse: 12.0 },
    { spp: 20000, t: 46.8, mse: 8.0 },
  ],
  final: { spp: 1100, time: 3.09, mse: 51.28, target: 52 },

  // Measured while porting (CPU-executed, this repository's code).
  portMse: [
    { spp: 8, course: 102.92, trueMse: 9222.4, src: "CPU baseline (smallpt.cpp)" },
    { spp: 40, course: 100.62, trueMse: 2588.6, src: "CPU baseline (smallpt.cpp)" },
    { spp: 200, course: 85.47, trueMse: 585.4, src: "CUDA report kernel, run on CPU" },
  ],
  precision: [
    // max |t_fp32 - t_fp64| over 200k random rays per sphere
    { sphere: "Walls (r = 100000)", naive: 0.944, anchored: 0.0008 },
    { sphere: "Glass / mirror (r = 16.5)", naive: 0.0009, anchored: 0.0014 },
    { sphere: "Ceiling light (r = 600)", naive: 0.0199, anchored: 0.0025 },
  ],
  fp32check: { spp: 200, fp64: { course: 85.47, trueMse: 585.36 }, fp32: { course: 85.46, trueMse: 585.57 } },
};
