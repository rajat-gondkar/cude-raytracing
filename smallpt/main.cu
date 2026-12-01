// cu_smallpt - CUDA port of Kevin Beason's smallpt path tracer.
//
// Usage (backwards compatible with the original project):
//   cu_smallpt <spp> [scene.txt] [options]
//
// Options:
//   -o, --output FILE    output image (.ppm = ASCII PPM like the original,
//                        .bmp = 24-bit bitmap). Default: image-cuda.ppm
//   --ref FILE           reference PPM (e.g. result_25k.ppm) -> prints MSE
//   --kernel report|fast report = the project's optimized FP64 kernel
//                        (default); fast = all-FP32 kernel (much faster on
//                        GeForce/RTX laptop GPUs whose FP64 rate is 1/64)
//   --rng row|pixel      row   = original per-row seeding (report default)
//                        pixel = independent seed per pixel (fast default)
//   --target-ms N        max duration of one kernel launch (default 200).
//                        Keeps every launch well below the Windows display
//                        driver watchdog (TDR, ~2 s).
//   --device N           CUDA device index (default 0)
//   --json               print a machine readable RESULT_JSON line
//   --progress           print PROGRESS <percent> lines (for the demo UI)
//   --info               print GPU information as JSON and exit
//   -h, --help
//
// The 2x2 sub-pixel / samples loop of the original single kernel launch is
// split into several short launches. Each thread keeps its curand state in
// global memory between launches, so the result is identical to rendering
// everything in one launch - but no single launch can trip the watchdog.

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include "common/image_io.hpp"
#include "pt_core.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// --------------------------------------------------------------- utilities
static void fail(const char *what, cudaError_t e) {
  std::fprintf(stderr, "CUDA error during %s: %s (%s)\n", what,
               cudaGetErrorName(e), cudaGetErrorString(e));
  if (e == cudaErrorLaunchTimeout)
    std::fprintf(stderr,
                 "The kernel ran longer than the display-driver watchdog "
                 "allows (Windows TDR).\nTry a smaller --target-ms value, e.g. "
                 "--target-ms 80.\n");
  if (e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver)
    std::fprintf(stderr,
                 "No usable NVIDIA GPU / driver found. Update the NVIDIA "
                 "driver and make sure the GPU is enabled.\n");
  std::printf("RESULT_JSON {\"ok\":false,\"error\":\"%s: %s\"}\n", what,
              io::json_escape(cudaGetErrorString(e)).c_str());
  std::fflush(stdout);
  std::exit(2);
}
#define CK(call)                       \
  do {                                 \
    cudaError_t e_ = (call);           \
    if (e_ != cudaSuccess) fail(#call, e_); \
  } while (0)

// curand wrapper with a host fallback so the shared PT_HD code compiles for
// both sides (the host branch is never executed).
struct CurandRng {
  curandState s;
  PT_HD float uniform() {
#if defined(__CUDA_ARCH__)
    return curand_uniform(&s);
#else
    return 0.5f;
#endif
  }
};

// Kernel "policies": which math / precision to use.
struct ReportKernel {
  typedef pt::report::Sphere Sphere;
  typedef pt::report::Vec Vec;
  static const char *name() { return "report"; }
  static __device__ Vec sample(int ns, const Sphere *s, int x, int y, int sx,
                               int sy, int w, int h, CurandRng &rng) {
    return pt::report::camera_sample(ns, s, x, y, sx, sy, w, h, rng);
  }
  static Sphere make(const io::SphereDesc &d) {
    Sphere s;
    s.rad = (float)d.rad;
    s.p = Vec(d.p[0], d.p[1], d.p[2]);
    s.e = Vec(d.e[0], d.e[1], d.e[2]);
    s.c = Vec(d.c[0], d.c[1], d.c[2]);
    s.refl = d.refl;
    return s;
  }
};

struct FastKernel {
  typedef pt::fast::Sphere Sphere;
  typedef pt::fast::Vec Vec;
  static const char *name() { return "fast"; }
  static __device__ Vec sample(int ns, const Sphere *s, int x, int y, int sx,
                               int sy, int w, int h, CurandRng &rng) {
    return pt::fast::camera_sample(ns, s, x, y, sx, sy, w, h, rng);
  }
  static Sphere make(const io::SphereDesc &d) {
    return pt::fast::make_sphere(d.rad, d.p, d.e, d.c, d.refl);
  }
};

// ----------------------------------------------------------------- kernels
// Pixel (x, y) uses y = 0 for the bottom row like the original code; the
// buffers are stored top row first: i = (h - y - 1) * w + x.
__global__ void init_rng(curandState *states, int w, int h, int rowSeed) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  int i = (h - y - 1) * w + x;
  curand_init(pt::pixel_seed(x, y, w, rowSeed != 0), 0, 0, &states[i]);
}

// Renders "steps" [k0, k1) of every pixel. Step k is sample (k % samps) of
// sub-pixel (k / samps); sub-pixels are visited in the original order
// (sy outer, sx inner). acc holds the running per-sub-pixel radiance.
template <class K>
__global__ void render_chunk(int ns, const typename K::Sphere *spheres,
                             curandState *states, typename K::Vec *acc, int w,
                             int h, int samps, int k0, int k1) {
  typedef typename K::Vec Vec;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const int npix = w * h;
  const int i = (h - y - 1) * w + x;
  CurandRng rng;
  rng.s = states[i];
  int sub = k0 / samps;
  Vec r = acc[sub * npix + i];
  for (int k = k0; k < k1; k++) {
    int ks = k / samps;
    if (ks != sub) {
      acc[sub * npix + i] = r;
      sub = ks;
      r = acc[sub * npix + i];
    }
    Vec s = K::sample(ns, spheres, x, y, sub & 1, sub >> 1, w, h, rng);
    r = r + s * (1. / samps);
  }
  acc[sub * npix + i] = r;
  states[i] = rng.s;
}

// c[i] = sum over the 4 sub-pixels of clamp(radiance) * 0.25 (as original).
template <class K>
__global__ void finalize(const typename K::Vec *acc, typename K::Vec *c, int w,
                         int h) {
  typedef typename K::Vec Vec;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const int npix = w * h;
  const int i = (h - y - 1) * w + x;
  Vec out(0, 0, 0);
  for (int sub = 0; sub < 4; sub++) {
    Vec r = acc[sub * npix + i];
    out = out + Vec(pt::report::clampf((float)r.x), pt::report::clampf((float)r.y),
                    pt::report::clampf((float)r.z)) * .25f;
  }
  c[i] = out;
}

// ------------------------------------------------------------------- host
static inline int toInt(float x) {
  return int(pow(pt::report::clampf(x), 1 / 2.2) * 255 + .5);
}

struct Options {
  int spp = 4;
  std::string scene = "input.txt";
  std::string output = "image-cuda.ppm";
  std::string ref;
  std::string kernel = "report";
  std::string rng;  // empty => default for kernel
  double targetMs = 200;
  int device = 0;
  bool json = false, progress = false, info = false;
};

static void usage() {
  std::printf(
      "usage: cu_smallpt <spp> [scene.txt] [-o out.ppm|out.bmp] [--ref ref.ppm]\n"
      "                  [--kernel report|fast] [--rng row|pixel]\n"
      "                  [--target-ms N] [--device N] [--json] [--progress]\n"
      "       cu_smallpt --info\n");
}

static bool parse(int argc, char **argv, Options &o) {
  int positional = 0;
  for (int a = 1; a < argc; a++) {
    std::string s = argv[a];
    auto need = [&](const char *flag) -> const char * {
      if (a + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", flag);
        std::exit(1);
      }
      return argv[++a];
    };
    if (s == "-h" || s == "--help") { usage(); std::exit(0); }
    else if (s == "-o" || s == "--output") o.output = need("-o");
    else if (s == "--ref") o.ref = need("--ref");
    else if (s == "--kernel") o.kernel = need("--kernel");
    else if (s == "--rng") o.rng = need("--rng");
    else if (s == "--target-ms") o.targetMs = std::atof(need("--target-ms"));
    else if (s == "--device") o.device = std::atoi(need("--device"));
    else if (s == "--json") o.json = true;
    else if (s == "--progress") o.progress = true;
    else if (s == "--info") o.info = true;
    else if (!s.empty() && s[0] == '-' && s.size() > 1 && !(s[1] >= '0' && s[1] <= '9')) {
      std::fprintf(stderr, "unknown option %s\n", s.c_str());
      usage();
      return false;
    } else if (positional == 0) { o.spp = std::atoi(s.c_str()); positional++; }
    else if (positional == 1) { o.scene = s; positional++; }
    else { std::fprintf(stderr, "unexpected argument %s\n", s.c_str()); return false; }
  }
  if (o.kernel != "report" && o.kernel != "fast") {
    std::fprintf(stderr, "--kernel must be report or fast\n");
    return false;
  }
  if (o.rng.empty()) o.rng = o.kernel == "report" ? "row" : "pixel";
  if (o.rng != "row" && o.rng != "pixel") {
    std::fprintf(stderr, "--rng must be row or pixel\n");
    return false;
  }
  if (o.targetMs < 5) o.targetMs = 5;
  if (o.spp < 1) o.spp = 1;
  return true;
}

static int print_info(int device) {
  int count = 0;
  cudaError_t e = cudaGetDeviceCount(&count);
  if (e != cudaSuccess || count == 0) {
    std::printf("{\"ok\":false,\"error\":\"%s\"}\n",
                e != cudaSuccess ? io::json_escape(cudaGetErrorString(e)).c_str()
                                 : "no CUDA device found");
    return 2;
  }
  if (device < 0 || device >= count) device = 0;
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, device));
  int sms = 0, timeout = 0, major = 0, minor = 0, drv = 0, rt = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaDeviceGetAttribute(&timeout, cudaDevAttrKernelExecTimeout, device);
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
  cudaDriverGetVersion(&drv);
  cudaRuntimeGetVersion(&rt);
  std::printf(
      "{\"ok\":true,\"name\":\"%s\",\"cc\":\"%d.%d\",\"sms\":%d,"
      "\"memory_mb\":%llu,\"watchdog\":%s,\"driver\":\"%d.%d\","
      "\"runtime\":\"%d.%d\",\"devices\":%d}\n",
      io::json_escape(p.name).c_str(), major, minor, sms,
      (unsigned long long)(p.totalGlobalMem >> 20), timeout ? "true" : "false",
      drv / 1000, (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10, count);
  return 0;
}

template <class K>
static int run(const Options &o, const std::vector<io::SphereDesc> &scene) {
  typedef typename K::Vec Vec;
  typedef typename K::Sphere Sphere;
  const int w = 1024, h = 768, npix = w * h;
  const int samps = o.spp / 4 > 0 ? o.spp / 4 : 1;  // per sub-pixel
  const int totalSteps = 4 * samps;

  std::vector<Sphere> hs;
  for (const auto &d : scene) hs.push_back(K::make(d));
  const int ns = (int)hs.size();

  io::Timer total;  // like the original: includes context init + transfers
  CK(cudaSetDevice(o.device));
  CK(cudaFree(0));  // force context creation
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, o.device));

  Sphere *dSph = nullptr;
  Vec *dAcc = nullptr, *dC = nullptr;
  curandState *dStates = nullptr;
  CK(cudaMalloc((void **)&dSph, ns * sizeof(Sphere)));
  CK(cudaMalloc((void **)&dAcc, (size_t)4 * npix * sizeof(Vec)));
  CK(cudaMalloc((void **)&dC, (size_t)npix * sizeof(Vec)));
  CK(cudaMalloc((void **)&dStates, (size_t)npix * sizeof(curandState)));
  CK(cudaMemcpy(dSph, hs.data(), ns * sizeof(Sphere), cudaMemcpyHostToDevice));
  CK(cudaMemset(dAcc, 0, (size_t)4 * npix * sizeof(Vec)));

  dim3 block(32, 16, 1);  // Optimization 3 in the report
  dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y, 1);
  init_rng<<<grid, block>>>(dStates, w, h, o.rng == "row");
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));

  if (!o.json)
    std::fprintf(stderr, "Rendering %dx%d, %d spp, kernel=%s, rng=%s on %s\n",
                 w, h, totalSteps, K::name(), o.rng.c_str(), prop.name);

  double kernelMs = 0;
  int launches = 0, k0 = 0, chunk = 1;  // first launch: 1 step, then adapt
  int lastPct = -1;
  while (k0 < totalSteps) {
    int k1 = k0 + chunk < totalSteps ? k0 + chunk : totalSteps;
    CK(cudaEventRecord(e0));
    render_chunk<K><<<grid, block>>>(ns, dSph, dStates, dAcc, w, h, samps, k0, k1);
    CK(cudaGetLastError());
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    kernelMs += ms;
    launches++;
    // adapt the chunk size so a launch takes about targetMs
    double perStep = ms / (double)(k1 - k0);
    if (perStep <= 0) perStep = 1e-3;
    double want = o.targetMs / perStep;
    double grow = chunk * 4.0;  // grow gradually
    if (want > grow) want = grow;
    chunk = want < 1 ? 1 : (int)want;
    k0 = k1;
    int pct = (int)(100.0 * k0 / totalSteps);
    if (o.progress && pct != lastPct) {
      std::printf("PROGRESS %d\n", pct);
      std::fflush(stdout);
    } else if (!o.json && pct != lastPct) {
      std::fprintf(stderr, "\r  %3d%%", pct);
    }
    lastPct = pct;
  }
  if (!o.json && !o.progress) std::fprintf(stderr, "\n");

  finalize<K><<<grid, block>>>(dAcc, dC, w, h);
  CK(cudaGetLastError());
  std::vector<Vec> hc(npix);
  CK(cudaMemcpy(hc.data(), dC, (size_t)npix * sizeof(Vec), cudaMemcpyDeviceToHost));
  cudaFree(dSph);
  cudaFree(dAcc);
  cudaFree(dC);
  cudaFree(dStates);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  const double totalMs = total.ms();

  io::Image img;
  img.w = w;
  img.h = h;
  img.rgb.resize((size_t)npix * 3);
  for (int i = 0; i < npix; i++) {
    img.rgb[i * 3 + 0] = (unsigned char)toInt((float)hc[i].x);
    img.rgb[i * 3 + 1] = (unsigned char)toInt((float)hc[i].y);
    img.rgb[i * 3 + 2] = (unsigned char)toInt((float)hc[i].z);
  }
  if (!io::write_image(o.output, img)) {
    std::fprintf(stderr, "cannot write %s\n", o.output.c_str());
    std::printf("RESULT_JSON {\"ok\":false,\"error\":\"cannot write output image\"}\n");
    return 1;
  }

  io::Mse mse;
  std::string mseErr;
  bool haveMse = false;
  if (!o.ref.empty()) {
    io::Image ref;
    haveMse = io::read_ppm(o.ref.c_str(), ref, mseErr) && io::compute_mse(img, ref, mse, mseErr);
    if (!haveMse) std::fprintf(stderr, "MSE skipped: %s\n", mseErr.c_str());
  }

  const double msps = (double)npix * totalSteps / (kernelMs * 1e3);  // Msamples/s
  if (!o.json) {
    std::printf("GPU            : %s\n", prop.name);
    std::printf("kernel / rng   : %s / %s\n", K::name(), o.rng.c_str());
    std::printf("samples/pixel  : %d\n", totalSteps);
    std::printf("kernel time    : %.3f s (%d launches)\n", kernelMs / 1000, launches);
    std::printf("total time     : %.3f s\n", totalMs / 1000);
    std::printf("throughput     : %.1f Msamples/s\n", msps);
    if (haveMse)
      std::printf("MSE (course)   : %.2f   true MSE: %.2f   PSNR: %.2f dB\n",
                  mse.course_mse, mse.true_mse, mse.psnr_db);
    std::printf("output         : %s\n", o.output.c_str());
  }
  std::printf(
      "RESULT_JSON {\"ok\":true,\"engine\":\"gpu\",\"device\":\"%s\","
      "\"kernel\":\"%s\",\"rng\":\"%s\",\"spp\":%d,\"width\":%d,\"height\":%d,"
      "\"kernel_s\":%.4f,\"total_s\":%.4f,\"launches\":%d,\"msamples_per_s\":%.2f,"
      "\"mse_course\":%.4f,\"mse_true\":%.4f,\"psnr_db\":%.3f,\"output\":\"%s\"}\n",
      io::json_escape(prop.name).c_str(), K::name(), o.rng.c_str(), totalSteps, w,
      h, kernelMs / 1000, totalMs / 1000, launches, msps,
      haveMse ? mse.course_mse : -1.0, haveMse ? mse.true_mse : -1.0,
      haveMse ? mse.psnr_db : -1.0, io::json_escape(o.output).c_str());
  std::fflush(stdout);
  return 0;
}

int main(int argc, char *argv[]) {
  Options o;
  if (!parse(argc, argv, o)) return 1;
  if (o.info) return print_info(o.device);

  std::vector<io::SphereDesc> scene;
  std::string err;
  if (!io::read_scene(o.scene.c_str(), scene, err)) {
    std::fprintf(stderr, "Fail to read from %s: %s\n", o.scene.c_str(), err.c_str());
    std::printf("RESULT_JSON {\"ok\":false,\"error\":\"scene: %s\"}\n",
                io::json_escape(err).c_str());
    return 1;
  }
  return o.kernel == "fast" ? run<FastKernel>(o, scene) : run<ReportKernel>(o, scene);
}
