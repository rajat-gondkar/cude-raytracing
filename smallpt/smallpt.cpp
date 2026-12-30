// smallpt, a Path Tracer by Kevin Beason, 2008 - CPU / OpenMP baseline.
//
// This is the reference CPU implementation the CUDA version is compared to.
// The rendering algorithm is unchanged from the original; only portability
// and tooling were added:
//   * erand48() is not available on Windows -> pt_erand48(), the same 48-bit
//     linear congruential generator (bit-identical results to glibc/macOS).
//   * the Xi seed initializer no longer narrows int -> unsigned short
//     (a hard error on clang and MSVC).
//   * same command line / output format as cu_smallpt (see --help).
//
// Build:
//   g++ -O3 -fopenmp smallpt.cpp -o smallpt              (Linux / MinGW)
//   cl /O2 /openmp /EHsc smallpt.cpp /Fe:smallpt_cpu.exe  (Windows, MSVC)
//   clang++ -O3 smallpt.cpp -o smallpt                    (macOS, 1 thread)
#include "common/image_io.hpp"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Portable erand48: X(n+1) = (a * X(n) + c) mod 2^48, a = 0x5DEECE66D, c = 0xB
static inline double pt_erand48(unsigned short xsubi[3]) {
  uint64_t x = (uint64_t)xsubi[0] | ((uint64_t)xsubi[1] << 16) |
               ((uint64_t)xsubi[2] << 32);
  x = (x * 0x5DEECE66DULL + 0xBULL) & 0xFFFFFFFFFFFFULL;
  xsubi[0] = (unsigned short)(x & 0xFFFF);
  xsubi[1] = (unsigned short)((x >> 16) & 0xFFFF);
  xsubi[2] = (unsigned short)((x >> 32) & 0xFFFF);
  return ldexp((double)x, -48);
}

struct Vec {       // Usage: time ./smallpt 5000 && xv image.ppm
  double x, y, z;  // position, also color (r,g,b)

  Vec(double x_ = 0, double y_ = 0, double z_ = 0) {
    x = x_;
    y = y_;
    z = z_;
  }

  Vec operator+(const Vec &b) const { return Vec(x + b.x, y + b.y, z + b.z); }

  Vec operator-(const Vec &b) const { return Vec(x - b.x, y - b.y, z - b.z); }

  Vec operator*(double b) const { return Vec(x * b, y * b, z * b); }

  Vec mult(const Vec &b) const { return Vec(x * b.x, y * b.y, z * b.z); }

  Vec &norm() { return *this = *this * (1 / sqrt(x * x + y * y + z * z)); }

  double dot(const Vec &b) const {
    return x * b.x + y * b.y + z * b.z;
  }  // cross:

  Vec operator%(const Vec &b) const {
    return Vec(y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x);
  }
};

struct Ray {
  Vec o, d;

  Ray(Vec o_, Vec d_) : o(o_), d(d_) {}
};

enum Refl_t { DIFF, SPEC, REFR };  // material types, used in radiance()

struct Sphere {
  double rad;   // radius
  Vec p, e, c;  // position, emission, color
  Refl_t refl;  // reflection type (DIFFuse, SPECular, REFRactive)
  Sphere() {}
  Sphere(double rad_, Vec p_, Vec e_, Vec c_, Refl_t refl_)
      : rad(rad_), p(p_), e(e_), c(c_), refl(refl_) {}

  double intersect(const Ray &r) const {  // returns distance, 0 if nohit
    Vec op = p - r.o;  // Solve t^2*d.d + 2*t*(o-p).d + (o-p).(o-p)-R^2 = 0
    double t, eps = 1e-4, b = op.dot(r.d), det = b * b - op.dot(op) + rad * rad;

    if (det < 0)
      return 0;
    else
      det = sqrt(det);

    return (t = b - det) > eps ? t : ((t = b + det) > eps ? t : 0);
  }
};

static std::vector<Sphere> spheres;
static int numOfSpheres = 0;

inline double clamp(double x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

inline int toInt(double x) { return int(pow(clamp(x), 1 / 2.2) * 255 + .5); }

inline bool intersect(const Ray &r, double &t, int &id) {
  double n = numOfSpheres, d, inf = t = 1e20;

  for (int i = int(n); i--;)
    if ((d = spheres[i].intersect(r)) && d < t) {
      t = d;
      id = i;
    }

  return t < inf;
}

Vec radiance(const Ray &r, int depth, unsigned short *Xi) {
  double t;                                // distance to intersection
  int id = 0;                              // id of intersected object
  if (!intersect(r, t, id)) return Vec();  // if miss, return black
  const Sphere &obj = spheres[id];         // the hit object
  Vec x = r.o + r.d * t, n = (x - obj.p).norm(),
      nl = n.dot(r.d) < 0 ? n : n * -1, f = obj.c;
  double p = f.x > f.y && f.x > f.z ? f.x : f.y > f.z ? f.y : f.z;  // max refl

  // Safety cap: Russian roulette alone lets near-mirror paths (p ~ 0.999)
  // recurse thousands of levels deep, which overflows the thread stack
  // (Windows exit code 0xC00000FD) at higher sample counts.
  if (depth >= 64) return obj.e;

  if (++depth > 5) {
    if (pt_erand48(Xi) < p)
      f = f * (1 / p);
    else
      return obj.e;  // R.R.
  }

  if (obj.refl == DIFF) {  // Ideal DIFFUSE reflection
    double r1 = 2 * M_PI * pt_erand48(Xi), r2 = pt_erand48(Xi), r2s = sqrt(r2);
    Vec w = nl, u = ((fabs(w.x) > .1 ? Vec(0, 1) : Vec(1)) % w).norm(),
        v = w % u;
    Vec d = (u * cos(r1) * r2s + v * sin(r1) * r2s + w * sqrt(1 - r2)).norm();
    return obj.e + f.mult(radiance(Ray(x, d), depth, Xi));
  } else if (obj.refl == SPEC)  // Ideal SPECULAR reflection
    return obj.e +
           f.mult(radiance(Ray(x, r.d - n * 2 * n.dot(r.d)), depth, Xi));

  Ray reflRay(x, r.d - n * 2 * n.dot(r.d));  // Ideal dielectric REFRACTION
  bool into = n.dot(nl) > 0;                 // Ray from outside going in?
  double nc = 1, nt = 1.5, nnt = into ? nc / nt : nt / nc, ddn = r.d.dot(nl),
         cos2t;

  if ((cos2t = 1 - nnt * nnt * (1 - ddn * ddn)) <
      0)  // Total internal reflection
    return obj.e + f.mult(radiance(reflRay, depth, Xi));

  Vec tdir =
      (r.d * nnt - n * ((into ? 1 : -1) * (ddn * nnt + sqrt(cos2t)))).norm();
  double a = nt - nc, b = nt + nc, R0 = a * a / (b * b),
         c = 1 - (into ? -ddn : tdir.dot(n));
  double Re = R0 + (1 - R0) * c * c * c * c * c, Tr = 1 - Re, P = .25 + .5 * Re,
         RP = Re / P, TP = Tr / (1 - P);

  return obj.e +
         f.mult(depth > 2
                    ? (pt_erand48(Xi) < P ?  // Russian roulette
                           radiance(reflRay, depth, Xi) * RP
                                       : radiance(Ray(x, tdir), depth, Xi) * TP)
                    : radiance(reflRay, depth, Xi) * Re +
                          radiance(Ray(x, tdir), depth, Xi) * Tr);
}

static void usage() {
  printf(
      "usage: smallpt <spp> [scene.txt] [-o out.ppm|out.bmp] [--ref ref.ppm]\n"
      "               [--threads N] [--json] [--progress]\n");
}

int main(int argc, char *argv[]) {
  int spp = 4, threads = 0, positional = 0;
  bool json = false, progress = false;
  std::string scene = "input.txt", output = "image.ppm", refPath;
  for (int a = 1; a < argc; a++) {
    std::string s = argv[a];
    bool hasNext = a + 1 < argc;
    if (s == "-h" || s == "--help") { usage(); return 0; }
    else if ((s == "-o" || s == "--output") && hasNext) output = argv[++a];
    else if (s == "--ref" && hasNext) refPath = argv[++a];
    else if (s == "--threads" && hasNext) threads = atoi(argv[++a]);
    else if (s == "--json") json = true;
    else if (s == "--progress") progress = true;
    else if (!s.empty() && s[0] == '-') { fprintf(stderr, "unknown option %s\n", s.c_str()); usage(); return 1; }
    else if (positional == 0) { spp = atoi(s.c_str()); positional++; }
    else if (positional == 1) { scene = s; positional++; }
    else { fprintf(stderr, "unexpected argument %s\n", s.c_str()); return 1; }
  }

  std::vector<io::SphereDesc> desc;
  std::string err;
  if (!io::read_scene(scene.c_str(), desc, err)) {
    fprintf(stderr, "Fail to read from %s: %s\n", scene.c_str(), err.c_str());
    printf("RESULT_JSON {\"ok\":false,\"error\":\"scene: %s\"}\n", io::json_escape(err).c_str());
    return 1;
  }
  for (const auto &d : desc)
    spheres.push_back(Sphere(d.rad, Vec(d.p[0], d.p[1], d.p[2]), Vec(d.e[0], d.e[1], d.e[2]),
                             Vec(d.c[0], d.c[1], d.c[2]), (Refl_t)d.refl));
  numOfSpheres = (int)spheres.size();

#ifdef _OPENMP
  if (threads > 0) omp_set_num_threads(threads);
  int nthreads = omp_get_max_threads();
#else
  int nthreads = 1;
  (void)threads;  // OpenMP disabled: always single-threaded
#endif

  int w = 1024, h = 768, samps = spp / 4 > 0 ? spp / 4 : 1;  // # samples
  Ray cam(Vec(50, 52, 295.6), Vec(0, -0.042612, -1).norm());  // cam pos, dir
  Vec cx = Vec(w * .5135 / h), cy = (cx % cam.d).norm() * .5135, r;
  std::vector<Vec> c((size_t)w * h);
  int rowsDone = 0, lastPct = -1;

  io::Timer timer;
#pragma omp parallel for schedule(dynamic, 1) private(r)  // OpenMP
  for (int y = 0; y < h; y++) {  // Loop over image rows
    unsigned short Xi[3] = {0, 0, (unsigned short)(y * y * y)};
    for (int x = 0; x < w; x++)  // Loop cols
      for (int sy = 0, i = (h - y - 1) * w + x; sy < 2;
           sy++)                                     // 2x2 subpixel rows
        for (int sx = 0; sx < 2; sx++, r = Vec()) {  // 2x2 subpixel cols
          for (int s = 0; s < samps; s++) {
            double r1 = 2 * pt_erand48(Xi),
                   dx = r1 < 1 ? sqrt(r1) - 1 : 1 - sqrt(2 - r1);
            double r2 = 2 * pt_erand48(Xi),
                   dy = r2 < 1 ? sqrt(r2) - 1 : 1 - sqrt(2 - r2);
            Vec d = cx * (((sx + .5 + dx) / 2 + x) / w - .5) +
                    cy * (((sy + .5 + dy) / 2 + y) / h - .5) + cam.d;
            r = r +
                radiance(Ray(cam.o + d * 140, d.norm()), 0, Xi) * (1. / samps);
          }  // Camera rays are pushed ^^^^^ forward to start in interior
          c[i] = c[i] + Vec(clamp(r.x), clamp(r.y), clamp(r.z)) * .25;
        }
#pragma omp critical
    {
      rowsDone++;
      int pct = (int)(100.0 * rowsDone / h);
      if (pct != lastPct) {
        lastPct = pct;
        if (progress) {
          printf("PROGRESS %d\n", pct);
          fflush(stdout);
        } else if (!json) {
          fprintf(stderr, "\rRendering (%d spp, %d threads) %3d%%", samps * 4, nthreads, pct);
        }
      }
    }
  }
  const double renderMs = timer.ms();
  if (!json && !progress) fprintf(stderr, "\n");

  io::Image img;
  img.w = w;
  img.h = h;
  img.rgb.resize((size_t)w * h * 3);
  for (int i = 0; i < w * h; i++) {
    img.rgb[i * 3 + 0] = (unsigned char)toInt(c[i].x);
    img.rgb[i * 3 + 1] = (unsigned char)toInt(c[i].y);
    img.rgb[i * 3 + 2] = (unsigned char)toInt(c[i].z);
  }
  if (!io::write_image(output, img)) {
    fprintf(stderr, "cannot write %s\n", output.c_str());
    printf("RESULT_JSON {\"ok\":false,\"error\":\"cannot write output image\"}\n");
    return 1;
  }

  io::Mse mse;
  bool haveMse = false;
  if (!refPath.empty()) {
    io::Image ref;
    haveMse = io::read_ppm(refPath.c_str(), ref, err) && io::compute_mse(img, ref, mse, err);
    if (!haveMse) fprintf(stderr, "MSE skipped: %s\n", err.c_str());
  }
  const double msps = (double)w * h * samps * 4 / (renderMs * 1e3);
  if (!json) {
    printf("CPU threads    : %d\n", nthreads);
    printf("samples/pixel  : %d\n", samps * 4);
    printf("render time    : %.3f s\n", renderMs / 1000);
    printf("throughput     : %.2f Msamples/s\n", msps);
    if (haveMse)
      printf("MSE (course)   : %.2f   true MSE: %.2f   PSNR: %.2f dB\n", mse.course_mse,
             mse.true_mse, mse.psnr_db);
    printf("output         : %s\n", output.c_str());
  }
  printf(
      "RESULT_JSON {\"ok\":true,\"engine\":\"cpu\",\"device\":\"CPU (%d threads)\","
      "\"kernel\":\"openmp\",\"rng\":\"row\",\"spp\":%d,\"width\":%d,\"height\":%d,"
      "\"kernel_s\":%.4f,\"total_s\":%.4f,\"launches\":0,\"msamples_per_s\":%.3f,"
      "\"mse_course\":%.4f,\"mse_true\":%.4f,\"psnr_db\":%.3f,\"output\":\"%s\"}\n",
      nthreads, samps * 4, w, h, renderMs / 1000, renderMs / 1000, msps,
      haveMse ? mse.course_mse : -1.0, haveMse ? mse.true_mse : -1.0,
      haveMse ? mse.psnr_db : -1.0, io::json_escape(output).c_str());
  fflush(stdout);
  return 0;
}
