// Path-tracing math shared by the CUDA kernels in main.cu.
//
// Everything here is written so it also compiles as plain C++ on the host
// (PT_HD expands to nothing when not compiled by nvcc). That lets the exact
// same radiance/camera code be unit-tested on a machine without a GPU.
//
// Two variants live here:
//
//   namespace report  - the project's optimized kernel exactly as described in
//                       the report (iterative radiance, mixed double/float,
//                       Vec of doubles). Reproduces the published numbers.
//
//   namespace fast    - an all-float (FP32) variant. Consumer GPUs such as the
//                       RTX 30-series execute FP64 at 1/64 of the FP32 rate,
//                       so the double-heavy report kernel is very slow on a
//                       laptop RTX 3050 Ti. The float variant uses a
//                       cancellation-free ray/sphere test plus a slightly
//                       larger self-intersection epsilon, which keeps the huge
//                       radius-1e5 "wall" spheres artifact free in FP32.
#pragma once

#include <math.h>

#if defined(__CUDACC__)
#define PT_HD __host__ __device__
#else
#define PT_HD
#endif

#define PT_PI 3.14159265358979323846

namespace pt {

enum Refl_t { DIFF = 0, SPEC = 1, REFR = 2 };

// 64-bit mix (splitmix64 finalizer). Used to derive independent per-pixel RNG
// seeds; feeding neighbouring integers straight into curand_init gives
// correlated first outputs.
PT_HD inline unsigned long long mix64(unsigned long long z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// RNG seed for pixel (x, y).
//  rowSeed == true : the original project's choice, curand_init(y*y*y, 0, 0).
//                    Every pixel in a row gets the SAME random sequence, which
//                    produces the horizontal streaks visible in the report's
//                    images. Kept for reproducibility of the report.
//  rowSeed == false: an independent seed per pixel (no streaks).
PT_HD inline unsigned long long pixel_seed(int x, int y, int w, bool rowSeed) {
  if (rowSeed) return (unsigned long long)(unsigned int)(y * y * y);
  return mix64((unsigned long long)y * (unsigned long long)w + (unsigned long long)x);
}

// ===========================================================================
// Report kernel (faithful to the project's optimized CUDA code)
// ===========================================================================
namespace report {

struct Vec {
  double x, y, z;
  PT_HD Vec(double x_ = 0, double y_ = 0, double z_ = 0) { x = x_; y = y_; z = z_; }
  PT_HD Vec operator+(const Vec &b) const { return Vec(x + b.x, y + b.y, z + b.z); }
  PT_HD Vec operator-(const Vec &b) const { return Vec(x - b.x, y - b.y, z - b.z); }
  PT_HD Vec operator*(double b) const { return Vec(x * b, y * b, z * b); }
  PT_HD Vec mult(const Vec &b) const { return Vec(x * b.x, y * b.y, z * b.z); }
  PT_HD Vec &norm() { return *this = *this * (1 / sqrt(x * x + y * y + z * z)); }
  PT_HD double dot(const Vec &b) const { return x * b.x + y * b.y + z * b.z; }
  PT_HD Vec operator%(const Vec &b) const {
    return Vec(y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x);
  }
};

struct Ray {
  Vec o, d;
  PT_HD Ray(Vec o_, Vec d_) : o(o_), d(d_) {}
};

struct Sphere {
  float rad;     // radius
  Vec p, e, c;   // position, emission, color
  int refl;      // reflection type (DIFFuse, SPECular, REFRactive)
  PT_HD double intersect(const Ray &r) const {  // returns distance, 0 if nohit
    Vec op = p - r.o;  // Solve t^2*d.d + 2*t*(o-p).d + (o-p).(o-p)-R^2 = 0
    float eps = 1e-4f;
    double t, b = op.dot(r.d), det = b * b - op.dot(op) + rad * rad;
    if (det < 0) return 0;
    det = sqrt(det);
    return (t = b - det) > eps ? t : ((t = b + det) > eps ? t : 0);
  }
};

PT_HD inline float clampf(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

PT_HD inline bool intersect(int num_spheres, const Sphere *spheres,
                            const Ray &r, float &t, int &id) {
  float d, inf = t = 1e20f;
  for (int i = num_spheres; i--;)
    if ((d = (float)spheres[i].intersect(r)) && d < t) {
      t = d;
      id = i;
    }
  return t < inf;
}

// Iterative radiance (Optimization 1 in the report): instead of recursion /
// an explicit stack, carry accumulated colour (cl) and throughput (cf).
template <class Rng>
PT_HD Vec radiance(int num_spheres, const Sphere *spheres, Ray r, Rng &rng) {
  float t;     // distance to intersection
  int id = 0;  // id of intersected object
  int depth = 0;
  Vec cl(0, 0, 0);  // accumulated color
  Vec cf(1, 1, 1);  // accumulated reflectance
  while (1) {
    if (!intersect(num_spheres, spheres, r, t, id)) return cl;  // miss: black
    const Sphere &obj = spheres[id];
    Vec x = r.o + r.d * t, n = (x - obj.p).norm(),
        nl = n.dot(r.d) < 0 ? n : n * -1, f = obj.c;
    float p = f.x > f.y && f.x > f.z ? f.x : f.y > f.z ? f.y : f.z;  // max refl
    cl = cl + cf.mult(obj.e);
    if (++depth > 5) {
      if (rng.uniform() < p) f = f * (1 / p);
      else return cl;  // Russian roulette
    }
    cf = cf.mult(f);
    if (obj.refl == DIFF) {  // Ideal DIFFUSE reflection
      double r1 = 2 * PT_PI * rng.uniform(), r2 = rng.uniform(), r2s = sqrt(r2);
      Vec w = nl, u = ((fabs(w.x) > .1 ? Vec(0, 1) : Vec(1)) % w).norm(), v = w % u;
      Vec d = (u * cos(r1) * r2s + v * sin(r1) * r2s + w * sqrt(1 - r2)).norm();
      r = Ray(x, d);
      continue;
    } else if (obj.refl == SPEC) {  // Ideal SPECULAR reflection
      r = Ray(x, r.d - n * 2 * n.dot(r.d));
      continue;
    }
    Ray reflRay(x, r.d - n * 2 * n.dot(r.d));  // Ideal dielectric REFRACTION
    bool into = n.dot(nl) > 0;                 // Ray from outside going in?
    int nc = 1;
    float nt = 1.5f, nnt = into ? nc / nt : nt / nc, ddn = (float)r.d.dot(nl), cos2t;
    if ((cos2t = 1 - nnt * nnt * (1 - ddn * ddn)) < 0) {  // Total internal reflection
      r = reflRay;
      continue;
    }
    Vec tdir = (r.d * nnt - n * ((into ? 1 : -1) * (ddn * nnt + sqrt(cos2t)))).norm();
    float a = nt - nc, b = nt + nc, R0 = a * a / (b * b),
          c = 1 - (float)(into ? -ddn : tdir.dot(n));
    float Re = R0 + (1 - R0) * c * c * c * c * c, Tr = 1 - Re, P = .25f + .5f * Re,
          RP = Re / P, TP = Tr / (1 - P);
    if (rng.uniform() < P) {
      cf = cf * RP;
      r = reflRay;
    } else {
      cf = cf * TP;
      r = Ray(x, tdir);
    }
  }
}

// One camera sample for sub-pixel (sx, sy) of pixel (x, y); camera is the
// classic smallpt camera at (50, 52, 295.6).
template <class Rng>
PT_HD Vec camera_sample(int num_spheres, const Sphere *spheres, int x, int y,
                        int sx, int sy, int w, int h, Rng &rng) {
  Ray cam(Vec(50, 52, 295.6), Vec(0, -0.042612, -1).norm());
  Vec cx = Vec(w * .5135f / h), cy = (cx % cam.d).norm() * .5135f;
  float r1 = 2 * rng.uniform(), dx = r1 < 1 ? sqrtf(r1) - 1 : 1 - sqrtf(2 - r1);
  float r2 = 2 * rng.uniform(), dy = r2 < 1 ? sqrtf(r2) - 1 : 1 - sqrtf(2 - r2);
  Vec d = cx * (((sx + .5f + dx) / 2 + x) / w - .5f) +
          cy * (((sy + .5f + dy) / 2 + y) / h - .5f) + cam.d;
  return radiance(num_spheres, spheres, Ray(cam.o + d * 140, d.norm()), rng);
}

}  // namespace report

// ===========================================================================
// Fast kernel (all FP32)
// ===========================================================================
namespace fast {

struct Vec {
  float x, y, z;
  PT_HD Vec(float x_ = 0, float y_ = 0, float z_ = 0) : x(x_), y(y_), z(z_) {}
  PT_HD Vec operator+(const Vec &b) const { return Vec(x + b.x, y + b.y, z + b.z); }
  PT_HD Vec operator-(const Vec &b) const { return Vec(x - b.x, y - b.y, z - b.z); }
  PT_HD Vec operator*(float b) const { return Vec(x * b, y * b, z * b); }
  PT_HD Vec mult(const Vec &b) const { return Vec(x * b.x, y * b.y, z * b.z); }
  PT_HD Vec &norm() {
    float inv = 1.0f / sqrtf(x * x + y * y + z * z);
    x *= inv; y *= inv; z *= inv;
    return *this;
  }
  PT_HD float dot(const Vec &b) const { return x * b.x + y * b.y + z * b.z; }
  PT_HD Vec operator%(const Vec &b) const {
    return Vec(y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x);
  }
};

struct Ray {
  Vec o, d;
  PT_HD Ray(Vec o_, Vec d_) : o(o_), d(d_) {}
};

// Self-intersection epsilon (scene units; the room is ~100 units wide).
#define PT_FAST_EPS 2e-3f

// FP32 sphere. The walls of the smallpt scene are spheres of radius 1e5 whose
// centres are ~1e5 away, so the textbook test
//     det = b*b - |p-o|^2 + R^2
// subtracts numbers of size 1e10 and in FP32 loses the hit distance almost
// completely (errors of ~1 unit, visible as blocky artifacts).
//
// Instead each sphere is stored relative to an "anchor" point T on its
// surface (chosen on the host, in double precision, as the surface point
// closest to the camera) and the unit vector n from T to the centre:
//     p = T + R n
//     |p-o|^2 - R^2 = |T-o|^2 + 2R (T-o).n      (exact identity, no R^2 terms)
//     (p-o).d       = (T-o).d + R (n.d)
// T-o is small for any point in the scene, so nothing cancels. The near root
// is taken with Vieta's formula c / (b + sign(b) sqrt(det)).
struct Sphere {
  float rad;
  Vec anchor, n;  // surface point near the camera, unit vector anchor->centre
  Vec p, e, c;    // centre, emission, colour
  int refl;
  PT_HD float intersect(const Ray &r) const {
    Vec to = anchor - r.o;
    float b = to.dot(r.d) + rad * n.dot(r.d);  // (p - o).d
    float c = to.dot(to) + 2 * rad * to.dot(n);  // |p - o|^2 - R^2
    float det = b * b - c;
    if (det < 0) return 0;
    det = sqrtf(det);
    float q = b + (b >= 0 ? det : -det);  // same sign as b: no cancellation
    if (q == 0) return 0;
    float t0 = c / q, t1 = q;
    if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
    return t0 > PT_FAST_EPS ? t0 : (t1 > PT_FAST_EPS ? t1 : 0);
  }
};

// Builds an FP32 sphere from double-precision scene data.
inline Sphere make_sphere(double rad, const double p[3], const double e[3],
                          const double c[3], int refl) {
  const double cam[3] = {50, 52, 295.6};
  double v[3] = {cam[0] - p[0], cam[1] - p[1], cam[2] - p[2]};
  double l = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (l < 1e-12) { v[0] = 0; v[1] = 1; v[2] = 0; l = 1; }
  for (int k = 0; k < 3; k++) v[k] /= l;  // unit vector centre -> camera
  Sphere s;
  s.rad = (float)rad;
  s.anchor = Vec((float)(p[0] + rad * v[0]), (float)(p[1] + rad * v[1]),
                 (float)(p[2] + rad * v[2]));
  s.n = Vec((float)-v[0], (float)-v[1], (float)-v[2]);
  s.p = Vec((float)p[0], (float)p[1], (float)p[2]);
  s.e = Vec((float)e[0], (float)e[1], (float)e[2]);
  s.c = Vec((float)c[0], (float)c[1], (float)c[2]);
  s.refl = refl;
  return s;
}

PT_HD inline bool intersect(int num_spheres, const Sphere *spheres,
                            const Ray &r, float &t, int &id) {
  float d, inf = t = 1e20f;
  for (int i = num_spheres; i--;)
    if ((d = spheres[i].intersect(r)) != 0 && d < t) {
      t = d;
      id = i;
    }
  return t < inf;
}

template <class Rng>
PT_HD Vec radiance(int num_spheres, const Sphere *spheres, Ray r, Rng &rng) {
  float t;
  int id = 0, depth = 0;
  Vec cl(0, 0, 0), cf(1, 1, 1);
  while (1) {
    if (!intersect(num_spheres, spheres, r, t, id)) return cl;
    const Sphere &obj = spheres[id];
    Vec x = r.o + r.d * t, n = (x - obj.p).norm(),
        nl = n.dot(r.d) < 0 ? n : n * -1, f = obj.c;
    float p = f.x > f.y && f.x > f.z ? f.x : f.y > f.z ? f.y : f.z;
    cl = cl + cf.mult(obj.e);
    if (++depth > 5) {
      if (rng.uniform() < p) f = f * (1 / p);
      else return cl;
    }
    cf = cf.mult(f);
    if (obj.refl == DIFF) {
      float r1 = 2 * (float)PT_PI * rng.uniform(), r2 = rng.uniform(), r2s = sqrtf(r2);
      Vec w = nl, u = ((fabsf(w.x) > .1f ? Vec(0, 1) : Vec(1)) % w).norm(), v = w % u;
      float s1, c1;
#if defined(__CUDA_ARCH__)
      __sincosf(r1, &s1, &c1);
#else
      s1 = sinf(r1); c1 = cosf(r1);
#endif
      Vec d = (u * (c1 * r2s) + v * (s1 * r2s) + w * sqrtf(1 - r2)).norm();
      r = Ray(x, d);
      continue;
    } else if (obj.refl == SPEC) {
      r = Ray(x, r.d - n * (2 * n.dot(r.d)));
      continue;
    }
    Ray reflRay(x, r.d - n * (2 * n.dot(r.d)));
    bool into = n.dot(nl) > 0;
    const float nc = 1, nt = 1.5f;
    float nnt = into ? nc / nt : nt / nc, ddn = r.d.dot(nl), cos2t;
    if ((cos2t = 1 - nnt * nnt * (1 - ddn * ddn)) < 0) {
      r = reflRay;
      continue;
    }
    Vec tdir = (r.d * nnt - n * ((into ? 1 : -1) * (ddn * nnt + sqrtf(cos2t)))).norm();
    float a = nt - nc, b = nt + nc, R0 = a * a / (b * b),
          c = 1 - (into ? -ddn : tdir.dot(n));
    float Re = R0 + (1 - R0) * c * c * c * c * c, Tr = 1 - Re, P = .25f + .5f * Re,
          RP = Re / P, TP = Tr / (1 - P);
    if (rng.uniform() < P) {
      cf = cf * RP;
      r = reflRay;
    } else {
      cf = cf * TP;
      r = Ray(x, tdir);
    }
  }
}

template <class Rng>
PT_HD Vec camera_sample(int num_spheres, const Sphere *spheres, int x, int y,
                        int sx, int sy, int w, int h, Rng &rng) {
  const Vec camO(50, 52, 295.6f);
  Vec camD = Vec(0, -0.042612f, -1).norm();
  Vec cx = Vec(w * .5135f / h), cy = (cx % camD).norm() * .5135f;
  float r1 = 2 * rng.uniform(), dx = r1 < 1 ? sqrtf(r1) - 1 : 1 - sqrtf(2 - r1);
  float r2 = 2 * rng.uniform(), dy = r2 < 1 ? sqrtf(r2) - 1 : 1 - sqrtf(2 - r2);
  Vec d = cx * (((sx + .5f + dx) / 2 + x) / w - .5f) +
          cy * (((sy + .5f + dy) / 2 + y) / h - .5f) + camD;
  return radiance(num_spheres, spheres, Ray(camO + d * 140, d.norm()), rng);
}

}  // namespace fast
}  // namespace pt
