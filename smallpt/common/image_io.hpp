// Portable host-side helpers shared by the CUDA renderer (main.cu) and the
// CPU/OpenMP baseline (smallpt.cpp).
//
//  * scene file parsing (input.txt format)
//  * image writing (PPM P3 like the original project, or 24-bit BMP which
//    every browser can display directly)
//  * reference image loading (binary/ASCII PPM) and MSE computation
//  * a tiny wall-clock timer
//
// Only the C/C++ standard library is used so this compiles with MSVC (cl.exe,
// also when driven by nvcc on Windows), g++ and clang++.
#pragma once

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS  // fopen/strtok are fine here (MSVC C4996)
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace io {

// ---------------------------------------------------------------- scene file
// One sphere per line, 11 comma/space separated fields:
//   radius, px, py, pz, ex, ey, ez, cr, cg, cb, DIFF|SPEC|REFR
// Empty lines and lines starting with '#' are ignored.
struct SphereDesc {
  double rad;
  double p[3], e[3], c[3];
  int refl;  // 0 = DIFF, 1 = SPEC, 2 = REFR
};

static const int kMaxSpheres = 16;

// Returns false and fills `err` on failure.
inline bool read_scene(const char *path, std::vector<SphereDesc> &out,
                       std::string &err) {
  out.clear();
  FILE *fp = std::fopen(path, "r");
  if (!fp) {
    err = std::string("cannot open scene file '") + path + "'";
    return false;
  }
  char buf[512];
  int lineNo = 0;
  while (std::fgets(buf, sizeof(buf), fp)) {
    lineNo++;
    // strip comments / trailing whitespace (handles \r\n files too)
    char *hash = std::strchr(buf, '#');
    if (hash) *hash = '\0';
    size_t len = std::strlen(buf);
    while (len && (buf[len - 1] == '\n' || buf[len - 1] == '\r' ||
                   buf[len - 1] == ' ' || buf[len - 1] == '\t'))
      buf[--len] = '\0';
    const char *q = buf;
    while (*q == ' ' || *q == '\t') q++;
    if (*q == '\0') continue;

    double t[10];
    int refl = -1, n = 0;
    for (char *tok = std::strtok(buf, ", \t"); tok;
         tok = std::strtok(nullptr, ", \t")) {
      if (n < 10) {
        char *end = nullptr;
        t[n] = std::strtod(tok, &end);
        if (end == tok || *end != '\0') {
          err = "line " + std::to_string(lineNo) + ": '" + tok +
                "' is not a number";
          std::fclose(fp);
          return false;
        }
      } else if (n == 10) {
        if (!std::strcmp(tok, "DIFF")) refl = 0;
        else if (!std::strcmp(tok, "SPEC")) refl = 1;
        else if (!std::strcmp(tok, "REFR")) refl = 2;
        else {
          err = "line " + std::to_string(lineNo) + ": material '" + tok +
                "' must be DIFF, SPEC or REFR";
          std::fclose(fp);
          return false;
        }
      }
      n++;
    }
    if (n != 11) {
      err = "line " + std::to_string(lineNo) + ": expected 11 fields, got " +
            std::to_string(n);
      std::fclose(fp);
      return false;
    }
    if ((int)out.size() >= kMaxSpheres) {
      err = "too many spheres (max " + std::to_string(kMaxSpheres) + ")";
      std::fclose(fp);
      return false;
    }
    if (!(t[0] > 0)) {
      err = "line " + std::to_string(lineNo) + ": radius must be > 0";
      std::fclose(fp);
      return false;
    }
    SphereDesc s;
    s.rad = t[0];
    for (int k = 0; k < 3; k++) {
      s.p[k] = t[1 + k];
      s.e[k] = t[4 + k];
      s.c[k] = t[7 + k];
    }
    s.refl = refl;
    out.push_back(s);
  }
  std::fclose(fp);
  if (out.empty()) {
    err = "scene file contains no spheres";
    return false;
  }
  return true;
}

// ------------------------------------------------------------------- images
// 8-bit RGB, rows top-to-bottom.
struct Image {
  int w = 0, h = 0;
  std::vector<unsigned char> rgb;
};

inline bool ends_with(const std::string &s, const char *suffix) {
  size_t n = std::strlen(suffix);
  if (s.size() < n) return false;
  for (size_t i = 0; i < n; i++) {
    char a = s[s.size() - n + i], b = suffix[i];
    if (a >= 'A' && a <= 'Z') a = char(a - 'A' + 'a');
    if (a != b) return false;
  }
  return true;
}

inline bool write_ppm_p3(const char *path, const Image &img) {
  FILE *f = std::fopen(path, "w");
  if (!f) return false;
  std::fprintf(f, "P3\n%d %d\n%d\n", img.w, img.h, 255);
  for (size_t i = 0; i < img.rgb.size(); i += 3)
    std::fprintf(f, "%d %d %d ", img.rgb[i], img.rgb[i + 1], img.rgb[i + 2]);
  std::fclose(f);
  return true;
}

inline void put_le32(unsigned char *p, uint32_t v) {
  p[0] = (unsigned char)(v & 0xff);
  p[1] = (unsigned char)((v >> 8) & 0xff);
  p[2] = (unsigned char)((v >> 16) & 0xff);
  p[3] = (unsigned char)((v >> 24) & 0xff);
}

inline bool write_bmp(const char *path, const Image &img) {
  FILE *f = std::fopen(path, "wb");
  if (!f) return false;
  const int rowBytes = (img.w * 3 + 3) & ~3;
  const uint32_t dataSize = (uint32_t)rowBytes * (uint32_t)img.h;
  unsigned char hdr[54] = {0};
  hdr[0] = 'B';
  hdr[1] = 'M';
  put_le32(hdr + 2, 54 + dataSize);
  put_le32(hdr + 10, 54);
  put_le32(hdr + 14, 40);
  put_le32(hdr + 18, (uint32_t)img.w);
  put_le32(hdr + 22, (uint32_t)img.h);  // positive => bottom-up rows
  hdr[26] = 1;                          // planes
  hdr[28] = 24;                         // bpp
  put_le32(hdr + 34, dataSize);
  put_le32(hdr + 38, 2835);  // 72 dpi
  put_le32(hdr + 42, 2835);
  std::fwrite(hdr, 1, 54, f);
  std::vector<unsigned char> row((size_t)rowBytes, 0);
  for (int y = img.h - 1; y >= 0; y--) {
    const unsigned char *src = &img.rgb[(size_t)y * img.w * 3];
    for (int x = 0; x < img.w; x++) {
      row[x * 3 + 0] = src[x * 3 + 2];
      row[x * 3 + 1] = src[x * 3 + 1];
      row[x * 3 + 2] = src[x * 3 + 0];
    }
    std::fwrite(row.data(), 1, row.size(), f);
  }
  std::fclose(f);
  return true;
}

// Writes .bmp when the path ends with .bmp, otherwise ASCII PPM (P3) exactly
// like the original project did.
inline bool write_image(const std::string &path, const Image &img) {
  if (ends_with(path, ".bmp")) return write_bmp(path.c_str(), img);
  return write_ppm_p3(path.c_str(), img);
}

// Reads P3 or P6 PPM (maxval 255).
inline bool read_ppm(const char *path, Image &img, std::string &err) {
  FILE *f = std::fopen(path, "rb");
  if (!f) {
    err = std::string("cannot open '") + path + "'";
    return false;
  }
  auto next_token = [&](char *out, int cap) -> bool {
    int c, n = 0;
    for (;;) {  // skip whitespace and comments
      c = std::fgetc(f);
      if (c == '#') {
        while (c != '\n' && c != EOF) c = std::fgetc(f);
      } else if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
        break;
      }
    }
    while (c != EOF && c != ' ' && c != '\n' && c != '\r' && c != '\t' &&
           n < cap - 1) {
      out[n++] = (char)c;
      c = std::fgetc(f);
    }
    out[n] = '\0';
    return n > 0;
  };
  char tok[64];
  if (!next_token(tok, 64) || (std::strcmp(tok, "P3") && std::strcmp(tok, "P6"))) {
    err = "not a PPM file (P3/P6)";
    std::fclose(f);
    return false;
  }
  bool binary = tok[1] == '6';
  char ws[64], hs[64], ms[64];
  if (!next_token(ws, 64) || !next_token(hs, 64) || !next_token(ms, 64)) {
    err = "truncated PPM header";
    std::fclose(f);
    return false;
  }
  img.w = std::atoi(ws);
  img.h = std::atoi(hs);
  if (img.w <= 0 || img.h <= 0 || std::atoi(ms) != 255) {
    err = "unsupported PPM (need maxval 255)";
    std::fclose(f);
    return false;
  }
  img.rgb.assign((size_t)img.w * img.h * 3, 0);
  if (binary) {
    if (std::fread(img.rgb.data(), 1, img.rgb.size(), f) != img.rgb.size()) {
      err = "truncated PPM data";
      std::fclose(f);
      return false;
    }
  } else {
    for (size_t i = 0; i < img.rgb.size(); i++) {
      if (!next_token(tok, 64)) {
        err = "truncated PPM data";
        std::fclose(f);
        return false;
      }
      img.rgb[i] = (unsigned char)std::atoi(tok);
    }
  }
  std::fclose(f);
  return true;
}

// Two error metrics against the reference image.
//  * course_mse: exactly what the original evaluate.py computed. It subtracts
//    and squares *uint8* numpy arrays, so both operations wrap modulo 256.
//    The project's "MSE < 52" target and the reported 51.28 use this metric.
//  * true_mse: the mathematically correct per-channel mean squared error.
struct Mse {
  double course_mse = -1, true_mse = -1, psnr_db = -1;
};

inline bool compute_mse(const Image &a, const Image &b, Mse &m,
                        std::string &err) {
  if (a.w != b.w || a.h != b.h) {
    err = "image size mismatch with reference";
    return false;
  }
  double sumCourse = 0, sumTrue = 0;
  for (size_t i = 0; i < a.rgb.size(); i++) {
    int d = int(a.rgb[i]) - int(b.rgb[i]);
    unsigned char dw = (unsigned char)(d & 0xff);        // uint8 wrap
    unsigned char sq = (unsigned char)((dw * dw) & 0xff);  // uint8 wrap
    sumCourse += sq;
    sumTrue += double(d) * d;
  }
  double n = (double)a.rgb.size();
  m.course_mse = sumCourse / n;
  m.true_mse = sumTrue / n;
  m.psnr_db = m.true_mse > 0 ? 10.0 * std::log10(255.0 * 255.0 / m.true_mse)
                             : 99.0;
  return true;
}

// -------------------------------------------------------------------- misc
struct Timer {
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  double ms() const {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  }
};

// Escapes a string for inclusion in a JSON string literal.
inline std::string json_escape(const std::string &s) {
  std::string o;
  for (char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if ((unsigned char)c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof(b), "\\u%04x", c);
          o += b;
        } else {
          o += c;
        }
    }
  }
  return o;
}

}  // namespace io
