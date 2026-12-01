"""Compare a rendered image with the 25k-spp reference image.

Pure Python standard library - no numpy / OpenCV / Pillow needed.

usage:
    python evaluate.py [image] [reference]
    python evaluate.py --to-ppm in.png out.ppm      # convert PNG -> binary PPM

Defaults (same as the original script): build/image-cuda.ppm vs
build/result_25k.png, falling back to smallpt/result_25k.png.

Two numbers are printed:
  * course MSE - identical to the original evaluate.py, which subtracted and
    squared *uint8* numpy arrays. Both operations wrap modulo 256, so this is
    not a true MSE, but it is the metric behind the project's "MSE < 52" goal
    and the reported 51.28.
  * true MSE / PSNR - the correct per-channel mean squared error.
"""
import os
import struct
import sys
import zlib


def _read_png(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos, idat, w = 8, [], None
    while pos < len(data):
        length, ctype = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
            if depth != 8 or color not in (2, 6) or interlace:
                raise ValueError("only 8-bit non-interlaced RGB/RGBA PNG supported")
            bpp = 3 if color == 2 else 4
        elif ctype == b"IDAT":
            idat.append(chunk)
        elif ctype == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    out = bytearray(w * h * 3)
    prev = bytearray(stride)
    p = 0
    for y in range(h):
        ftype = raw[p]
        line = bytearray(raw[p + 1:p + 1 + stride])
        p += 1 + stride
        if ftype == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif ftype == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif ftype == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif ftype == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        if bpp == 3:
            out[y * w * 3:(y + 1) * w * 3] = line
        else:
            row = out[y * w * 3:(y + 1) * w * 3]
            for x in range(w):
                row[x * 3:x * 3 + 3] = line[x * 4:x * 4 + 3]
            out[y * w * 3:(y + 1) * w * 3] = row
        prev = line
    return w, h, bytes(out)


def _read_ppm(data):
    tokens, pos = [], 2
    magic = data[:2]
    if magic not in (b"P3", b"P6"):
        raise ValueError("not a PPM file")
    # header: width height maxval
    while len(tokens) < 3:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while data[pos:pos + 1] not in (b"\n", b""):
                pos += 1
            continue
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(int(data[start:pos]))
    w, h, maxval = tokens
    if maxval != 255:
        raise ValueError("only maxval 255 supported")
    if magic == b"P6":
        pos += 1
        return w, h, bytes(data[pos:pos + w * h * 3])
    vals = data[pos:].split()
    return w, h, bytes(int(v) for v in vals[:w * h * 3])


def _read_bmp(data):
    off, = struct.unpack("<I", data[10:14])
    w, h = struct.unpack("<ii", data[18:26])
    bpp, = struct.unpack("<H", data[28:30])
    if bpp != 24:
        raise ValueError("only 24-bit BMP supported")
    stride = (w * 3 + 3) & ~3
    out = bytearray(w * abs(h) * 3)
    for row in range(abs(h)):
        y = abs(h) - 1 - row if h > 0 else row
        src = data[off + row * stride: off + row * stride + w * 3]
        dst = y * w * 3
        out[dst:dst + w * 3:3] = src[2::3]
        out[dst + 1:dst + w * 3:3] = src[1::3]
        out[dst + 2:dst + w * 3:3] = src[0::3]
    return w, abs(h), bytes(out)


def read_image(path):
    """Returns (width, height, rgb bytes) for PNG, PPM (P3/P6) or BMP."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] == b"\x89PNG":
        return _read_png(data)
    if data[:2] in (b"P3", b"P6"):
        return _read_ppm(data)
    if data[:2] == b"BM":
        return _read_bmp(data)
    raise ValueError("unsupported image format: " + path)


def write_ppm_p6(path, w, h, rgb):
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h))
        f.write(rgb)


def mse(img, ref):
    """Returns (course_mse, true_mse)."""
    if len(img) != len(ref):
        raise ValueError("image sizes differ")
    # course metric: uint8 subtraction then uint8 square (both wrap mod 256)
    sq_course = [((d * d) & 255) for d in range(256)]
    hist = [0] * 511
    for a, b in zip(img, ref):
        hist[a - b + 255] += 1
    n = len(img)
    course = sum(cnt * sq_course[(i - 255) & 255] for i, cnt in enumerate(hist) if cnt)
    true = sum(cnt * (i - 255) ** 2 for i, cnt in enumerate(hist) if cnt)
    return course / n, true / n


def main(argv):
    if len(argv) >= 2 and argv[1] == "--to-ppm":
        w, h, rgb = read_image(argv[2])
        write_ppm_p6(argv[3], w, h, rgb)
        print("wrote", argv[3])
        return 0
    here = os.path.dirname(os.path.abspath(__file__))
    img_path = argv[1] if len(argv) > 1 else "build/image-cuda.ppm"
    if len(argv) > 2:
        ref_path = argv[2]
    else:
        ref_path = "build/result_25k.png"
        if not os.path.exists(ref_path):
            ref_path = os.path.join(here, "smallpt", "result_25k.png")
    w1, h1, img = read_image(img_path)
    w2, h2, ref = read_image(ref_path)
    if (w1, h1) != (w2, h2):
        print("size mismatch: %dx%d vs %dx%d" % (w1, h1, w2, h2))
        return 1
    course, true = mse(img, ref)
    import math
    psnr = 10 * math.log10(255 * 255 / true) if true > 0 else float("inf")
    print("mean squared error: ", course, "  (course metric, as originally reported)")
    print("true MSE          : %.4f   PSNR: %.2f dB" % (true, psnr))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
