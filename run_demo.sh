#!/usr/bin/env bash
# Linux / macOS: build (if needed) and start the web demo.
set -e
cd "$(dirname "$0")"
if [ ! -x bin/cu_smallpt ] && [ ! -x bin/smallpt_cpu ]; then
  mkdir -p bin
  if command -v nvcc >/dev/null 2>&1; then
    echo "building CUDA renderer ..."
    nvcc -O3 -std=c++14 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 \
      -o bin/cu_smallpt smallpt/main.cu
  else
    echo "nvcc not found - GPU renderer skipped (CPU only)"
  fi
  echo "building CPU baseline ..."
  if g++ -O3 -fopenmp -std=c++14 -o bin/smallpt_cpu smallpt/smallpt.cpp 2>/dev/null; then :;
  else c++ -O3 -std=c++14 -o bin/smallpt_cpu smallpt/smallpt.cpp; fi
fi
exec python3 demo/server.py "$@"
