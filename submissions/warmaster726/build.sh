#!/usr/bin/env bash
# Build kernel.cu -> libflow.so for V100 (sm_70) by default; set LF_ARCH=sm_XX for other GPUs. Requires nvcc on PATH
# (the cuda/12.4 module provides nvcc and cuBLAS). Runs before solution.py is imported.
set -euo pipefail
cd "$(dirname "$0")"
nvcc -O3 -std=c++17 -arch="${LF_ARCH:-sm_70}" -Xcompiler -fPIC --shared kernel.cu -o libflow.so -lcublas
