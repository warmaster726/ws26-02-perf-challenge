#!/usr/bin/env bash
# Build kernel.cu -> libflow.so for V100 (sm_70) by default; set LF_ARCH=sm_XX for
# other GPUs.  Requires nvcc on PATH (the cuda/12.4 module provides nvcc and
# cuBLAS).  eval.py runs this before solution.py is imported.
#   -O3                 : vectorise the host FP32<->FP64 staging loops
#   -Xcompiler -fopenmp : parallel host narrowing/widening (guarded by _OPENMP;
#                         the library still builds without it)
set -euo pipefail
cd "$(dirname "$0")"
nvcc -O3 -std=c++17 -arch="${LF_ARCH:-sm_70}" \
     -Xcompiler -fPIC -Xcompiler -fopenmp -Xcompiler -O3 \
     --shared kernel.cu -o libflow.so -lcublas -lgomp
