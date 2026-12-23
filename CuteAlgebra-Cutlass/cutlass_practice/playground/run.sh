#!/bin/bash
# Build and run a host-only CuTe file with clang++. No GPU, no nvcc.
# Usage: ./run.sh arith_tuple.cu
# The first run downloads the headers (CUTLASS, libcudacxx, CUDA runtime) to ~/.cache/cute-host.
set -euo pipefail

SRC=${1:?usage: ./run.sh file.cu}
DEPS=${CUTE_HOST_DEPS:-$HOME/.cache/cute-host}
NV=https://developer.download.nvidia.com/compute/cuda/redist
mkdir -p "$DEPS"

sparse_clone() {  # repo tag dir
    local out="$DEPS/$(basename "$1")-$2"
    [ -e "$out/.ready" ] && return
    rm -rf "$out"
    git -c advice.detachedHead=false clone -q --depth 1 -b "$2" --filter=blob:none --sparse \
        "https://github.com/$1.git" "$out"
    git -C "$out" sparse-checkout set "$3"
    touch "$out/.ready"
}

cuda_headers() {  # component sha256
    local name="$1-linux-x86_64-13.0.48-archive"
    [ -e "$DEPS/$name/include" ] && return
    curl -fsSL "$NV/$1/linux-x86_64/$name.tar.xz" -o "$DEPS/$name.tar.xz"
    echo "$2  $DEPS/$name.tar.xz" | shasum -a 256 -c - >/dev/null
    tar xJf "$DEPS/$name.tar.xz" -C "$DEPS"
    rm "$DEPS/$name.tar.xz"
}

pids=()
sparse_clone NVIDIA/cutlass v4.8.1 include & pids+=($!)
sparse_clone NVIDIA/cccl v3.1.0 libcudacxx/include & pids+=($!)
cuda_headers cuda_cudart 30ffafae23833dafc965cf4e4d034f8553805586959328c64e2c47b3ef3bcd55 & pids+=($!)
cuda_headers cuda_crt ac444278c0f9d72b4a1b26c3bd9c694f07e1dbdc1e309aac9fd668378692e3e4 & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

BIN=$(mktemp -d)
trap 'rm -rf "$BIN"' EXIT
clang++ -x c++ -std=c++17 -w -Wno-invalid-specialization \
    -I "$DEPS/cutlass-v4.8.1/include" \
    -I "$DEPS/cccl-v3.1.0/libcudacxx/include" \
    -I "$DEPS/cuda_cudart-linux-x86_64-13.0.48-archive/include" \
    -I "$DEPS/cuda_crt-linux-x86_64-13.0.48-archive/include" \
    "$SRC" -o "$BIN/a.out"
"$BIN/a.out"
