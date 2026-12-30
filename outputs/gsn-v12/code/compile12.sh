#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
localclang="$R12/llvm"
if [[ ! -x "$localclang/usr/lib/llvm-15/bin/clang" ]];then
  mkdir -p "$localclang"
  (cd "$localclang" && apt-get download clang-15 libclang-cpp15 lld-15 && for f in ./*.deb; do dpkg-deb -x "$f" .;done)
fi
export PATH="$localclang/usr/lib/llvm-15/bin:$localclang/usr/bin:$PATH" LD_LIBRARY_PATH="$localclang/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
clang --target=wasm32 -O3 -msimd128 -fno-fast-math -ffp-contract=off -fno-builtin -nostdlib -Wl,--no-entry -Wl,--import-memory -Wl,--export=expand -Wl,--strip-all code/vector12.c -o code/vector12.wasm
