#!/usr/bin/env bash
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
t=${W10_TMP:-/dev/shm/gsn10/ray}
mkdir -p "$t"
if [[ -x "$t/wasm/usr/lib/llvm-15/bin/clang" ]];then
 export LD_LIBRARY_PATH="$t/wasm/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
 export PATH="$t/wasm/usr/lib/llvm-15/bin:$t/wasm/usr/bin:$PATH"
fi
clang --target=wasm32 -O3 -msimd128 -fno-fast-math -ffp-contract=off -fno-builtin -nostdlib -Wl,--no-entry -Wl,--import-memory -Wl,--allow-undefined -Wl,--export=prepare -Wl,--export=decode -Wl,--export=pool -Wl,--export=accept -Wl,--export=propagate -Wl,--strip-all code/w10receive.c -o "$t/receive.wasm"
node - "$t/receive.wasm" <<'JS'
const fs=require('fs'),bin=fs.readFileSync(process.argv[2]);
const imports=WebAssembly.Module.imports(new WebAssembly.Module(bin));
if(imports.some(a=>!['exp','memory'].includes(a.name)))throw Error(JSON.stringify(imports));
fs.writeFileSync('code/w10wasm.js',"const receiveBytes='"+bin.toString('base64')+"';\n")
JS
