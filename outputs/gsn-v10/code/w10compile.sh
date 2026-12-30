#!/usr/bin/env bash
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cat code/w10arrays.js code/w10wasm.js code/w10accelerate.js code/w10graph.js code/w10pulse.js code/w10worker.js > ray/decode9.js
node --check ray/decode9.js
node --check ray/w10splat.js
