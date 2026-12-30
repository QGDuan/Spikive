#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
: "${V12:=${PWD%/gsn-v13/render}/gsn-v12/ray}"
: "${T13:=/dev/shm/gsn13/render}"
mkdir -p "$T13/new"
cp "$V12"/{w10splat.js,time12draw.js,play12.js,decode12.js} "$T13/new/"
python3 apply.py "$T13/new"
for x in "$T13"/new/*.js;do node --check "$x";done
