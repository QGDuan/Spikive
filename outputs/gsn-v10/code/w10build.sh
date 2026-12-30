#!/usr/bin/env bash
# Rebuild only the local V10 workbench's compressed data and the worker.
# Needs the released 32 geometry archives, independent fields and g10 dictionaries.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source code/g10.sh
export W10_TMP="${W10_TMP:-/dev/shm/gsn10/ray}"
export W10_NET=$S/net TMPDIR="$W10_TMP/tmp"
mkdir -p "$TMPDIR"
export W10_JOBS="${W10_JOBS:-2}"
unset W10_DRY W10_SKIP_COMBINE W10_PRIOR
export W10_FIELD=local W10_SH=5 W10_LEVELS=11 W10_RAW=1 W10_CALIBRATION=CA
"$py" -B code/g10_store.py restore
"$py" -B code/g10_photons.py restore
"$py" -B code/w10geometry.py safe
"$py" -B code/w10independent.py
"$py" -B code/w10vq.py
"$py" -B code/w10graph.py shared
"$py" -B code/w10graph.py local+locbias local native+locbias locbias
bash code/w10compile.sh
"$py" -B code/w10install.py safe locbias S local
"$py" -B code/boot10.py boot
"$py" -B code/w10verify.py
