#!/usr/bin/env bash
# Regenerate the self-supervised 3D branch. This script has no evaluation stage.
set -eo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
learn_root="${R12:-/dev/shm/gsn12/root}"
source "$script_dir/env12.sh"
export R12="$learn_root"
export SELF12_ROOT="${SELF12_ROOT:-/dev/shm/gsn12/self12}"
export SELF12_PHYSICAL="${SELF12_PHYSICAL:-$SELF12_ROOT/physical}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$SELF12_ROOT" TMP="$SELF12_ROOT"
mkdir -p "$SELF12_ROOT"
unset SEL_T SEL_SC SELF12_PURE_ONLY
case "${1:-verify}" in
  restore|verify|compare)
    "$py" -B code/self12_archive.py "${1:-verify}"; exit ;;
  physical)
    "$py" -B code/self12_rays.py; exit ;;
  gain)
    "$py" -B code/self12_recur.py gain3; exit ;;
  pure)
    export SELF12_PURE_ONLY=1 ;;
  fit)
    # Required external mapping: corresponding V12 frozen-field addresses only.
    "$py" -B - <<'PY'
from pathlib import Path
import os,hashlib,json
root=Path(os.environ['R12'])/'learn/contrast'
for sc in 'horse garden room truck lounge bonsai scan97 scan24'.split():
    for t in 'sam1 sam2 dinov3 radio'.split():
        base=root/f'{sc}_{t}'
        stamp=json.loads((Path('ply')/sc/(t+'.json')).read_text())
        meta=json.loads(base.with_suffix('.json').read_text())
        key=base.with_suffix('.idx').read_bytes()
        assert (meta['scene'],meta['teacher'],meta['feature'])==(sc,t,stamp['feature_sha'])
        assert len(key)==stamp['n']*2 and hashlib.sha256(key).hexdigest()==meta['idx']
PY
    ;;
  *) echo 'usage: bash code/self12.sh {physical|pure|fit|gain|verify|compare|restore}' >&2; exit 2 ;;
esac
if [[ "${SELF12_PHYSICAL_READY:-0}" != 1 ]];then
  "$py" -B code/self12_rays.py
fi
g++ -O3 -std=c++17 -fPIC -shared -march=native code/self12_tree.cc -o "$SELF12_ROOT/tree.so"
"$py" -B code/self12_geom.py
SEL_JOBS=5 "$py" -B code/self12_train.py A
SEL_JOBS=4 "$py" -B code/self12_pool.py A 64
"$py" -B code/self12_fit.py 24 8
if [[ "${1:-}" == fit ]];then
  "$py" -B code/self12_multi.py h 0.5 4 2
fi
