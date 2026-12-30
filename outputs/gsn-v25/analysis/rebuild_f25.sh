#!/usr/bin/env bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
# Clean, local F25 fit. Only the per-model PLY inputs, fit code and one core digest enter the stage.
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd)"
py="${PY:-$PYTHON}"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="${GSN_V24:-$SPIKIVE_DATA/gsn-v24}/work/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
dst="$(mktemp -d "${1:-$src/work}/clean-f25.XXXXXXXX")"
echo "$dst"
export SPIKIVE_ARCHIVE="$dst"
mkdir -p "$dst/gsn-v14" "$dst/gsn-v25"/{code,ref24/code/upstream,work,runtime,metrics}
ln -s "$(realpath "$src/../gsn-v14/ply")" "$dst/gsn-v14/ply"
cd "$dst/gsn-v25"
cp "$src"/code/{paths,native,complete,receiver}.py code/
cp "$src"/ref24/code/{pool.py,fit.py,core.cjs,compile.sh} ref24/code/
cp "$src"/ref24/code/upstream/{picker.cpp,self12_tree.cc,fit_terminal14.py,time12.py} ref24/code/upstream/
cp "$src"/runtime/{build.py,spikive.cjs} runtime/
cp "$src"/replica/code/joint.py work/joint_source.py
mkdir -p replica/{code,models,metrics}
mv work/joint_source.py replica/code/joint.py
"$py" -B - <<'PY'
from pathlib import Path
import json, hashlib
p='ref24/code/core.cjs'
Path('metrics/plan.json').write_text(json.dumps(dict(sha={p:hashlib.sha256(Path(p).read_bytes()).hexdigest()})))
PY
bash ref24/code/compile.sh
ln -s ../ref24/work/tree.so work/tree.so
"$py" -B code/native.py
"$py" -B code/complete.py --native
"$py" -B code/receiver.py --native
"$py" -B replica/code/joint.py
"$py" -B runtime/build.py
# Only after the fit and packaging are complete, compare against the archived outputs.
"$py" -B - "$src" <<'PY'
import sys,json,hashlib,numpy as np
from pathlib import Path
base=Path(sys.argv[1]);out=[]
for p in sorted(Path('models/own').glob('*.npz')):
 tag=p.stem
 def get(a):return json.loads(a.read_text())
 for file,keys in [(p,['codes','F25','scale']),(Path('replica/models')/p.name,['W','scale'])]:
  with np.load(file)as x,np.load(base/file)as y:
   for k in keys:assert np.array_equal(x[k],y[k]),(file,k)
 for file in [Path('models/receiver')/(tag+'.json'),Path('replica/models')/(tag+'.json')]:
  assert get(file)['w']==get(base/file)['w'],file
 payload=Path('runtime/fields')/(tag+'.gsn')
 assert payload.read_bytes()==(base/payload).read_bytes(),payload
 out.append(dict(field=tag,code_W_scale_and_receiver_identical=True,joint_identical=True,package_sha=hashlib.sha256(payload.read_bytes()).hexdigest()))
assert len(out)==32
Path('metrics/clean.json').write_text(json.dumps(out,indent=1)+'\n')
print('independent 3D builds matched',len(out))
PY
