#!/usr/bin/env bash
# One pass only, after the owner's prediction lock.
set -euo pipefail
. "$(dirname "$0")/env.sh"
[[ -s ../qa/predictions.sha256 ]]
sha256sum --quiet -c baseline.sha256 protocol.sha256 add.sha256 data.sha256
"$PY" -B - <<'PY'
from analysis import *
lock=J.parent/'qa/predictions.sha256'
expected={(J.parent/'predictions'/b/f'{s}.npz').resolve() for b in BATCHES for s in read(J/f'seeds/{b}.json')}
actual={}
for line in lock.read_text().splitlines():
    h,p=line.split(None,1)
    path=Path(p.lstrip('*'))
    hits={(d/path).resolve() for d in [J,J.parent,J.parents[1],J.parents[2],lock.parent,J.parent/'predictions']if(d/path).exists()}
    if hits&expected:
        assert len(hits)==1
        f=hits.pop()
        assert f not in actual and hd(f)==h
        actual[f]=h
assert set(actual)==expected and len(actual)==84
print('84 prediction checksums OK')
PY
if [[ ! -f trial/receipt.json ]]; then
  "$PY" -Bu project_trial.py trial | tee logs/trial.log
fi
"$PY" -W ignore::FutureWarning -Bu analysis.py | tee logs/analysis.log
"$PY" -Bu verify.py | tee logs/verify.log
"$PY" -Bu decompose.py | tee logs/decompose.log
"$PY" -Bu examples.py

"$PY" -Bu mechanism.py | tee logs/mechanism.log
