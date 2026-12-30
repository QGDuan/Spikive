#!/usr/bin/env bash
# Independent numerical audit of sealed data. No CUDA or network access is needed.
set -eo pipefail
source "$(dirname "$0")/env14.sh"
for section in planning inference projection baselines design commit final;do sha256sum --quiet -c logs/$section.sha256;done
for k in 12 13 14;do test "$(node code/lock14.cjs "$k")" = "$(cat "logs/V$k.lock")";done
"$py" -B - <<'PY'
from fresh14_ablate import *
from fresh14_controls import controls
from fresh14_sampling import sampling
import subprocess
create()
arms=variants()
q=paired()
for name,records in {
  'fresh14_pairs.csv':q, 'fresh14_targets.csv':targets(q), 'fresh14_summary.csv':summary(q),
  'leave_one_target_out.csv':leave(q), 'fresh14_controls.csv':controls(),
  'sampling_vs_decoder.csv':sampling(), **ablate(arms)
}.items():
    assert table(records)==(OUT/name).read_bytes(), name
for rev in arms:
    s,w=read_scores(rev)
    assert len({(r['scene'],r['teacher']) for r in w['replays']})==32
    assert sha(json.dumps(w['assets'],separators=(',',':')).encode())==w['hash']
    assert len({r['feature']for r in w['replays']})==32
    assert len(s)==452*N
    check={(r['scene'],r['teacher']):r for r in s if r['source']=='1' and r['draw']=='0'and r['idx']==str(json.loads((OUT/'fresh14_plan.json').read_text())['preregistered_examples'][r['scene']])}
    assert len(check)==32
    with np.load(OUT/f'example_masks_V{rev}.npz')as z:
        assert len(z.files)==32
        for (sc,teacher),r in check.items(): assert sha(z[sc+'_'+teacher].tobytes())==r['mask_sha']
print('All fresh-ray checks passed.',len(arms),'arms,',240*N,'queries and',452*N,'projections per arm.')
PY
