#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
export OUT15="$P/outputs" ROOT15="$P"
export PYTHONPATH="$PROJECT/core/gsn_features:$PROJECT"
for sub in interactive/code/frozen interactive lab synapse rbf-pulse adaptive online joint features split v9 v10 v11 v12; do
 if [[ "$sub" = interactive/code/frozen ]];then export PYTHONPATH="$OUT15/gsn-$sub:$PYTHONPATH";else export PYTHONPATH="$OUT15/gsn-$sub/code:$PYTHONPATH";fi
done
export R12="$FBASE" P11_TMP="$FBASE" U11="$FBASE" GSN7_TMP=$FBASE/general GSN6_TMP="$FBASE" GSN5_TMP="$FBASE/scratch"
export GSN7_SAM_HOME="$HOME/.cache/GaussianNeurons/sam" GSN7_IMAGE_ROOT="$HOME/.cache/GaussianNeurons/image_family" GSN7_SCALE=1 GSN7_SAM2_SIZE=large
export TORCH_HOME="$FBASE/torch" HF_HOME="$FBASE/hf" D311="$FBASE/dino" D311_RAYS="$FBASE/rays" R4="$FBASE/radio" R4_OUTPUT_ROOT="$FBASE/radio"
export PYTHONPATH="$OUT15/gsn-v15/code:$OUT15/gsn-v14/scale:$OUT15/gsn-v15/history:$OUT15/gsn-v15/feature:$PYTHONPATH"
for t in "${@:2}"; do
 "$PY" -Bu - "$1" "$t" <<'PY'
import frozen15,sys,os,inspect
from pathlib import Path
part,teacher=sys.argv[1:]
assert part in ('train','test')
frozen15.here=Path.cwd()
if teacher=='dinov3':
    import importlib.util as iu
    spec=iu.find_spec('g10_common')
    mod=iu.module_from_spec(spec)
    sys.modules['g10_common']=mod
    g=Path(spec.origin).read_text().replace('/dev/shm/gsn10/general',os.environ['GSN7_TMP'])
    exec(compile(g,spec.origin,'exec'),vars(mod))

src=inspect.getsource(frozen15.extract).replace('6.3 * 1024**3','5750 * 1024**2')
src=src.replace('dict(arrays, grid=final, hw=rgb.shape[:2], view=v)','dict(grid=final, hw=rgb.shape[:2], view=v)')
src=src.replace('store(dst / "grids" / t / sc / f"{v}.npy", arrays["native"])','pass')
exec(compile(src,'frozen15-cap','exec'),vars(frozen15))
frozen15.extract(teacher,[part],os.environ.get("SCENE20","").split() or frozen15.scenes)
PY
done
