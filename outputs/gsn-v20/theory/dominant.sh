#!/bin/bash
# Create a private diagnostic rasterizer in volatile memory. Never install it.
set -eo pipefail
source "$(dirname "$0")/../eval/env.sh"
export C20=/dev/shm/gsn20/dominant
export LIB="$O20/../work/interactive/corrected/libs/non_diff_mechanism"
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=2
mkdir -p "$C20"; cd "$C20"
"$PY" -B - <<'PY'
from pathlib import Path
import os,shutil,hashlib
lib=Path(os.environ['LIB'])
for name in ('setup.py','ext.cpp','rasterize_points.cu','rasterize_points.h','non_diff_mechanism/__init__.py'):
    Path(name).parent.mkdir(exist_ok=True)
    shutil.copyfile(lib/name,name)
shutil.copytree(lib/'cuda_rasterizer','cuda_rasterizer',dirs_exist_ok=True)
if not Path('third_party').exists():Path('third_party').symlink_to(lib/'third_party')
f=Path('cuda_rasterizer/forward.cu')
text=f.read_text()
print('base',hashlib.sha256(text.encode()).hexdigest())
old='C[ch] += features[collected_id[j] * CHANNELS + ch] * w;'
assert text.count(old)==1
text=text.replace(old,'''{
                if (ch == 0 && w > C[1]) {
                    C[0]=float(collected_id[j]+1);
                    C[1]=w;
                }
                if (ch==2) C[2]+=features[collected_id[j]*CHANNELS+2]*w;
            }''')
f.write_text(text)
print('diagnostic',hashlib.sha256(text.encode()).hexdigest())
PY
"$PY" -B setup.py build_ext --inplace

