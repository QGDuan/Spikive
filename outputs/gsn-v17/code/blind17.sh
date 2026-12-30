set -eo pipefail
source "$(dirname "$0")/env.sh"
mapfile -t variants < <("$PY" -B -c 'from data17 import *; print(*[k+"="+v for k,v in meta(Z/"metrics/lock")["methods"].items()],sep="\n")')
"$PY" -Bu code/run17.py U16 "${variants[@]}" --split blind --workers 6
