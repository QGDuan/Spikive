set -eo pipefail
source "$(dirname "$0")/env.sh"
mapfile -t variants < <("$PY" -B -c 'from data18 import *; print(*[k+"="+v for k,v in meta(Z/"metrics/lock")["methods"].items()],sep="\n")')
"$PY" -Bu code/run18.py U16 "${variants[@]}" --split blind --workers 6
