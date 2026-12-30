set -euo pipefail
source "$(dirname "$0")/env.sh"
out="$Z"
source "$Z/eval/env.sh"
for kind in self cross;do
  extra=()
  if [[ "$kind" == cross ]];then extra=(--cross);fi
  "$PY" -Bu devscore.py U16 U14 U15 U16 L17 B17 D1 D2 H2 T3 T5 K2 K7 R2 CG --edge -j 3 --detail "${extra[@]}" >"$out/logs/dev-${kind}.txt"
done
