#!/bin/bash
# Rebuild only the selected evidence and matched controls. Training files are never changed.
set -eo pipefail
source "$(dirname "$0")/p11.sh"
"$py" -B code/p11prep.py
export P11_PREVIEW="$P11_TMP/pure17"
"$py" -B code/p11cache.py
"$py" -B code/a11_materialize.py "$P11_TMP"
scenes=(scan97 scan24 room garden horse truck lounge bonsai)
p11_bench_all(){
 printf '%s\n' "${scenes[@]}" | xargs -P5 -I@ node code/p11bench.cjs @ "$@"
}
# Distinct prefixes identify the input field and physical precision.
export P11_SITE=1
p11_bench_all fixed adaptive F5fixed F5adaptive F8fixed F8adaptive U0twice U0adaptive W11twice W11adaptive W11fixed
"$py" -Bu code/p11eval.py Z fixed adaptive F5fixed F5adaptive F8fixed F8adaptive U0twice U0adaptive W11twice W11adaptive W11fixed
bash code/p11ctrl.sh
bash code/p11pair.sh
mkdir -p metrics/p11_ids
cp "$P11_TMP"/ids/*_{U0,W11}twice.npz metrics/p11_ids
"$py" -B code/p11receipt.py twice
"$py" -B code/p11sym.py
P11_DECODER="$P11_TMP/symmetric.js" p11_bench_all W11symmetric W11reverse U0symmetric U0reverse
"$py" -Bu code/p11eval.py W11symmetric W11reverse U0symmetric U0reverse
bash code/p11final.sh
bash code/p11finalctrl.sh
"$py" -B code/p11audit.py
