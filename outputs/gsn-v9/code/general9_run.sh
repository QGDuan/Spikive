#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/general9.sh"
case ${1:-fixed} in
  fixed)
    printf '%s\n' scan97 scan24 garden horse room truck lounge bonsai | xargs -P3 -n1 bash -c '"$py" -Bu code/general9.py "$1" >"logs/general9_base_$1.log" 2>&1' run
    printf '%s\n' sam1 sam2 dinov3 radio | xargs -P4 -n1 bash -c '"$py" -Bu code/general9_fit.py fixed "$1" >"logs/general9_fit_fixed_$1.log" 2>&1' run
    bash code/general9_rel.sh fixed
    "$py" -Bu code/general9_eval.py fixed A B >logs/general9_eval_AB.log
    bash code/general9_pipeline.sh fixed C P
    bash code/general9_pipeline.sh fixed R U
    bash code/general9_pipeline.sh fixed I N
    "$py" -Bu code/general9_diag.py scan97 horse garden room truck lounge bonsai scan24
    "$py" -Bu code/general9_density.py scan97 horse garden bonsai lounge truck >logs/general9_density.log
    ;;
  local)
    test "$(find "${GSN9_GRID_ROOT:-/dev/shm/gsn9/render}/grids" -name READY |wc -l)" -ge 32 || { echo 'First run bash code/render9_grids.sh' >&2; exit 1; }
    "$py" -Bu code/general9_rays.py >logs/general9_rays.log
    printf '%s\n' sam1 sam2 dinov3 radio | xargs -P4 -n1 bash -c '"$py" -Bu code/general9_local.py "$1" >"logs/general9_features_$1.log" 2>&1' run
    bash code/general9_local.sh
    bash code/general9_rel.sh local
    bash code/general9_pipeline.sh local L Q
    bash code/general9_pipeline.sh local V J
    bash code/general9_pipeline.sh local K M
    ;;
  web)
    "$py" -Bu code/general9_web.py A B C >logs/general9_eval_WABC.log
    "$py" -Bu code/general9_web.py R >logs/general9_eval_WR.log
    "$py" -Bu code/general9_eval.py proxy GWB GWR GR >logs/general9_eval_proxy.log
    "$py" -Bu code/general9_web.py I >logs/general9_eval_WI.log
    "$py" -Bu code/general9_eval.py proxy GWI GI >logs/general9_eval_proxy_I.log
    ;;
  auxiliary)
    bash code/general9_pipeline.sh fixed T D H
    bash code/general9_pipeline.sh fixed E F
    bash code/general9_pipeline.sh fixed S
    ;;
  audit)
    "$py" -Bu code/general9_manifest.py |tee logs/general9_manifest.log
    "$py" -Bu code/general9_compare.py |tee logs/general9_compare.log
    ;;
  *) echo 'Choose fixed, local, web, auxiliary, or audit' >&2; exit 1;;
esac
