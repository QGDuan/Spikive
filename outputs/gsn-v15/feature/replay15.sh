#!/bin/bash
# Run with the GaussianNeurons and V14/V15 workspace still available.
set -eo pipefail
source "$(dirname "$0")/env.sh"
process() {
  local file="$1"
  shift
  "$F15PY" -Bu "$file.py" "$@"
}
teachers() {
  local field
  for field in dinov3 radio sam1 sam2; do
    process frozen15 "$field" train,test
  done
  for field in sam1 sam2; do
    process stimulus15 "$field"
  done
  process verify15
  process probes15
  for field in sam1 sam2; do
    process prompt15 "$field"
    process score_prompt15 "$field"
  done
  process gallery15
  for field in sam1 sam2 dinov3 radio; do
    process prepare_alternatives15 "$field"
  done
}
observations() {
  local field scene
  for scene in scan97 scan24 room bonsai lounge horse garden truck; do
    for field in sam1 sam2 dinov3 radio; do
      test -r "$FBASE/../root/fixed/$scene/$field.json"
      test -r "../ply/$scene/$field.ply"
      test -r "../history/proof/${scene}_${field}_U15.csv"
    done
  done
  process peaks15
  process field15
  process diagnostic15
  process alternatives15
  process dtu_specificity15
  process threshold15
  process extraction_bound15
}
results() {
  process summary15
  process extra_summary15
  process threshold_report15
  process extraction_report15
  process report15
  process check15
  sha256sum --check --quiet manifest.sha256
}
case "${1:-verify}" in
  verify) sha256sum --check --quiet manifest.sha256 ;;
  teachers) teachers ;;
  observe) observations ;;
  report) results ;;
  all) teachers; observations; results ;;
  *) printf 'usage: bash replay15.sh [verify|teachers|observe|report|all]\n'; exit 2 ;;
esac
