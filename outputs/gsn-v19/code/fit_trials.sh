#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
test "$(find metrics/fit -name '*.json'|wc -l)" = 32
p=groupspread
s=confirm+up+bundle+radius+sync+unique
bash code/dev.sh weights \
  QW=$p+Wfit+bias+$s QB=$p+fitbias+$s QJ=$p+Wfit+fitbias+$s \
  QS=$p+Wdec+fitbias+$s QP=$p+pairbias+$s \
  QR=$p+rawFit+bias+$s QN=$p+Wfree+bias+$s
