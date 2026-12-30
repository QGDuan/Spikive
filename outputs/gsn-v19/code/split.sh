#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
p=groupspread
s=confirm+up+bundle+radius+sync+unique+separate
bash code/dev.sh sep \
  D0=$p+bias+$s D1=$p+Wfit+bias+$s D2=$p+fitbias+$s+offset D3=$p+Wfit+fitbias+$s+offset \
  D4=$p+rawFit+bias+$s D5=$p+rawFit+fitbias+$s+offset D6=$p+Wfree+fitbias+$s+offset
