#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
p=groupspread+bundle+radius+sync+unique+separate
r=$p+up+offset+jgain+jbias+jfeature+stopmask
s=$p+jgain+neuronbias+jfeature+stopmask
bash code/dev.sh calibration \
  L1=$r+shrink L2=$r+spreadTrust L3=$r+Wfit+shrink L4=$r+Wfit+spreadTrust \
  L5=$r+soma L6=$s L7=$s+soma L8=$r+shrink+soma
