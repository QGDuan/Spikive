#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
a=groupspread+up+bundle+radius+sync+unique+separate+offset+jgain+jbias+jfeature+stopmask
bash code/dev.sh scale \
  K1=$a+broad K2=$a+temper K3=$a+conflict K4=$a+cohere K5=$a+reliable K6=$a+noPair K7=$a+noCos
