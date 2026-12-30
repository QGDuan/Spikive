#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
p=groupspread+up+bundle+radius+sync+unique+separate+offset
f=jfeature+stopmask
q=$p+jW+jgain+jbias
bash code/dev.sh joint \
  J0=$q+$f J1=$p+jgain+jbias+$f J2=$p+jW+confirm+jbias+$f J3=$q \
  JA=$p+aW+again+abias JP=$p+pW+pgain+pbias JN=$p+jW+jgain+neuronbias+$f \
  JC=$q+$f+current JV=$q+noSimilarity JS=$q+noInput+$f JH=$q+hardStop+$f
