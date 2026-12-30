#!/bin/bash
set -eu
source "$(dirname "$0")/env8.sh"
cd "$h"
for m in learn8 stop8 base8;do "$py" -u code/$m.py radio >logs/${m%8}_radio.log 2>&1 & done;wait
"$py" -u code/predict8.py radio >logs/predict_radio.log 2>&1 &
for m in learn8 stop8;do "$py" -u code/$m.py radio native >logs/${m%8}_radio_native.log 2>&1 & done;wait
"$py" -u code/predict8.py radio native >logs/predict_radio_native.log 2>&1
