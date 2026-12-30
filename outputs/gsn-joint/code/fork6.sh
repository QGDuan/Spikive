#!/bin/bash
set -eu
source "$(dirname "$0")/env6.sh"
cd "$d"
while [[ ! -s input/room_raw.csv ]];do sleep 10;done
bash code/steady6.sh horse bonsai >logs/steady-c.log 2>&1
