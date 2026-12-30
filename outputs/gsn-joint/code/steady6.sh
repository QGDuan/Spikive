#!/bin/bash
set -eu
source "$(dirname "$0")/env6.sh"
cd "$d"
for sc in "$@";do
 if [[ -s steady/paired/${sc}_reset.csv ]];then continue;fi
 until "$py" -c 'import torch,sys;sys.exit(torch.cuda.mem_get_info()[0]<7*1024**3)';do sleep 12;done
 echo "$sc start $(date -u)"
 "$py" -u code/input6.py "$sc" steady >"logs/steady-$sc.log" 2>&1
 echo "$sc end $(date -u)"
done
