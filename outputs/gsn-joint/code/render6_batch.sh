#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
source code/env6.sh
run_camera_batch(){
    local mode="$1" scene
    shift
    for scene in "$@";do
        local dst="/dev/shm/gsn6/render/runs/$mode/$scene/verify.json"
        if test -s "$dst" && grep -q '"steps": 240,' "$dst";then
            echo verified "$mode" "$scene"
            continue
        fi
        until "$py" -c 'import torch;raise SystemExit(0 if torch.cuda.mem_get_info()[0]>=5*1024**3 else 2)';do sleep 4;done
        echo "$scene" "$mode" start "$(date -u)"
        "$py" -u code/render6_train.py "$scene" "$mode" >"render/logs/${mode}_${scene}.log" 2>&1 || { tail -c 1080 "render/logs/${mode}_${scene}.log";return 1; }
        tail -3 "render/logs/${mode}_${scene}.log"
    done
}
run_camera_batch "$@"
