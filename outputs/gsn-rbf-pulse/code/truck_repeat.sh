#!/usr/bin/env bash
# New run names keep the previous 1500-step pair intact.
set -euo pipefail
cd "$(dirname "$0")"
out="$(cd .. && pwd)"
work="$out/../../work/interactive"
dir="$work/rbf/long"
declare -A a
for v in repeat repeat_mass;do
    if ! test -s "$dir/$v/truck/gs_model/gs_semantic_5500.ply";then
        python -u long_train.py truck 5500 "$v" >"$dir/$v-train.log" 2>&1 &
        a[$v]=$!
    fi
done
for v in repeat repeat_mass;do
    if [[ -n "${a[$v]:-}" ]];then wait "${a[$v]}";fi
    python -u long_contacts.py "$v" truck 1500 5500
    for i in 1500 5500;do
        if ! test -s "$out/metrics/long_${v}_truck_${i}.csv";then
            python -u long_probe.py truck "$i" "$v"
        fi
    done
done
