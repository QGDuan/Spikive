#!/bin/bash
export V20="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$V20/../gsn-v19/code/env.sh"
export F=/dev/shm/gsn20 PYTHONPATH="$V20/code:$PYTHONPATH"
mkdir -p "$F"/{tmp,record,fit,dev/out} "$V20"/{models,metrics/fits,metrics/proof,logs}
cd "$V20"
