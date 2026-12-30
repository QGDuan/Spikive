#!/usr/bin/env bash
# Run from outputs/gsn-v12. No development labels or historical decoder.
set -eo pipefail
source "$(dirname "$0")/env12.sh"
export SELF12_PHYSICAL="$P11_TMP" SELF12_ROOT=/dev/shm/gsn12/self12
unset MULTI12
if [[ -e "$R12/learn/linked8" || -d "$R12/stim" ]]; then
    echo "An existing run occupies $R12. Use code/replay12.sh to export its verified results." >&2
    exit 1
fi
# The physical stage reads the RGB checkpoints and unlabeled camera records only.
bash code/self12.sh physical
"$py" -Bu code/time12.py --save --jobs 3
"$py" -Bu code/spatial12.py
"$py" -Bu code/groups12.py spatial
for teacher in sam1 sam2;do
    "$py" -Bu code/own12.py "$teacher"
done
for teacher in dinov3 radio;do
    "$py" -Bu code/tokens12.py "$teacher"
done
"$py" -Bu code/detail12.py
"$py" -Bu code/groups12.py native
"$py" -Bu code/fit12.py spatial native
"$py" -Bu code/ensembles12.py
"$py" -Bu code/syn12.py assoc contrast
"$py" -Bu code/fusion12.py vote
SELF12_PHYSICAL_READY=1 bash code/self12.sh fit
# Only non-prompt encoders require extra scale scoring. SAM uses its own best response.
"$py" -Bu code/recurrent12.py dinov3 radio
"$py" -Bu code/release_fit12.py linked
export RAY12="$R12/rebuilt"
"$py" -Bu code/pack12.py linked8 odds 255
"$py" -Bu code/build12.py
echo "Regenerated assets under $RAY12. Compare against the locked build before relying on the archived measurements."
