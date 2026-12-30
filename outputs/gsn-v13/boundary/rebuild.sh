#!/usr/bin/env bash
# Rebuild the 4 x 8 fields offline from V12 frozen inputs and this directory.
set -euo pipefail
source "$(dirname "$0")/env.sh"
if (( $# == 0 )); then
    set -- gentle compact halfway renew
fi
first=(); second=(); third=(); area=(); needTransport=false
for name in "$@"; do
    case "$name" in
        joint|stable|flow|vote) first+=("$name");;
        cutarea|coupled|island|restore|lamina) area+=("$name");;
        areaflow|standoff|peakarea) area+=("$name"); needTransport=true;;
        balanced|aperture|credible|bridge|gentle) second+=("$name");;
        renew|compact|halfway) third+=("$name");;
        walk|witness|cohort|piece|alliance|accord|scaleup)
            third+=("$name"); needTransport=true;;
        *) echo "Unknown candidate $name" >&2;exit 2;;
    esac
done
if (( ${#third[@]} )) && [[ " ${second[*]} " != *" gentle "* ]]; then second+=(gentle); fi
node graph.cjs
if (( ${#first[@]} )); then "$py" -Bu return13.py "${first[@]}"; fi
if (( ${#second[@]} )); then "$py" -Bu repel13.py "${second[@]}"; fi
if "$needTransport"; then bash compile.sh; "$py" -Bu transport.py; fi
if (( ${#third[@]} )); then "$py" -Bu walkfit.py "${third[@]}"; fi
if (( ${#area[@]} )); then "$py" -Bu area13.py "${area[@]}"; fi
