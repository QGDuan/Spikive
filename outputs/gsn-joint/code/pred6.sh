set -eu
source "$(dirname "$0")/env6.sh"
cd "$d"
python -u code/predict6.py truck bonsai scan97 scan24 >logs/pa.log 2>&1 & r=$!
python -u code/predict6.py horse garden room lounge >logs/pb.log 2>&1
wait $r
python -u code/eval6.py score all "$s/pred" >logs/score.log 2>&1
