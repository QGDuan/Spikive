# Source in the original research checkout where the other FHGS toolkits are present.
_adapt="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$_adapt/../gsn-rbf-pulse/code/study_env.sh"
export a="$_adapt" w="$study_root/work/interactive/adaptive"
export PYTHONPATH="$a/code:$PYTHONPATH"
unset _adapt
