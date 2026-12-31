#!/usr/bin/env bash
# Independently validate private 1k records from disk, with all accelerators hidden.
set -euo pipefail
umask 077
tag=${1:-}
method=${2:-}
[[ $# -eq 2 && "$tag" =~ ^(ouro|inkling)-(crg|trace)$ ]] || exit 64
[[ "$method" =~ ^(mixed|plain|inflora|repeat)$ ]] || exit 64
[[ "$method" != plain || "$tag" == ouro-crg ]] || exit 64
WORK=$(cd "${WORK:-$HOME/looplm-scaling}" && pwd -P)
export WORK
main=$(cd "$(dirname "$0")/../.." && pwd -P)
py="$WORK/venv-${tag%-*}/bin/python"
export INF_ROOT="$WORK/reproduction-runs" REP_DATA="$WORK/source/audit/inputs"
export E1_INPUT_ROOT="$REP_DATA" LOOPLORA_OURO_SNAPSHOT="$WORK/source/ouro"
export INKLING_SNAPSHOT="$WORK/source/inkling" HF_HOME="$WORK/huggingface"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
unset PYTHONPATH
study=experiments.inflora_scaling
cd "$WORK/reproduction"
case "$method" in
    inflora)
        "$py" -B -m "$study.ledger" "$tag" --budget 1000 --final
        "$py" -B -m "$study.records" verify "$tag" --budget 1000
        "$py" -B -m "$study.diagonal.records" verify "$tag" 1000 ;;
    plain)
        "$py" -B -m "$study.plain.series" 1000 --op validate
        "$py" -B -m "$study.plain.records" verify 1000 ;;
    mixed)
        bash "$main/experiments/motivation_handoff/run.sh" audit-mixed "$tag" ;;
    repeat)
        export INF_ROOT="$WORK/repeat-runs"
        "$py" -B -m "$study.ledger" "$tag" --budget 1000 --final ;;
esac
cd "$main"
"$py" -B - "$tag" "$method" <<'PY'
import os
from pathlib import Path
from statistics import fmean
import sys
from experiments.motivation_handoff.report import compare_repeat, paired, trained, trajectory
work = Path(os.environ["WORK"])
tag, arm = sys.argv[1:]
if arm == "repeat":
    print(tag, compare_repeat(trajectory(work, tag, "inflora", True),
                              trajectory(work, tag, "inflora", "repeat")))
else:
    result, _ = paired(work, tag, arm)
    panel = trained(work, tag, arm)
    print(tag, arm, result["steps"], result["tokens"], "terminal", fmean(t[0]["score"] for t in panel.values()),
          "immediate", None if arm == "mixed" else fmean(t[1]["score"] for t in panel.values()))
PY
