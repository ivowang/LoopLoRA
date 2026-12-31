#!/usr/bin/env bash
# Generate schedule, tables, pages and figures in a temporary export. No GPU, no network.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
WORK=$(cd "${WORK:-$HOME/looplm-scaling}" && pwd -P)
tmp=$(mktemp -d "$WORK/report.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/export"
git archive b861352f560c14cd3a9341646d3663e24578ef7e | tar -x -C "$tmp/export"
py="$WORK/venv-ouro/bin/python"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
export INF_ROOT="$tmp/schedule" MPLCONFIGDIR="$tmp/mpl"
export REP_DATA="$WORK/source/audit/inputs" E1_INPUT_ROOT="$WORK/source/audit/inputs"
export LOOPLORA_OURO_SNAPSHOT="$WORK/source/ouro" INKLING_SNAPSHOT="$WORK/source/inkling"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
study=experiments.inflora_scaling
(
    cd "$tmp/export"
    for module in protocol prefix workload extra.schedule scope; do
        "$py" -B -m "$study.$module"
    done
    "$py" -B -m "$study.trace_formats" --final
    "$py" -B -m "$study.report" --final
    "$py" -B -m "$study.study_tables" --check
    export PYTHONPATH="$WORK/plot-fonts:$WORK/plot311"
    "$py" -B -c 'import matplotlib, fontTools; print("Plots", matplotlib.__version__, fontTools.__version__)'
    for tag in ouro-crg ouro-trace inkling-crg inkling-trace; do
        "$py" -B -m "$study.figure" "$tag"
    done
)
"$py" -B -m experiments.motivation_handoff.archive --check --reference "$tmp/export"
