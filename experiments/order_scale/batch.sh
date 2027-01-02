#!/bin/bash
# A foreground run over a fixed, explicit list. One CUDA device per invocation.
set -euo pipefail
source experiments/order_scale/env.sh
device=$1
shift
test "$#" -gt 0
exec 9>"$OS_ROOT/cache/gpu-$device.lock"
flock -n 9
order_scale_device "$device"
for experiment in "$@"; do
    [[ "$experiment" =~ ^(211|307|401)-(sft|rl)-[A-Z0-9]+$ ]] || exit 2
    log="$OS_ROOT/logs/$experiment-$(date -u +%Y%m%dT%H%M%S).log"
    echo "begin $experiment $device $(date -u +%FT%TZ) $log"
    "$vp" -m experiments.order_scale.train "$experiment" > "$log" 2>&1
    echo "finished $experiment $device $(date -u +%FT%TZ)"
done
