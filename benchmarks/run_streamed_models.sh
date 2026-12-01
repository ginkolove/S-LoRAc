#!/usr/bin/env bash
# Run each model's ranks sequentially on its physical GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# != 4 || ( $1 != serve && $1 != io ) ]]; then
    echo "usage: bash benchmarks/run_streamed_models.sh serve|io RUN_DIR GPU_7B GPU_13B" >&2
    echo "   or: bash benchmarks/run_streamed_models.sh serve|io RUN_DIR MODEL GPU  (MODEL is 7b or 13b)" >&2
    exit 2
fi
mode=$1
root=$2
case "$3" in
    7b|13b)
        models=("$3")
        gpus=("$4")
        ;;
    *)
        if [[ $3 == "$4" ]]; then
            echo "7B and 13B need distinct physical GPU indices." >&2
            exit 2
        fi
        models=(7b 13b)
        gpus=("$3" "$4")
        ;;
esac
for gpu in "${gpus[@]}"; do
    if ! [[ $gpu =~ ^(0|[1-9][0-9]*)$ ]] ||
       ! uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) || [[ $uuid != GPU-* ]]; then
        echo "Physical GPU '$gpu' is unavailable. Check nvidia-smi -L." >&2
        exit 2
    fi
done

action=streamed
if [[ $mode == io ]]; then
    command -v nsys >/dev/null || { echo "io mode requires nsys on PATH." >&2; exit 2; }
    action=io
fi
mkdir -p "$root"
root=$(cd "$root" && pwd)

run_model() {
    local size=$1 gpu=$2 rank dir log
    if [[ -n ${WORKLOAD_TRACE_DIR:-} ]]; then
        export WORKLOAD_TRACE_DIR="$WORKLOAD_TRACE_DIR/$size"
    fi
    for rank in 16 32 64; do
        dir="$root/$size/n128_r$rank"
        log="$dir/$mode.log"
        mkdir -p "$dir"
        echo "GPU $gpu, $size, rank $rank, $mode: $log"
        # Keep previous per-point logs if the same command is started twice.
        (set -C; bash benchmarks/run_streamed_io_7b.sh "$action" "$root/$size" 128 "$rank" "$size" "$gpu" 80 > "$log" 2>&1) || {
            echo "Failed: GPU $gpu, $size, rank $rank. See $log." >&2
            return 1
        }
    done
}

pids=()
for i in "${!models[@]}"; do
    run_model "${models[i]}" "${gpus[i]}" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=$?
done
exit "$status"
