#!/usr/bin/env bash
# The original 7B pair/suite and individual LMSYS/MAF streamed replays.
set -euo pipefail
cd "$(dirname "$0")/.."

action=${1:?usage: bash benchmarks/run_streamed_io_7b.sh suite|pair|prepare|streamed|io|v1cache|v1cache-resident|pingpong-pair|pingpong-io|cpu-baseline|cpu-zero|toppings|toppings-one|v1cache-jenga|v1cache-jenga1|v1cache-jenga2|toppings-jenga|jenga-compare RUN_DIR [N RANK [MODEL_SIZE GPU SECONDS]]}
root=${2:?supply a run directory}
py=${PYTHON_BIN:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$root"
root=$(cd "$root" && pwd)
if [[ "$action" == v1cache-resident ]]; then
    for size in 7b 13b; do
        for rank in 16 32 64; do
            echo "$size, rank $rank, 3 req/s for 200 s: GPU 0 v1cache, GPU 1 resident"
            WORKLOAD_TRACE_DIR="${WORKLOAD_TRACE_DIR:+$WORKLOAD_TRACE_DIR/$size}" \
                bash benchmarks/run_streamed_io_7b.sh v1cache-resident-pair "$root/$size" 128 "$rank" "$size" 0 200
        done
    done
    exit 0
fi
if [[ "$action" == suite ]]; then
    for n in 128 256; do
        for r in 16 32 64; do
            echo "7B, N=$n, rank=$r: GPU 0 resident, GPU 1 streamed"
            bash benchmarks/run_streamed_io_7b.sh pair "$root" "$n" "$r"
        done
    done
    exit 0
fi

source benchmarks/llama_memory_budget.sh
adapters=${3:-128}
card=${6:-1}
default_size=7b
default_rank=16
default_duration=200
if [[ "$action" == v1cache ]]; then default_duration=80; fi
case "$action" in
    pingpong-pair|pingpong-io|cpu-baseline)
        default_size=13b
        default_rank=64
        default_duration=60
        ;;
    v1cache-jenga1|v1cache-jenga2)
        default_size=13b
        default_rank=128
        default_duration=60
        card=${6:-0}
        ;;
    cpu-zero|toppings|toppings-one)
        default_size=13b
        default_rank=64
        default_duration=120
        card=${6:-0}
        ;;
    jenga-compare|v1cache-jenga|toppings-jenga)
        adapters=${3:-256}
        default_size=13b
        default_rank=64
        default_duration=250
        if [[ "$action" == v1cache-jenga ]]; then card=${6:-0}; fi
        ;;
esac
size=${5:-$default_size}
rank=${4:-$default_rank}
duration=${7:-$default_duration}
case "$size" in 7b|13b) ;; *) echo "Model must be 7b or 13b" >&2; exit 2;; esac
[[ $card =~ ^(0|[1-9][0-9]*)$ && $duration =~ ^[1-9][0-9]*$ ]] || {
    echo "Expected a physical GPU index and a positive duration in seconds" >&2
    exit 2
}
llama_memory_budget "$size"
model="/data/hub/Llama-$size"
case "$adapters" in 128|256) ;; *) echo "N must be 128 or 256" >&2; exit 2;; esac
case "$rank:$action" in
    8:v1cache-jenga2|16:*|32:*|64:*|128:*) ;;
    *) echo "Rank must be 16, 32, 64 or 128 (v1cache-jenga2 also supports 8)" >&2; exit 2;;
esac
prefix=10000
rate=5
resident_card=0
resident_layout=resident
streamed_card=1
streamed_dir=streamed
streamed_layout=${SLORA_STREAMED_LAYOUT:-streamed}
replay_timeouts=()
if [[ "$action" == jenga-compare || "$action" == *-jenga || "$action" == v1cache-jenga[12] || "$action" == cpu-baseline ]]; then
    rate=4
    replay_timeouts=(--request-timeout 7200 --drain-timeout 7200)
elif [[ "$action" == cpu-zero || "$action" == toppings || "$action" == toppings-one ]]; then
    rate=3
    replay_timeouts=(--request-timeout 7200 --drain-timeout 7200)
elif [[ "$action" == pingpong-pair || "$action" == pingpong-io ]]; then
    rate=4
    resident_card=1
    streamed_card=0
    resident_layout=resident-pingpong
    streamed_layout=${SLORA_STREAMED_LAYOUT:-v1cache-pingpong}
    replay_timeouts=(--request-timeout 7200 --drain-timeout 7200)
    if [[ "$action" == pingpong-pair ]]; then
        streamed_layout=v1cache-pingpong
        streamed_dir=$streamed_layout
        export SLORA_STREAMED_IO_NVTX=0
    elif [[ "$streamed_layout" != resident-pingpong && "$streamed_layout" != v1cache-pingpong ]]; then
        echo "pingpong-io requires resident-pingpong or v1cache-pingpong" >&2
        exit 2
    fi
elif [[ "$action" == v1cache-resident-pair ]]; then
    rate=3
    resident_card=1
    streamed_card=0
    streamed_layout=v1cache
    streamed_dir=v1cache
    export SLORA_STREAMED_IO_NVTX=0
    # Allow the 13B resident queue to drain after the sending window.
    replay_timeouts=(--request-timeout 7200 --drain-timeout 7200)
fi
point="rate${rate}_seed42.json"
trace_dir=${WORKLOAD_TRACE_DIR:-"$PWD/benchmarks/results/lmsys_maf_topn_${size}_p${prefix}_r${rate}_t${duration}_seed42"}
trace="$trace_dir/n$adapters/trace.json"
output="$root/n${adapters}_r${rank}"
reference_point="$output/streamed/$point"
if [[ "$action" == pingpong-io ]]; then
    reference_point="$output/$streamed_layout/$point"
    output="$output/${streamed_layout}-io"
fi
case "$streamed_layout" in
    streamed|v1cache|v1cache-contiguous|resident-pingpong|v1cache-pingpong) ;;
    *) echo "Unknown SLORA_STREAMED_LAYOUT: $streamed_layout" >&2; exit 2 ;;
esac

prepare_trace() {
    if [[ ! -f "$trace" ]]; then
        "${SLORA_TRACE_PYTHON:-$py}" -u benchmarks/prepare_lmsys_maf_trace.py \
            --dataset /data/hub/LMSYS-33K --tokenizer "$model" --adapter-profile maf \
            --maf-file /data/hub/MAF/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz \
            --maf-member invocations_per_function_md.anon.d01.csv --maf-mapping top-n \
            --num-adapters "$adapters" --prefix-len "$prefix" --request-rate "$rate" \
            --duration "$duration" --seed 42 --data-seed 42 --output "$trace"
    fi
}

run_layout() {
    local gpu=$1 layout=$2 dir=$3
    shift 3
    local uuid
    local -a reconstruction=()
    if [[ $layout == v1cache-jenga2 && $rank =~ ^(8|16|32)$ ]]; then
        reconstruction=(--reconstruction-rank "$rank")
    fi
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    [[ "$uuid" == GPU-* ]] || { echo "Cannot identify physical GPU $gpu." >&2; return 1; }
    CUDA_VISIBLE_DEVICES="$uuid" "$@" "$py" -u benchmarks/lowra_saturation_exp.py \
        --mode minikv-full_reconstruct --full-reconstruct-layout "$layout" "${reconstruction[@]}" \
        --model-dir "$model" --dummy-adapters --adapter-base "dummy-lora-$size-rank-$rank" \
        --num-adapters "$adapters" --prefix-len "$prefix" --num-token "$LLAMA_POOL_TOKENS" \
        --workload-trace "$trace" --adapter-profile maf --maf-mapping top-n --data-seed 42 \
        --generation-mode trace --request-rates "$rate" --duration "$duration" --cv 1 \
        --warmup 0 --steady-end "$duration" --seeds 42 --model-seed 42 \
        --preflight-requests 2 --send-full-prompt "${replay_timeouts[@]}" \
        --output-dir "$output/$dir" --port "$((19846 + gpu))" --nccl-port "$((39846 + gpu))" \
        --internal-port-start "$((49846 + gpu * 8))"
}

case "$action" in
    jenga-compare)
        # Freeze the trace before either GPU opens it. Each layout gets a fresh server.
        prepare_trace
        mkdir -p "$output"
        run_queue() {
            local gpu=$1 layout failed=0
            shift
            for layout in "$@"; do
                echo "GPU $gpu starting $layout: $output/$layout.log"
                if (set -C; run_layout "$gpu" "$layout" "$layout" > "$output/$layout.log" 2>&1); then
                    echo "GPU $gpu finished $layout"
                else
                    echo "GPU $gpu failed $layout. See $output/$layout.log" >&2
                    failed=1
                fi
            done
            return "$failed"
        }
        run_queue 0 v1cache-jenga cpu-baseline &
        gpu0_pid=$!
        run_queue 1 toppings-jenga &
        gpu1_pid=$!
        status=0
        wait "$gpu0_pid" || status=1
        wait "$gpu1_pid" || status=1
        exit "$status"
        ;;
    cpu-baseline|cpu-zero|toppings|toppings-one|v1cache-jenga|v1cache-jenga1|v1cache-jenga2|toppings-jenga)
        prepare_trace
        run_layout "$card" "$action" "$action"
        ;;
    prepare)
        prepare_trace
        echo "$trace"
        ;;
    streamed)
        prepare_trace
        run_layout "$card" "$streamed_layout" streamed
        ;;
    v1cache)
        variants=(streamed v1cache-contiguous v1cache)
        for variant in "${variants[@]}"; do
            dir="$root/$variant/n${adapters}_r${rank}"
            mkdir -p "$dir"
            echo "GPU $card, $size, rank $rank, $variant: $dir/io.log"
            (set -C; SLORA_STREAMED_KV_B_FIRST=1 SLORA_STREAMED_LAYOUT="$variant" \
                bash benchmarks/run_streamed_io_7b.sh io "$root/$variant" "$adapters" "$rank" "$size" "$card" \
                    "$duration" > "$dir/io.log" 2>&1) || {
                echo "Failed: $variant. See $dir/io.log." >&2
                exit 1
            }
        done
        "$py" - "$root" "n${adapters}_r${rank}" "$point" "${variants[@]}" <<'PY' | tee "$root/n${adapters}_r${rank}_comparison.txt"
import json, sys
from pathlib import Path

def number(value):
    return "-" if value is None else f"{value:.2f}"

root, group, point_name, *variants = sys.argv[1:]
hashes = set()
print("layout              reqs     contig/alloc    other_DMA  DMA/cold_LoRA  KiB/copy  GB/s  K-to-RoPE%   next_ready   TTFT_mean/p95_s")
for variant in variants:
    directory = Path(root) / variant / group
    point = json.loads((directory / "streamed_profile" / point_name).read_text())
    report = json.loads((directory / "io_overlap.json").read_text())
    hashes.add(point["trace_sha256"])
    result = point["result"]
    if (report["full_reconstruct_layout"] != variant or not point["streamed_kv_b_first"]
            or result["completed_requests"] != result["total_requests"]
            or report["trace_sha256"] != point["trace_sha256"] or len(hashes) != 1):
        raise SystemExit(f"Inconsistent replay for {variant}")
    a = report.get("adapter_allocations")
    allocation = f"{a['contiguous']}/{a['contiguous'] + a['fragmented']}" if a else "-"
    w = report["overlap"]["prefix_build"]["query_weights"]
    rounds = report["remaining_weight_rounds"]
    p = report["next_layer_inputs"]
    print(f"{variant:19} {result['completed_requests']:4}/{result['total_requests']:<4} {allocation:>12} "
          f"{w['copies']:12} {number(rounds['copies_per_cold_adapter']):>13} {number(w['mean_copy_KiB']):>9} "
          f"{number(rounds['effective_GB_per_s']):>5} "
          f"{number(w['layer_window_covered_pct']):>10}   {p['ready_by_current_rope']}/{p['prefetches']} "
          f"  {result['ttft_mean']:.1f}/{result['ttft_p95']:.1f}")
PY
        ;;
    pair|v1cache-resident-pair|pingpong-pair)
        mkdir -p "$output"
        if [[ -e "$output/$resident_layout.log" || -e "$output/$streamed_dir.log" ]]; then
            echo "A pair already used $output. Choose a new run directory." >&2
            exit 1
        fi
        prepare_trace
        echo "GPU $resident_card $resident_layout, GPU $streamed_card $streamed_layout; $size N=$adapters rank=$rank, $rate req/s for $duration s"
        run_layout "$resident_card" "$resident_layout" "$resident_layout" > "$output/$resident_layout.log" 2>&1 &
        first=$!
        run_layout "$streamed_card" "$streamed_layout" "$streamed_dir" > "$output/$streamed_dir.log" 2>&1 &
        second=$!
        status=0
        wait "$first" || status=$?
        wait "$second" || status=$?
        if ((status)); then
            echo "Replay failed. See $output/$resident_layout.log and $output/$streamed_dir.log." >&2
            exit "$status"
        fi
        "$py" - "$output" "$point" "$streamed_dir" "$streamed_layout" "$resident_layout" "$rank" "$LLAMA_LAYERS" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
hashes = []
for directory, layout in ((sys.argv[5], sys.argv[5]), (sys.argv[3], sys.argv[4])):
    point = json.loads((root / directory / sys.argv[2]).read_text())
    result = point["result"]
    if (point["full_reconstruct_layout"] != layout or not result["valid"]
            or result["completed_requests"] != result["total_requests"] or point["reset"]["status"] != "confirmed"):
        raise SystemExit(f"Invalid or undrained replay: {layout}")
    hashes.append(point["trace_sha256"])
    if layout.endswith("-pingpong"):
        runtime = point["runtime"]
        rank, layers = map(int, sys.argv[6:8])
        restored = 4 * rank * runtime["prefix_cache_stats"]["prefix_reconstruct_tokens"]
        if (not point["streamed_kv_b_first"] or runtime["streamed_mini_restore_h2d_bytes"] != restored
                or runtime["streamed_mini_h2d_bytes"] != layers * restored):
            raise SystemExit(f"Inconsistent MiniKV upload or layer-0 restore for {layout}")
        print(f"{layout}: {runtime['static_token_equivalent']} static slot equivalents, "
              f"{runtime['persistent_total_slots']} dynamic slots, {restored / 1e6:.2f} MB layer-0 restores")
    print(f"{layout}: {result['completed_requests']}/{result['total_requests']} completed, "
          f"{result['completed_req_per_s_total']:.3f} req/s, {result['output_tokens_per_s_total']:.2f} output tok/s, "
          f"mean TTFT {result['ttft_mean']:.3f}s, "
          f"TTFT p50 {result['ttft_p50']:.4f}s, p95 {result['ttft_p95']:.4f}s")
if hashes[0] != hashes[1]:
    raise SystemExit("The two layouts received different traces")
print("Shared request trace:", hashes[0])
PY
        ;;
    io|pingpong-io)
        mkdir -p "$output"
        prepare_trace
        nsys_tmp=$(mktemp -d /tmp/oreo-nsys.XXXXXXXX)
        export TMPDIR="$nsys_tmp"
        trap 'rm -rf -- "$nsys_tmp"' EXIT
        SLORA_STREAMED_IO_NVTX=1 run_layout "$card" "$streamed_layout" streamed_profile \
            nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-event-trace=false \
            --session-new="oreo-gpu${card}-r${rank}-$$" \
            --capture-range=cudaProfilerApi --capture-range-end=stop \
            --flush-on-cudaprofilerstop=true --output="$output/streamed_io"
        nsys export --type=sqlite --output="$output/streamed_io.sqlite" "$output/streamed_io.nsys-rep"
        reference=()
        if [[ -f "$reference_point" ]]; then
            reference=(--reference "$reference_point")
        fi
        "$py" try/analyze_streamed_io.py "$output/streamed_io.sqlite" \
            "$output/streamed_profile/$point" "${reference[@]}" --output "$output/io_overlap.json"
        ;;
    *)
        echo "Unknown action: $action" >&2
        exit 2
        ;;
esac
