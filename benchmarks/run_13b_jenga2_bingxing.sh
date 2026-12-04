#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
prefix_len=${1:?Pass the prefix length in tokens}
out=${2:?Pass the output directory for this comparison}
rank=${3:-64}
[[ $rank =~ ^(8|16|32|64)$ ]] || { echo "Pass 8, 16, 32 or 64 as the optional LoRA rank" >&2; exit 1; }
py=/home/qlh/miniconda3/envs/slora/bin/python
trace="$PWD/benchmarks/results/lmsys_maf_topn_13b_p${prefix_len}_r2_t30_seed42/n128/trace.json"
[[ -s $trace ]] || { printf 'Missing frozen workload: %s\n' "$trace" >&2; exit 1; }
gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
[[ $gpu_uuid == GPU-* ]] || { echo "Cannot identify physical GPU 0" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SLORA_STREAMED_IO_NVTX=0

common=(
    --model-dir /data/hub/Llama-13b --dummy-adapters
    --adapter-base "dummy-lora-13b-rank-$rank" --num-adapters 128
    --reconstruction-rank "$rank"
    --prefix-len "$prefix_len" --num-token 65000 --scheduler online
    --workload-trace "$trace" --adapter-profile maf --maf-mapping top-n --data-seed 42
    --generation-mode trace --request-rates 2 --cv 1 --duration 30
    --warmup 0 --steady-end 30 --seeds 42 --model-seed 42
    --preflight-requests 2 --send-full-prompt --request-timeout 7200 --drain-timeout 7200
)

"$py" -u benchmarks/lowra_saturation_exp.py "${common[@]}" \
    --mode minikv-full_reconstruct --full-reconstruct-layout v1cache-jenga2 \
    --port 19861 --nccl-port 39861 --internal-port-start 49861 \
    --output-dir "$out/v1cache-jenga2"

"$py" -u benchmarks/lowra_saturation_exp.py "${common[@]}" \
    --mode layer_serial_bingxing \
    --port 19862 --nccl-port 39862 --internal-port-start 49871 \
    --output-dir "$out/layer_serial_bingxing"
