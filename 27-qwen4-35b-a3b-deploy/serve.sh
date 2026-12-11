#!/usr/bin/env bash
# VLLM-27 实战：Qwen4-35B-A3B 按卡起服务（需 vLLM >= 0.36.0 nightly 或 vllm/vllm-openai:qwen4）
# 用法：
#   bash serve.sh h100-fp8       # 1×H100 FP8，NVFP4 KV + FP8 Indexer + MTP k=3
#   bash serve.sh h200-fp8       # 1×H200 FP8，可放满 1M 上下文
#   bash serve.sh h200-bf16      # 1×H200 BF16，GPU 权重 72.7 GB + 主机 n-gram 41 GB
#   bash serve.sh pro6000-fp8    # 1×RTX PRO 6000 96G FP8
#   bash serve.sh b200-fp8       # 1×B200 / B300 FP8
#   bash serve.sh dgxspark-fp8   # 1×DGX Spark GB10（统一内存 gmu 0.75，需 nightly 镜像）
#   bash serve.sh text-only      # H200 FP8 加 --language-model-only 跳过视觉塔
#   bash serve.sh no-mtp         # H200 FP8 关掉 MTP 做对照
#   bash serve.sh sgl            # 只打印 SGLang 对照命令，不启动
#   bash serve.sh plan <tier>    # 不起服务，只打 deploy_planner 显存账
set -euo pipefail

export VLLM_USE_RUST_FRONTEND=${VLLM_USE_RUST_FRONTEND:-1}
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}

PORT=${PORT:-8000}
OUT=${OUT:-results}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"

COMMON=(--trust-remote-code --enable-prefix-caching --tensor-parallel-size 1
        --max-model-len auto --disable-flashinfer-autotune
        --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8
        --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
        --host 127.0.0.1 --port "$PORT")

MTP3=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}')

serve() {
  local tag=$1 model=$2; shift 2
  echo "== vllm serve ${MODEL:-$model} $* -> $OUT/$tag.log"
  vllm serve "${MODEL:-$model}" "$@" 2>&1 | tee "$OUT/$tag.log"
}

plan_for() {
  case "$1" in
    h100-fp8)     python3 "$HERE/deploy_planner.py" --scenario mem --gpu h100 --fmt fp8 ;;
    h200-fp8)     python3 "$HERE/deploy_planner.py" --scenario mem --gpu h200 --fmt fp8 ;;
    h200-bf16)    python3 "$HERE/deploy_planner.py" --scenario mem --gpu h200 --fmt bf16 ;;
    pro6000-fp8)  python3 "$HERE/deploy_planner.py" --scenario mem --gpu rtxpro6000 --fmt fp8 ;;
    b200-fp8)     python3 "$HERE/deploy_planner.py" --scenario mem --gpu b200 --fmt fp8 ;;
    dgxspark-fp8) python3 "$HERE/deploy_planner.py" --scenario mem --gpu dgxspark --fmt fp8 --gmu 0.75 ;;
    *) echo "未知档位：$1" >&2; exit 2 ;;
  esac
}

case "${1:-}" in
  plan)         plan_for "${2:?用法：bash serve.sh plan <档位>}" ;;
  h100-fp8)     serve h100-fp8 Qwen/Qwen4-35B-A3B-FP8 "${COMMON[@]}" "${MTP3[@]}" ;;
  h200-fp8)     serve h200-fp8 Qwen/Qwen4-35B-A3B-FP8 "${COMMON[@]}" "${MTP3[@]}" ;;
  h200-bf16)    serve h200-bf16 Qwen/Qwen4-35B-A3B "${COMMON[@]}" "${MTP3[@]}" ;;
  pro6000-fp8)  serve pro6000-fp8 Qwen/Qwen4-35B-A3B-FP8 "${COMMON[@]}" "${MTP3[@]}" ;;
  b200-fp8)     serve b200-fp8 Qwen/Qwen4-35B-A3B-FP8 "${COMMON[@]}" "${MTP3[@]}" ;;
  dgxspark-fp8) serve dgxspark-fp8 Qwen/Qwen4-35B-A3B-FP8 "${COMMON[@]}" --gpu-memory-utilization 0.75 "${MTP3[@]}" ;;
  text-only)    serve h200-textonly Qwen/Qwen4-35B-A3B-FP8 "${COMMON[@]}" --language-model-only "${MTP3[@]}" ;;
  no-mtp)       serve h200-nomtp Qwen/Qwen4-35B-A3B-FP8 "${COMMON[@]}" ;;
  sgl)          python3 "$HERE/commands.py" --profile h200-fp8 --engine sglang ;;
  *)            grep -E '^#   bash serve.sh' "$0" | sed 's/^#   //'; exit 2 ;;
esac
