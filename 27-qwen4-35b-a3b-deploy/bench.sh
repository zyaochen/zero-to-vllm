#!/usr/bin/env bash
# VLLM-27：Qwen4-35B-A3B 真机压测（仅请求已启动服务，不负责起服）。
# 用法：
#   bash bench.sh smoke                  # 算术（reasoning_effort="none"）+ qwen4 工具调用
#   bash bench.sh decode                 # 输入 8192 / 输出 1024，并发 1 4 8 16
#   bash bench.sh long                   # 单并发长上下文阶梯（32K / 128K / 262K）
#   bash bench.sh mtp-snapshot > m1.txt  # 采集 /metrics MTP 计数器
#   bash bench.sh mtp m1.txt m2.txt      # 计算接受率
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen4-35B-A3B-FP8}
TOKENIZER=${TOKENIZER:-Qwen/Qwen4-35B-A3B}
PORT=${PORT:-8000}
OUT=${OUT:-results}
URL=${URL:-http://127.0.0.1:$PORT}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"

bench() {
  local tag=$1 inlen=$2 outlen=$3 conc=$4
  local num=${NUM:-${5:-$(( conc * 4 > 10 ? conc * 4 : 10 ))}}
  echo "== in=$inlen out=$outlen conc=$conc num=$num"
  vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --base-url "$URL" --model "$MODEL" --tokenizer "$TOKENIZER" \
    --dataset-name random --random-input-len "$inlen" --random-output-len "$outlen" --random-range-ratio 0 \
    --num-prompts "$num" --max-concurrency "$conc" --request-rate inf --seed 42 --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --extra-body '{"reasoning_effort":"none","temperature":0.7,"top_p":0.8}' \
    --save-result --result-dir "$OUT" --result-filename "bench_${tag}.json" 2>&1 | tee "$OUT/bench_${tag}.log"
}

case "${1:-}" in
  smoke)
    # vLLM 关思考使用 reasoning_effort="none"（不是 "off"）
    curl -fsS "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "{
      \"model\": \"$MODEL\",
      \"messages\": [{\"role\":\"user\",\"content\":\"17*19 等于几？只回数字\"}],
      \"reasoning_effort\": \"none\", \"temperature\": 0
    }" | python3 "$HERE/bench_checks.py" arithmetic
    curl -fsS "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "{
      \"model\": \"$MODEL\",
      \"messages\": [{\"role\":\"user\",\"content\":\"调用工具查询北京今天的天气\"}],
      \"tools\": [{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",
        \"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],
      \"reasoning_effort\": \"none\", \"temperature\": 0
    }" | python3 "$HERE/bench_checks.py" tool
    ;;
  decode)
    for c in ${CONC:-"1 4 8 16"}; do bench "decode_c$c" 8192 1024 "$c"; done ;;
  long)
    for budget in ${LENS:-"32768 131072 262144"}; do
      bench "long_b$budget" "$(( budget - 512 ))" 256 1 4
    done ;;
  mtp-snapshot)
    curl -fsS "$URL/metrics" | grep -E 'spec_decode_num_(accepted|draft)_tokens_total' ;;
  mtp)
    [[ $# -ge 3 ]] || { echo '用法：bash bench.sh mtp BEFORE AFTER' >&2; exit 2; }
    python3 "$HERE/bench_checks.py" mtp "$2" "$3" ;;
  *)
    echo '用法：bash bench.sh {smoke|decode|long|mtp-snapshot|mtp BEFORE AFTER}' >&2
    exit 2 ;;
esac
