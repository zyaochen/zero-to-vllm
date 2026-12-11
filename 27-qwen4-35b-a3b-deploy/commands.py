#!/usr/bin/env python3
"""VLLM-27：生成 Qwen4-35B-A3B 部署与压测命令；只打印，绝不启动服务。"""
import argparse
import json
import shlex

PROFILES = {
    "h100-fp8":     dict(model="Qwen/Qwen4-35B-A3B-FP8", tp=1, kv="nvfp4", gmu=None,  max_len="auto"),
    "h200-fp8":     dict(model="Qwen/Qwen4-35B-A3B-FP8", tp=1, kv="nvfp4", gmu=None,  max_len="auto"),
    "h200-bf16":    dict(model="Qwen/Qwen4-35B-A3B",     tp=1, kv="nvfp4", gmu=None,  max_len="auto"),
    "b200-fp8":     dict(model="Qwen/Qwen4-35B-A3B-FP8", tp=1, kv="nvfp4", gmu=None,  max_len="auto"),
    "b300-fp8":     dict(model="Qwen/Qwen4-35B-A3B-FP8", tp=1, kv="nvfp4", gmu=None,  max_len="auto"),
    "pro6000-fp8":  dict(model="Qwen/Qwen4-35B-A3B-FP8", tp=1, kv="nvfp4", gmu=None,  max_len="auto"),
    "dgxspark-fp8": dict(model="Qwen/Qwen4-35B-A3B-FP8", tp=1, kv="nvfp4", gmu=0.75,  max_len="auto"),
}


def command(profile, engine="vllm", mtp=3, text_only=False):
    cfg = PROFILES[profile]
    if mtp < 0:
        raise ValueError("草稿数不能为负数")
    if engine == "sglang":
        cmd = [
            "sglang", "serve", "--model-path", cfg["model"],
            "--trust-remote-code", "--tp", str(cfg["tp"]),
            "--qsa-indexer-dtype", "fp8_e4m3",
            "--linear-attn-prefill-backend", "flashinfer",
            "--linear-attn-decode-backend", "flashinfer",
            "--mamba-ssm-dtype", "bfloat16",
            "--reasoning-parser", "auto", "--tool-call-parser", "auto",
            "--host", "0.0.0.0", "--port", "30000",
        ]
        if mtp:
            cmd += [
                "--speculative-algorithm", "NEXTN",
                "--speculative-num-steps", str(mtp),
                "--speculative-eagle-topk", "1",
                "--speculative-num-draft-tokens", str(mtp + 1),
            ]
        return cmd

    cmd = [
        "vllm", "serve", cfg["model"],
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--tensor-parallel-size", str(cfg["tp"]),
        "--max-model-len", str(cfg["max_len"]),
        "--disable-flashinfer-autotune",
        "--kv-cache-dtype", cfg["kv"],
        "--attention-config.indexer_kv_dtype", "fp8",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4",
    ]
    if cfg["gmu"] is not None:
        cmd += ["--gpu-memory-utilization", str(cfg["gmu"])]
    if text_only:
        cmd.append("--language-model-only")
    if mtp:
        spec = {
            "method": "mtp",
            "num_speculative_tokens": mtp,
            "index_share_for_mtp_iteration": True,
        }
        cmd += ["--speculative-config", json.dumps(spec, separators=(",", ":"))]
    return cmd


def bench(base_url, model, input_len=8192, output_len=1024, concurrency=1, prompts=10, rate="inf"):
    if min(input_len, output_len, concurrency, prompts) <= 0:
        raise ValueError("长度、并发、请求数必须为正数")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("base-url 必须是 HTTP(S) 地址")
    return [
        "vllm", "bench", "serve", "--backend", "openai-chat",
        "--base-url", base_url.rstrip("/"), "--endpoint", "/v1/chat/completions",
        "--model", model, "--tokenizer", "Qwen/Qwen4-35B-A3B",
        "--dataset-name", "random",
        "--random-input-len", str(input_len), "--random-output-len", str(output_len),
        "--num-prompts", str(prompts), "--max-concurrency", str(concurrency),
        "--request-rate", str(rate), "--seed", "42",
        "--save-result", "--result-dir", "results",
        "--result-filename", f"bench-i{input_len}-o{output_len}-c{concurrency}.json",
        "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,95,99",
        "--extra-body", json.dumps({"reasoning_effort": "none", "temperature": 0.7, "top_p": 0.8}),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="h200-fp8")
    ap.add_argument("--engine", choices=["vllm", "sglang"], default="vllm")
    ap.add_argument("--mtp", type=int, default=3, help="草稿 token 数；0 表示关闭")
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--input-len", type=int, default=8192)
    ap.add_argument("--output-len", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--prompts", type=int, default=10)
    a = ap.parse_args()
    cmd = bench(a.base_url, a.model, a.input_len, a.output_len, a.concurrency, a.prompts) if a.bench \
        else command(a.profile, a.engine, a.mtp, a.text_only)
    print("# 仅生成命令；需要 vLLM >= 0.36.0 nightly 或 vllm/vllm-openai:qwen4，建议设 VLLM_USE_RUST_FRONTEND=1")
    print(shlex.join(cmd))


if __name__ == "__main__":
    main()
