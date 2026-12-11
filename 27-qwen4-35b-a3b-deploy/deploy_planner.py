#!/usr/bin/env python3
"""VLLM-27：Qwen4-35B-A3B 部署规划器，只用 Python 标准库，不联网、不需要 GPU。

模型：Qwen/Qwen4-35B-A3B（HF 2026-12-03 发布，sha c93e56b887）。
架构：35B 总参 / 3B 激活 MoE，另有 20B n-gram embedding（PLE）与 2B 口径 MTP（独立张量 0.86B）；
40 层 = 10 × (3 层 Gated DeltaNet + 1 层 Qwen Sparse Attention)，256 专家 8+1 共享，
4 分支 Gated Residual（hc_count=4, hc_lowrank=256），原生 1,048,576（1M）上下文。

部署账本与 VLLM-25（Qwen3.8-27B）的三个本质变化：
  1. 原生 NVFP4 KV cache（nvfp4_kv_cache_full_dim(256)=144 B/head，相对 BF16 压缩 3.556×）
     加上 FP8 QSA indexer 压缩缓存（320 B/token），1M token 单请求仅需约 5.94 GiB。
  2. 20B n-gram 表（BF16 40.96 GB / FP8 20.48 GB）默认卸载到主机 pinned RAM（UVA 零拷贝预取），
     显存账只算 GPU 常驻权重（BF16 72.69 GB / FP8 39.68 GB），主机内存变成独立一笔硬预算。
  3. 3B 激活参数使单流 decode 带宽读写量比 27B 稠密小一个量级，单卡 H100/RTX PRO 6000/H200
     即可服务 FP8，不必像 27B 那样动辄 TP2。

场景：
  ckpt     三种 checkpoint 的总字节、GPU 常驻权重与主机 n-gram 表拆解，对账 recipe vram_minimum_gb
  state    30 层 GDN + 1 层 PLE short_conv 每序列固定状态字节（与上下文长度无关）
  kv       10 层 QSA 主 KV（BF16 / FP8 / NVFP4）+ indexer 压缩缓存，262K / 1M 单请求显存
  host     n-gram 表主机内存账（pinned / DP 共享 / 磁盘卸载）与 DGX Spark 统一内存分账
  mem      给定卡型 / 格式 / KV 精度，算 GPU 显存账、KV 池与 262K / 1M 并发估算
  fit      vLLM recipe 已验证硬件与已知实测记录对照（标明「recipe 记录」）
  rank     从 RTX 5090 到 B300 的多档配置排序，标出哪些放不下或需要主机卸载
  mtp      自带 MTP（k=3, index_share_for_mtp_iteration=true）的额外状态与计数器口径
  decode   基于 3B 激活参数读取量的单流 decode 带宽上限（估算）
  all      全部

用法：
  python3 deploy_planner.py --scenario all
  python3 deploy_planner.py --scenario mem --gpu h100 --fmt fp8 --kv-dtype nvfp4
  python3 deploy_planner.py --scenario rank
  python3 deploy_planner.py --scenario host

源码行号对应 vllm 主干 6f7845a963（2026-12-11）；recipe 指 recipes/models/Qwen/Qwen4-35B-A3B.yaml。
"""
import argparse
import math

GiB = 1024 ** 3
MiB = 1024 ** 2

# ------------------------------------------------------------------ 模型常量
# Qwen/Qwen4-35B-A3B config.json @ c93e56b887 (2026-12-11 核对)
LAYERS = 40
FULL_ATTN = 10                  # full_attention_interval=4：每 4 层 1 层 QSA
GDN_LAYERS = 30                 # 30 层 Gated DeltaNet
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
INDEXER_Q_HEADS, INDEXER_KV_HEADS, INDEXER_HEAD_DIM = 4, 1, 128
INDEXER_COMPRESS_RATIO = 4
INDEXER_BUDGET = 2048           # 512 blocks × 4 tokens/block
HIDDEN = 2048
VOCAB = 248320
NUM_EXPERTS = 256
ACTIVE_EXPERTS = 8              # + 1 shared expert
MOE_INTER = 512
SHARED_INTER = 512
HC_COUNT = 4
HC_LOWRANK = 256
MAX_POS = 1_048_576             # 原生 1M 上下文
CTX_262K = 262_144

# GDN 层：linear_num_key_heads=16, linear_num_value_heads=32, head_dim=128, conv_k=4
GDN_K_HEADS, GDN_V_HEADS, GDN_HEAD_DIM, CONV_K = 16, 32, 128, 4
GDN_CONV_DIM = GDN_HEAD_DIM * GDN_K_HEADS * 2 + GDN_HEAD_DIM * GDN_V_HEADS  # 8192
SSM_DTYPE_BYTES = 4             # mamba_ssm_dtype: float32

# PLE n-gram：ple_layer_ids=[2], ngram_size=3, heads_per_ngram=8, ple_conv_kernel_size=4
PLE_LAYER_IDS = (2,)
NGRAM_SIZE = 3
HEADS_PER_NGRAM = 8
PLE_CONV_K = 4
PLE_CONV_CHANNELS = HIDDEN * HC_COUNT                       # 8192
PLE_CONV_STATE_LEN = (PLE_CONV_K - 1) * NGRAM_SIZE          # 9

# 视觉编码器 & MTP（BF16 safetensors 实测字节）
VISUAL_BYTES = 893_142_496      # 0.832 GiB（--language-model-only 可跳过）
VISUAL_GIB = VISUAL_BYTES / GiB
MTP_BYTES_BF16 = 1_717_249_536  # 1.599 GiB（0.859B 独立张量，共享 embed/lm_head）
MTP_BYTES_FP8 = 912_139_776     # 0.849 GiB

# ------------------------------------------------------------------ checkpoint 实测字节
# 2026-12-11 从 HF safetensors header 逐张量累加核对
CKPT = {
    "bf16": dict(
        repo="Qwen/Qwen4-35B-A3B",
        label="BF16 官方原版",
        total_bytes=113_646_523_896,
        gpu_bytes=72_685_606_112,      # 72.69 GB / 67.69 GiB（含 vision + MTP）
        ngram_bytes=40_960_917_784,    # 40.96 GB / 38.15 GiB
        active_read_gb=6.1,            # 估算：~3B 激活参数 BF16（含非专家层与 9 个专家）
        recipe_min_gb=88,
        support="1 GPU ≥96 GB（H200 / B200 / B300 / RTX PRO 6000 / MI350X / M890）或 810E TP2+EP",
    ),
    "fp8": dict(
        repo="Qwen/Qwen4-35B-A3B-FP8",
        label="FP8 官方（专家/MTP/n-gram FP8，其余 BF16）",
        total_bytes=60_156_564_986,
        gpu_bytes=39_676_105_952,      # 39.68 GB / 36.95 GiB（含 vision + MTP）
        ngram_bytes=20_480_459_034,    # 20.48 GB / 19.07 GiB
        active_read_gb=4.5,            # 估算：专家 FP8 约 1.1 GB + 共享非专家层 BF16 约 3.4 GB
        recipe_min_gb=48,
        support="单卡 H100 / H200 / RTX PRO 6000 / B200 / B300 / GB200 / DGX Spark / MI350X / M890",
    ),
    "nvfp4": dict(
        repo="RadixArk/Qwen4-35B-A3B-NVFP4",
        label="NVFP4 社区（专家 NVFP4 + n-gram FP8，非 vLLM 官方 recipe 默认）",
        total_bytes=46_861_194_748,
        gpu_bytes=26_380_735_712,      # 26.38 GB / 24.57 GiB（含 vision + MTP）
        ngram_bytes=20_480_459_036,    # 20.48 GB / 19.07 GiB
        active_read_gb=4.0,            # 估算：专家 NVFP4 约 0.6 GB + 非专家层 BF16 约 3.4 GB
        recipe_min_gb=None,            # vLLM 官方 recipe 未收此变体
        support="仅 Blackwell（SM100/120）；SGLang cookbook 覆盖 RTX 5090 / PRO 6000 / DGX Spark",
    ),
}

# ------------------------------------------------------------------ 卡规格
# mem 为 torch 可见显存（GiB），unified=True 表示 CPU/GPU 共享统一内存
GPUS = {
    "rtx5090":    dict(arch="sm120", mem=31.4,   bw=1.792, link="pcie5",  unified=False, label="RTX 5090 32G"),
    "l40s":       dict(arch="sm89",  mem=44.4,   bw=0.864, link="pcie4",  unified=False, label="L40S 48G"),
    "h100":       dict(arch="sm90",  mem=79.11,  bw=3.35,  link="nvlink", unified=False, label="H100 80G"),
    "rtxpro6000": dict(arch="sm120", mem=95.0,   bw=1.792, link="pcie5",  unified=False, label="RTX PRO 6000 96G"),
    "dgxspark":   dict(arch="sm121", mem=119.0,  bw=0.273, link="uma",    unified=True,  label="DGX Spark GB10 128G(UMA)"),
    "h200":       dict(arch="sm90",  mem=140.4,  bw=4.8,   link="nvlink", unified=False, label="H200 141G"),
    "b200":       dict(arch="sm100", mem=178.35, bw=8.0,   link="nvlink", unified=False, label="B200 180G"),
    "b300":       dict(arch="sm100", mem=268.0,  bw=8.0,   link="nvlink", unified=False, label="B300 288G"),
}
AR_US = {"nvlink": 10, "pcie5": 25, "pcie4": 35, "uma": 0}

NONTORCH_GIB = 0.5
NCCL_GIB = 0.35
ACT_PER_TOKEN = 0.14 * MiB      # TP1 每 token 激活峰值估算
GRAPH_GIB = 0.90                # decode CUDA graph 参考开销估算


def nvfp4_kv_cache_full_dim(head_size: int = HEAD_DIM) -> int:
    """vLLM vllm/utils/torch_utils.py:566-568：fp4 数据 + 每 16 元素 1 字节 fp8 scale。"""
    return head_size // 2 + head_size // 16


def main_kv_bytes_per_token(kv_dtype: str = "nvfp4", tp: int = 1) -> int:
    """10 层 QSA 主 KV 每 token 每卡字节数（TP > KV_HEADS 时每卡复制 1 头）。"""
    heads = max(KV_HEADS // tp, 1)
    if kv_dtype == "nvfp4":
        per_side = nvfp4_kv_cache_full_dim(HEAD_DIM)   # 144 B/head (uint8)
    elif kv_dtype == "fp8":
        per_side = HEAD_DIM * 1                        # 256 B/head
    elif kv_dtype == "bf16":
        per_side = HEAD_DIM * 2                        # 512 B/head
    else:
        raise ValueError(f"未知 kv_dtype: {kv_dtype}")
    return 2 * FULL_ATTN * heads * per_side


def indexer_kv_bytes_per_token(indexer_dtype: str = "fp8") -> int:
    """10 层 QSA Indexer 压缩缓存每 token 均摊字节（vllm common/qsa_indexer.py:971-974）。

    indexer_kv_heads=1（MQA，TP 下每卡各持 1 头），head_dim=128，tokens_per_state=compress_ratio=4。
    """
    elem = 1 if indexer_dtype == "fp8" else 2
    return FULL_ATTN * INDEXER_KV_HEADS * INDEXER_HEAD_DIM * elem // INDEXER_COMPRESS_RATIO


def total_kv_bytes_per_token(kv_dtype: str = "nvfp4", indexer_dtype: str = "fp8", tp: int = 1) -> int:
    return main_kv_bytes_per_token(kv_dtype, tp) + indexer_kv_bytes_per_token(indexer_dtype)


def gdn_state_one_layer(tp: int = 1, spec: int = 0, dtype_bytes: int = 2) -> int:
    """单层 GDN 一条序列状态字节：conv 状态（BF16）+ 时间状态（FP32）。"""
    conv = (GDN_CONV_DIM // tp) * (CONV_K - 1 + spec) * dtype_bytes
    temporal = (GDN_V_HEADS // tp) * GDN_HEAD_DIM * GDN_HEAD_DIM * SSM_DTYPE_BYTES
    return conv + temporal


def ple_short_conv_state_bytes(dtype_bytes: int = 2) -> int:
    """PLE 前一层（layer 1）的 short_conv 状态（vllm nvidia/model.py:915-927）。"""
    return PLE_CONV_CHANNELS * PLE_CONV_STATE_LEN * dtype_bytes


def seq_fixed_state_bytes(tp: int = 1, spec: int = 0, mode: str = "align", dtype_bytes: int = 2) -> int:
    """整条序列固定状态：30 层 GDN × 页数 + 1 层 PLE short_conv。

    prefix caching 开启（recipe 默认 --enable-prefix-caching）走 align 模式：2 + spec 页；
    关闭为 none 模式：1 + spec 页。
    """
    pages = (2 + spec) if mode == "align" else (1 + spec)
    return GDN_LAYERS * gdn_state_one_layer(tp, spec, dtype_bytes) * pages + ple_short_conv_state_bytes(dtype_bytes)


def gpu_weights_gib(fmt: str, tp: int = 1, text_only: bool = False, offload_ngram: bool = True) -> float:
    c = CKPT[fmt]
    total = c["gpu_bytes"] if offload_ngram else c["total_bytes"]
    if text_only:
        total -= VISUAL_BYTES
    return total / tp / GiB


def host_ngram_gib(fmt: str, dp_replicas: int = 1, shared_host: bool = True, disk_offload: bool = False) -> float:
    """主机内存 n-gram 占用（GiB）。shared_host=True 对应 Qwen4ExpPLESharedHostEmbedding。"""
    if disk_offload:
        return 0.0
    table = CKPT[fmt]["ngram_bytes"] / GiB
    return table if shared_host else table * dp_replicas


def other_gib(tp: int = 1, batched: int = 8192, seqs: int = 16, eager: bool = False, spec: int = 3) -> dict:
    act = batched * ACT_PER_TOKEN * (0.8 / tp + 0.2) / GiB
    sampler = seqs * (1 + spec) * VOCAB * 4 * 3 / GiB
    graph = 0.0 if eager else GRAPH_GIB
    nontorch = NONTORCH_GIB + (NCCL_GIB if tp > 1 else 0.0)
    return dict(act=act, sampler=sampler, graph=graph, nontorch=nontorch,
                total=nontorch + max(act, sampler) + graph)


def mem_ledger(gpu: str, fmt: str, tp: int = 1, kv_dtype: str = "nvfp4",
               indexer_dtype: str = "fp8", gmu: float = 0.90, seqs: int = 16,
               spec: int = 3, prefix_cache: bool = True, text_only: bool = False,
               offload_ngram: bool = True, eager: bool = False) -> dict:
    g = GPUS[gpu]
    if g["unified"] and gmu == 0.90:
        gmu = 0.75   # recipe 对 DGX Spark 统一内存默认给 0.75
    budget = g["mem"] * gmu
    w = gpu_weights_gib(fmt, tp=tp, text_only=text_only, offload_ngram=offload_ngram)
    oth = other_gib(tp=tp, seqs=seqs, eager=eager, spec=spec)
    state_seq = seq_fixed_state_bytes(tp=tp, spec=spec, mode="align" if prefix_cache else "none")
    state_pool_gib = seqs * state_seq / GiB
    kv_pool_gib = budget - w - oth["total"] - state_pool_gib
    per_tok = total_kv_bytes_per_token(kv_dtype, indexer_dtype, tp)
    max_tokens = max(0, int(kv_pool_gib * GiB // per_tok))
    host_ram_need = host_ngram_gib(fmt) if offload_ngram else 0.0
    return dict(
        gpu=gpu, fmt=fmt, tp=tp, kv_dtype=kv_dtype, indexer_dtype=indexer_dtype,
        gmu=gmu, budget_gib=budget, weights_gib=w, other_gib=oth["total"],
        state_seq_mib=state_seq / MiB, state_pool_gib=state_pool_gib,
        kv_pool_gib=kv_pool_gib, per_tok_bytes=per_tok, max_tokens=max_tokens,
        conc_262k=max_tokens / CTX_262K, conc_1m=max_tokens / MAX_POS,
        host_ngram_gib=host_ram_need, fits=kv_pool_gib > 0,
    )


def decode_ceiling(gpu: str, fmt: str, tp: int = 1) -> float:
    """batch 1 decode 理论带宽上限（估算）：按每步读激活参数权重计算，含 TP all-reduce 延迟。"""
    g = GPUS[gpu]
    read_bytes = CKPT[fmt]["active_read_gb"] * 1e9 / tp
    t_mem = read_bytes / (g["bw"] * 1e12)
    t_ar = (2 * LAYERS * AR_US[g["link"]] * 1e-6) if tp > 1 else 0.0
    return 1.0 / (t_mem + t_ar)


# ------------------------------------------------------------------ 打印场景
def show_ckpt():
    print("-- 三种 checkpoint 拆解（2026-12-11 HF safetensors header 逐张量核对）")
    print(f"   {'格式':8s} {'总大小GB':>8s} {'GPU权重GB':>10s} {'GPU(GiB)':>9s} {'n-gram GB':>10s} {'recipe最小GB':>13s}")
    for k, c in CKPT.items():
        rm = str(c["recipe_min_gb"]) if c["recipe_min_gb"] is not None else "未收录"
        print(f"   {k.upper():8s} {c['total_bytes']/1e9:8.2f} {c['gpu_bytes']/1e9:10.2f} "
              f"{c['gpu_bytes']/GiB:9.2f} {c['ngram_bytes']/1e9:10.2f} {rm:>13s}")
    print(f"   说明：GPU 权重含视觉塔 {VISUAL_GIB:.2f} GiB 与独立 MTP（BF16 {MTP_BYTES_BF16/GiB:.2f} / FP8 {MTP_BYTES_FP8/GiB:.2f} GiB）")
    print("   FP8 仅把 MoE 专家、MTP、n-gram 量化到 FP8；embed / lm_head / GDN / QSA / HC / 视觉塔保持 BF16")


def show_state():
    print("-- 固定状态账：30 层 GDN + 1 层 PLE short_conv（与上下文长度无关）")
    one = gdn_state_one_layer(tp=1, spec=0)
    conv_one = GDN_CONV_DIM * (CONV_K - 1) * 2
    ssm_one = GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * SSM_DTYPE_BYTES
    ple = ple_short_conv_state_bytes()
    print(f"   单层 GDN（TP1 k=0）：conv {conv_one/1024:.1f} KiB + fp32 ssm {ssm_one/1024:.1f} KiB = {one/1024:.1f} KiB")
    print(f"   PLE short_conv（layer 1）：{PLE_CONV_CHANNELS}×{PLE_CONV_STATE_LEN}×2 B = {ple/1024:.1f} KiB")
    print(f"   {'模式':8s} {'TP1 k=0':>10s} {'TP1 k=3':>10s} {'TP2 k=3':>10s}  (MiB/序列)")
    for mode in ("none", "align"):
        a = seq_fixed_state_bytes(1, 0, mode) / MiB
        b = seq_fixed_state_bytes(1, 3, mode) / MiB
        c = seq_fixed_state_bytes(2, 3, mode) / MiB
        print(f"   {mode:8s} {a:10.1f} {b:10.1f} {c:10.1f}")
    align_k3 = seq_fixed_state_bytes(1, 3, "align") / MiB
    print(f"   说明：recipe 默认开 --enable-prefix-caching（align 模式，2+k 页）与 MTP k=3，TP1 单序列约 {align_k3:.1f} MiB")


def show_kv():
    print("-- 10 层 QSA 主 KV + Indexer 压缩缓存（TP1，精确公式）")
    print(f"   nvfp4_kv_cache_full_dim({HEAD_DIM}) = {nvfp4_kv_cache_full_dim(HEAD_DIM)} B/head（vs BF16 512 B = {512/nvfp4_kv_cache_full_dim(HEAD_DIM):.3f}× 压缩）")
    print(f"   {'主KV/Indexer':16s} {'主KV B/tok':>10s} {'Idx B/tok':>10s} {'合计KiB/tok':>11s} {'262K(GiB)':>10s} {'1M(GiB)':>10s}")
    for kv_dt, idx_dt in (("bf16", "bf16"), ("fp8", "fp8"), ("nvfp4", "fp8")):
        m = main_kv_bytes_per_token(kv_dt, 1)
        idx = indexer_kv_bytes_per_token(idx_dt)
        tot = m + idx
        print(f"   {kv_dt+'/'+idx_dt:16s} {m:10d} {idx:10d} {tot/1024:11.3f} {tot*CTX_262K/GiB:10.3f} {tot*MAX_POS/GiB:10.3f}")
    print("   说明：原生 NVFP4 主 KV + FP8 Indexer 把 1M token 单请求压到 5.938 GiB，仅为全 BF16（20.625 GiB）的 28.8%")


def show_host():
    print("-- n-gram PLE 表主机内存账（默认 pinned host RAM + UVA 零拷贝预取）")
    for fmt in ("bf16", "fp8", "nvfp4"):
        gb = CKPT[fmt]["ngram_bytes"] / 1e9
        gib = CKPT[fmt]["ngram_bytes"] / GiB
        print(f"   {fmt.upper():6s}：单份 pinned RAM {gib:5.2f} GiB（{gb:5.2f} GB）；DP8 共享（SharedHost）仍为 {gib:5.2f} GiB，不共享则 {gib*8:.1f} GiB")
    print("   特殊档：DGX Spark GB10 为 128 GB 统一内存，recipe 设 --gpu-memory-utilization 0.75 给主机与 OS 留余量")
    print("   极限省 RAM：Qwen4ExpPLEDiskOffloadEmbedding 支持从 safetensors 分片直接按行读取，免主机常驻表")


def show_mem(args):
    r = mem_ledger(args.gpu, args.fmt, args.tp, args.kv_dtype, args.indexer_dtype,
                   args.gmu, args.max_num_seqs, args.spec, not args.no_prefix_cache,
                   args.text_only, not args.no_offload_ngram, args.eager)
    g = GPUS[args.gpu]
    print(f"-- 单卡显存分账（估算）：{args.tp}×{g['label']} | {args.fmt.upper()} | KV={args.kv_dtype}+{args.indexer_dtype} | gmu={r['gmu']:.2f}")
    print(f"   单卡预算 {r['budget_gib']:.2f} GiB = 权重 {r['weights_gib']:.2f} + 其他 {r['other_gib']:.2f} "
          f"+ 状态池 {r['state_pool_gib']:.2f}（{args.max_num_seqs}×{r['state_seq_mib']:.1f} MiB）+ KV池 {r['kv_pool_gib']:.2f} GiB")
    print(f"   主机 n-gram RAM 需求：{r['host_ngram_gib']:.2f} GiB（pinned）")
    if r["fits"]:
        print(f"   KV 每 token {r['per_tok_bytes']} B → 估算可放 {r['max_tokens']:,} token（262K 约 {r['conc_262k']:.1f} 条，1M 约 {r['conc_1m']:.1f} 条）")
    else:
        print("   结论：KV 池为负，放不下；需换更低精度、开 --language-model-only 或加卡 TP")


def show_fit():
    print("-- 上游 vLLM recipe 记录（recipes/models/Qwen/Qwen4-35B-A3B.yaml，2026-12-08 更新）")
    records = [
        ("B300 / B200 / GB200 (TP1, FP8)", "verified", "GPU 权重 39.7 GB + Host 20.5 GB；NVFP4 KV + FP8 Indexer + MTP k=3；GB200 首次 pip 启动需 READY_TIMEOUT=3600（460s 就绪）"),
        ("H200 141G (TP1, FP8 / BF16)", "verified", "FP8 39.7 GB / BF16 72.7 GB 均可单卡跑满 1M 上下文；加 --disable-flashinfer-autotune 加速启动"),
        ("RTX PRO 6000 96G (TP1, FP8)", "verified", "SM120 支持 NVFP4 KV + FP8 Indexer，95 GiB 显存放 FP8 37 GiB 后余量宽裕"),
        ("H100 80G (TP1, FP8)", "supported", "放得下 FP8（vram_min 48 GB），放不下 BF16（vram_min 88 GB）"),
        ("DGX Spark GB10 (TP1, FP8)", "verified", "128 GB 统一内存设 --gpu-memory-utilization 0.75；需 nightly 镜像才支持 SM121 NVFP4 QSA，视觉塔需 R595+ 驱动"),
        ("AMD MI350X / MI355X (TP1)", "verified", "BF16/FP8 加载时路由专家重量化为 MXFP4；--monokernel 在 c=1 解码步降延迟 22%"),
        ("Zhenwu M890 (TP1) / 810E (TP2+EP)", "verified", "M890 跑 BF16/FP8，810E 跑 BF16 TP2+EP"),
    ]
    for hw, st, note in records:
        print(f"   [{st:9s}] {hw:34s} | {note}")


def show_rank():
    print("-- 多卡型配置排序（估算口径：seqs=16, MTP k=3, align, NVFP4 KV + FP8 Indexer）")
    configs = [
        ("rtx5090", "fp8", 1, "nvfp4"),
        ("rtx5090", "nvfp4", 1, "nvfp4"),
        ("l40s", "fp8", 1, "fp8"),
        ("h100", "bf16", 1, "nvfp4"),
        ("h100", "fp8", 1, "nvfp4"),
        ("rtxpro6000", "fp8", 1, "nvfp4"),
        ("rtxpro6000", "bf16", 1, "nvfp4"),
        ("dgxspark", "fp8", 1, "nvfp4"),
        ("h200", "fp8", 1, "nvfp4"),
        ("h200", "bf16", 1, "nvfp4"),
        ("b200", "bf16", 1, "nvfp4"),
        ("b300", "fp8", 1, "nvfp4"),
    ]
    print(f"   {'配置':28s} {'权重GiB':>7s} {'KV池GiB':>8s} {'估算KV token':>13s} {'1M条数':>7s} {'状态':>8s}")
    for gpu, fmt, tp, kv in configs:
        r = mem_ledger(gpu, fmt, tp, kv_dtype=kv, indexer_dtype="fp8")
        name = f"{tp}×{gpu} {fmt.upper()} ({kv})"
        st = "可起(1M)" if r["conc_1m"] >= 1.0 else ("可起(<1M)" if r["fits"] else "放不下")
        print(f"   {name:28s} {r['weights_gib']:7.2f} {r['kv_pool_gib']:8.2f} {r['max_tokens']:13,d} {r['conc_1m']:7.1f} {st:>8s}")


def show_mtp():
    print("-- 自带 MTP（k=3, index_share_for_mtp_iteration=true）")
    s0 = seq_fixed_state_bytes(1, 0, "align") / MiB
    s3 = seq_fixed_state_bytes(1, 3, "align") / MiB
    print(f"   独立 MTP 权重：BF16 {MTP_BYTES_BF16/GiB:.2f} GiB / FP8 {MTP_BYTES_FP8/GiB:.2f} GiB（共享主干 embed/lm_head，无需额外下载）")
    print(f"   align 模式下状态槽开销：k=0 占 {s0:.1f} MiB/seq → k=3 占 {s3:.1f} MiB/seq（增幅 +{s3-s0:.1f} MiB/seq）")
    print("   index_share_for_mtp_iteration=true（nvidia/mtp.py:227）：草稿迭代复用 QSA top-k 索引，避免每草稿步重跑 indexer")
    print("   接受率核对：采 /metrics 前后快照 Δspec_decode_num_accepted_tokens_total / Δspec_decode_num_draft_tokens_total")


def show_decode():
    print("-- 单流 decode 带宽理论上限（估算：仅按每步读取激活参数权重，未计 kernel/all-reduce 外开销）")
    print(f"   {'卡型':26s} {'带宽TB/s':>8s} {'FP8(~4.5GB读)':>15s} {'BF16(~6.1GB读)':>16s}")
    for k in ("dgxspark", "rtx5090", "rtxpro6000", "h100", "h200", "b200"):
        g = GPUS[k]
        f8 = decode_ceiling(k, "fp8", 1)
        bf = decode_ceiling(k, "bf16", 1)
        print(f"   {g['label']:26s} {g['bw']:8.3f} {f8:12.0f} tok/s {bf:13.0f} tok/s")
    print("   说明：实际 batch 1 速度受小 GEMM 发射、GDN 递推、MTP 接受率与主机 UVA n-gram 取行影响，通常为理论上限的 30%–65%")


def main(argv=None):
    ap = argparse.ArgumentParser(description="VLLM-27 Qwen4-35B-A3B 部署规划器（纯标准库）")
    ap.add_argument("--scenario", default="all",
                    choices=["ckpt", "state", "kv", "host", "mem", "fit", "rank", "mtp", "decode", "all"])
    ap.add_argument("--gpu", default="h100", choices=sorted(GPUS))
    ap.add_argument("--fmt", default="fp8", choices=sorted(CKPT))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--kv-dtype", default="nvfp4", choices=["nvfp4", "fp8", "bf16"])
    ap.add_argument("--indexer-dtype", default="fp8", choices=["fp8", "bf16"])
    ap.add_argument("--gmu", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--spec", type=int, default=3)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument("--no-offload-ngram", action="store_true")
    ap.add_argument("--eager", action="store_true")
    args = ap.parse_args(argv)

    dispatch = {
        "ckpt": show_ckpt,
        "state": show_state,
        "kv": show_kv,
        "host": show_host,
        "mem": lambda: show_mem(args),
        "fit": show_fit,
        "rank": show_rank,
        "mtp": show_mtp,
        "decode": show_decode,
    }
    if args.scenario == "all":
        for name in ("ckpt", "state", "kv", "host", "mem", "fit", "rank", "mtp", "decode"):
            dispatch[name]()
            print()
    else:
        dispatch[args.scenario]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
