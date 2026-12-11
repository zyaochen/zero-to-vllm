# VLLM-27｜实战｜Qwen4-35B-A3B 部署：原生 NVFP4 KV 与 n-gram 主机卸载

> 🎯 **主线**：Qwen4-35B-A3B 把 1,048,576 token（1M）原生上下文塞进单张 80 GB 显卡，靠的是三笔联动账——20B n-gram 嵌入表默认卸到主机内存、30 层 GDN 把线性历史折成固定状态、10 层 QSA 启用原生 NVFP4 主 KV 加 FP8 Indexer 把 1M 单请求压到 5.94 GiB；上线前必须把显存与主机 RAM 两张账本一起核对，否则会在主机内存或首次 FlashInfer JIT 超时处翻车。
>
> **阅读地图**：第 1 章拆 40 层结构与和 Qwen3.8-27B 的差异，第 2 章按 HF safetensors header 逐张量算三种 checkpoint 的 GPU 与主机拆分，第 3 章算 30 层 GDN 加 1 层 PLE short_conv 的固定状态，第 4 章推导 NVFP4 主 KV 与 FP8 Indexer 的精确字节公式，第 5 章算 n-gram 主机卸载与 DGX Spark 统一内存分账，第 6 章给出单卡分账与 12 档选卡排序，第 7 章讲内置 MTP（k=3 与 IndexShare）和 decode 带宽上限，第 8 章给启动、压测步骤、坑点与三引擎对照，第 9 章是核对清单与未核实边界。正文数字严格分两类：规划器按公式推出来的标「估算」，来自上游 [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) 的标「recipe 记录」；本次编辑未在真实 GPU 集群复测，不编造真机吞吐。
>
> **代码**：[27-qwen4-35b-a3b-deploy](../27-qwen4-35b-a3b-deploy)。`deploy_planner.py` 只用 Python 标准库，提供 `ckpt / state / kv / host / mem / fit / rank / mtp / decode / all` 十个场景；`commands.py` 生成各卡型 vLLM 与 SGLang 命令；`bench_checks.py` 校验冒烟响应和 `/metrics` 前后快照的 MTP 接受率；17 个单测把常量钉在 HF `config.json`、safetensors 字节拆解与 vLLM 源码公式上，`--scenario all` 与 `results/sim.txt` 逐字一致。

# 导读 · 先给结论

1. **显存和主机内存必须分开记账。**官方 FP8 磁盘总计 60.16 GB（56.03 GiB），其中 20.48 GB（19.07 GiB）是 20.48B 参数的 PLE n-gram 嵌入表，默认常驻主机 pinned RAM 经 UVA 零拷贝预取；留在 GPU 上的权重只有 **39.68 GB（36.95 GiB）**（BF16 为 GPU **72.69 GB** + 主机 **40.96 GB**）。这也是单卡 H100 80G 能起 FP8 的前提。
2. **原生 NVFP4 KV 把 1M 单请求从 20.63 GiB 压到 5.94 GiB。**`vllm/utils/torch_utils.py:566` 给出精确公式 `nvfp4_kv_cache_full_dim(256) = 256//2 + 256//16 = 144` 字节/头，比 BF16（512 字节）压缩 **3.556×**；10 层 QSA 主 KV 每 token 5,760 B，加上 4:1 压缩的 FP8 Indexer（320 B/token），合计 **5.938 KiB/token**，仅为全 BF16 的 **28.8%**。
3. **GDN 固定状态比 Qwen3.8-27B 轻一半，但开了 prefix caching 加 MTP k=3 仍要留足预算。**30 层 GDN 加 layer 1 的 PLE short_conv 在 `none` 模式、k=0 下仅 **61.5 MiB/序列**；recipe 默认开 `--enable-prefix-caching`（`align` 模式，2+k 页）与 MTP k=3，TP1 下单序列涨到 **314.2 MiB**，16 并发占 4.91 GiB。
4. **选卡门槛很清楚：H100 80G 是 FP8 单卡起点，H200 / RTX PRO 6000 起步放得下 BF16。**估算口径（TP1、seqs=16、MTP k=3、NVFP4 KV）下，H100 80G 跑 FP8 还能留 **26.82 GiB** 给 KV（约 4,736,176 token，4.5 条 1M 请求）；RTX PRO 6000 96G 留 **41.12 GiB**（6.9 条 1M）；DGX Spark 128G 统一内存设 `gmu=0.75` 留 **44.87 GiB**（7.6 条 1M）；H200 141G 跑 FP8 留 **81.98 GiB**（13.8 条 1M），跑 BF16 留 **51.24 GiB**（8.6 条 1M）；B200 180G 跑 BF16 留 **85.39 GiB**（14.4 条 1M）。32 GB 卡（RTX 5090）放不下官方 FP8（KV 池 −16.12 GiB），只能看社区 NVFP4。
5. **版本与运行边界别踩坑。**vLLM 最新稳定版是 `v0.35.0`（2026-12-08），但 Qwen4-35B-A3B 官方 recipe 要求 **`v0.36.0` nightly 或 `vllm/vllm-openai:qwen4`** 镜像（源码基线 `6f7845a963`）；首次 pip 启动会 JIT 编译 FlashInfer 核，GB200 recipe 记录超过 600s 超时，设 `VLLM_ENGINE_READY_TIMEOUT_S=3600` 后 460s 就绪；关闭思考在 vLLM 传 `reasoning_effort="none"`，不要传 `"off"`。

![40 层里只有 10 层存 KV，20B n-gram 表默认卸到主机内存](assets/27-qwen4-35b-a3b-deploy/fig-01.svg)

# 第 1 章 · 模型结构：40 层混合注意力、PLE 与 MoE

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)（2026-12-03 发布，commit `c93e56b887`）是一个多模态 MoE 模型：语言主干 35B 总参、每次前向激活约 3B，额外带 20.48B 参数的 n-gram 嵌入表（PLE）和内置 1 层 MTP 模块，原生上下文 **1,048,576 token**（1M）[[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)[[2]](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)。

在 vLLM 主干（`6f7845a963`）里，架构注册名 `Qwen4MoeForConditionalGeneration` 映射到 `vllm/models/qwen4_exp/` 目录下的 `Qwen4ExpForConditionalGeneration`，按硬件分 `nvidia / amd / xpu / common` 四个子包。与上一篇 [VLLM-25｜实战｜Qwen3.8-27B 部署：混合注意力的显存账](./25-qwen38-27b-deploy.md) 对照，账本结构发生了四处变化：

| 维度 | Qwen3.8-27B（VLLM-25） | Qwen4-35B-A3B（本篇） |
|-|-|-|
| FFN 结构 | 27B 稠密 | 35B MoE（256 路由专家选 8 + 1 共享，intermediate 512），约 3B 激活 |
| 层分布 | 64 层 = 48 GDN + 16 全注意力 | 40 层 = 30 GDN + 10 QSA（`full_attention_interval=4`） |
| 全注意力 KV | 4 KV 头、头维 256（16 层），FP8/BF16 | 2 KV 头、头维 256（10 层），原生 QAT 训练的 **NVFP4 KV** + FP8 Indexer（4Q/1K，128 维，4:1 压缩，budget 2048） |
| 残差与词表增强 | 标准残差 | 4 分支 Gated Residual（`hc_count=4, hc_lowrank=256`）+ 第 2 层注入 20.48B PLE n-gram 嵌入表 |
| 原生上下文 | 262,144（YaRN 到 1M） | 原生 1,048,576（1M） |
| 工具与思考 parser | `qwen3_coder` / `qwen3` | `qwen4` / `qwen4`（Rust 与 Python 前端均支持） |

模型仍保留 27 层视觉塔（`qwen4_moe_vision`，实测 0.89 GB / 0.83 GiB），纯文本部署可传 `--language-model-only` 跳过。tokenizer 随仓库提供原生 `Qwen4Tokenizer`（依赖 `tiktoken`，需 `--trust-remote-code`），`tokenizer-compat/` 下的 Jinja 模板仅作向后兼容。

# 第 2 章 · Checkpoint 拆解：GPU 常驻与主机 n-gram

直接看磁盘总大小会严重误判显卡门槛。我们按 2026-12-11 的 HuggingFace safetensors header 逐张量汇总了官方 BF16、官方 FP8 与社区 NVFP4（[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)，SGLang cookbook 收录，vLLM 官方 recipe 未收）三份仓库，并与 `recipes/models/Qwen/Qwen4-35B-A3B.yaml` 的 `vram_minimum_gb` 对账[[3]](https://github.com/vllm-project/vllm/blob/6f7845a963/recipes/models/Qwen/Qwen4-35B-A3B.yaml)：

```text
-- 三种 checkpoint 拆解（2026-12-11 HF safetensors header 逐张量核对）
   格式          总大小GB    GPU权重GB  GPU(GiB)  n-gram GB    recipe最小GB
   BF16       113.65      72.69     67.69      40.96            88
   FP8         60.16      39.68     36.95      20.48            48
   NVFP4       46.86      26.38     24.57      20.48           未收录
```

![剥离主机 n-gram 表后，FP8 的 GPU 常驻权重只有 39.68 GB](assets/27-qwen4-35b-a3b-deploy/fig-02.svg)

逐张量核对发现一个关键事实：**官方 FP8 仓库并不是全模型 FP8**。它只把三块大头量化到了 FP8——`moe_experts`（64.42 GB → 32.22 GB）、`mtp`（1.72 GB → 0.91 GB）和 `ngram_ple_embed`（40.96 GB → 20.48 GB）；而 `embed_tokens`/`lm_head`（2.03 GB）、30 层 GDN（2.02 GB）、Hyper-Connections（0.69 GB）、10 层 QSA（0.55 GB）、视觉塔（0.89 GB）全部保留 BF16。

核对 vLLM recipe 给出的数字：recipe 写 GPU 常驻权重 **39.7 GB（FP8）** / **72.7 GB（BF16）**、主机 n-gram 表 **20.5 GB（FP8）** / **41 GB（BF16）**，与 safetensors 实测值（39.68 / 72.69 GB 与 20.48 / 40.96 GB）完全吻合；`vram_minimum_gb`（48 GB 与 88 GB）正是 GPU 常驻权重乘 1.2 向上取整。

# 第 3 章 · 固定状态账：30 层 GDN 加 PLE short_conv

线性注意力没有随 token 增长的 KV，但每条活跃序列占一份固定状态。Qwen4-35B-A3B 的固定状态由两部分组成：

1. **30 层 GDN 状态**：每层 16 个 key 头、32 个 value 头、头维 128、卷积核宽 4、`mamba_ssm_dtype = float32`。conv 通道数 `2 × (16×128) + (32×128) = 8192`，单层 conv 历史 `8192 × 3 × 2 B = 48.0 KiB`，单层 fp32 时间状态 `32 × 128 × 128 × 4 B = 2,048.0 KiB`（2 MiB），合计 2,096.0 KiB/层；30 层合 **61.41 MiB**。
2. **PLE short_conv 状态**（`vllm/models/qwen4_exp/nvidia/model.py:915-927`）：注入层 `ple_layer_ids=[2]` 前一层（layer 1）维护一段带膨胀系数 `ngram_size=3` 的短卷积状态，形状为 `(hidden_size × hc_count, (ple_conv_kernel_size - 1) × ngram_size) = (8192, 9)`，BF16 占 **144.0 KiB**（0.141 MiB）。

```text
-- 整条序列固定状态（30 层 GDN + 1 层 PLE short_conv，与上下文长度无关）
   模式          TP1 k=0    TP1 k=3    TP2 k=3  (MiB/序列)
   none           61.5      251.4      125.8
   align         123.0      314.2      157.2
```

vLLM recipe 默认启用 `--enable-prefix-caching`（`align` 模式占 `2 + k` 页状态）和 MTP `k=3`，TP1 下单条序列固定状态达到 **314.2 MiB**。相比 Qwen3.8-27B 同配置下的 748 MiB 轻了一半以上，但 16 条并发仍占 4.91 GiB，不能忽略。

# 第 4 章 · 原生 NVFP4 KV 与 FP8 Indexer：1M 只需 5.94 GiB

10 层 QSA 是唯一按 token 增长的显存项，每层 2 个 KV 头、头维 256。Qwen4-35B-A3B 在训练期做了原生 NVFP4 KV cache 的量化感知训练（QAT），vLLM 在 [torch_utils.py:566-568](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/utils/torch_utils.py#L566) 与 [nvidia/qsa.py:454-456](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/qsa.py#L454) 给出物理布局：

```python
def nvfp4_kv_cache_full_dim(head_size: int) -> int:
    return head_size // 2 + head_size // 16   # head_size=256 -> 128 + 16 = 144 B/head
```

每 16 个 4-bit 值配 1 字节 FP8 block scale，单个 K 或 V 头宽 144 字节（`uint8`），相对 BF16（512 字节）精确压缩 **3.556×**（recipe 描述的「about 3.6×」正源于此）。10 层 × 2 侧（K/V）× 2 头 × 144 B = **5,760 B/token**（5.625 KiB/token）。

除了主 KV，QSA 还有一个轻量级稀疏选择索引器（Indexer）：MQA 结构（4 Q 头 / 1 共享 K 头，头维 128），每 `indexer_compress_ratio = 4` 个 token 池化为 1 个压缩键，每次前向选 Top-512 块（`indexer_budget = 2048` token）。按 [common/qsa_indexer.py:971-974](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/common/qsa_indexer.py#L971)（`tokens_per_state = 4`），启用 `--attention-config.indexer_kv_dtype fp8` 后，压缩索引缓存每 token 均摊 `10 × 1 × 128 × 1 / 4 = 320 B/token`（BF16 为 640 B/token；每条请求另有极小的未压缩环形尾缓冲，k=3 时每层 8 槽）。

| 缓存组合（TP1） | 主 KV B/token | Indexer B/token | 合计 KiB/token | 262K 单请求 | 1M 单请求 |
|-|-|-|-|-|-|
| BF16 主 KV + BF16 Indexer | 20,480 | 640 | 20.625 | 5.156 GiB | 20.625 GiB |
| FP8 主 KV + FP8 Indexer | 10,240 | 320 | 10.312 | 2.578 GiB | 10.31 GiB（精确 10.312） |
| **NVFP4 主 KV + FP8 Indexer** | **5,760** | **320** | **5.938** | **1.484 GiB** | **5.938 GiB** |

![原生 NVFP4 KV 加 FP8 Indexer 把 1M 单请求压到 5.94 GiB](assets/27-qwen4-35b-a3b-deploy/fig-03.svg)

注意一个 TP 切分细节：QSA 只有 **2 个 KV 头**，TP2 可以把主 KV 减半到 2,880 B/token/卡，但 TP4 以上每卡都必须复制完整 1 个 KV 头，主 KV 不再下降；Indexer 只有 1 个 KV 头，TP2 起每卡都持完整一份。因此对 Qwen4-35B-A3B，单卡能装下就优先 TP1 + DP 扩吞吐，不要盲目开大 TP。

# 第 5 章 · n-gram 主机内存账与三种存储后端

20.48B 参数的 PLE n-gram 表只在第 2 层做查表注入，不参与大矩阵乘法，计算量极低但体量庞大（BF16 38.15 GiB / 40.96 GB，FP8 19.07 GiB / 20.48 GB）。vLLM 在 [common/ngram_embedding.py](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/common/ngram_embedding.py) 与 [nvidia/ngram_embedding.py](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/ngram_embedding.py) 实现了三种主机/磁盘存储形态：

- **`Qwen4ExpPLEPinnedHostEmbedding`（默认）**：整张表加载到 pinned CPU 内存并注册为 UVA 映射，在到达第 2 层之前通过独立预取流把当前 batch 命中的行异步拷到 GPU，几乎不增加 GPU 显存占用，但要求宿主机留出至少 20.5 GB（FP8）或 41 GB（BF16）加运行时余量的物理 RAM。
- **`Qwen4ExpPLESharedHostEmbedding`**：单机跑多副本 DP（例如 8 张 H100 各跑一个 TP1 副本）时，通过共享主机文件把整张 n-gram 表只映射一次——8 副本 FP8 仍只占 **19.07 GiB** 主机内存，而不是 152.6 GiB。
- **`Qwen4ExpPLEDiskOffloadEmbedding`**：不在内存分配表，直接从本地 safetensors 分片按行读，适合主机内存极紧的环境，代价是受 NVMe 随机读延迟制约。

**DGX Spark GB10（128 GB 统一内存）**是特例：GPU 显存与主机 RAM 共享同一块物理内存池。FP8 GPU 权重 36.95 GiB 加主机 n-gram 表 19.07 GiB 已占去 56 GiB，所以 recipe 专门给 GB10 设定 `--gpu-memory-utilization 0.75`，防止 GPU 池吃光操作系统与 n-gram 表空间。

# 第 6 章 · 单卡分账与 12 档选卡排序

把权重、激活/图/非 torch 占用、固定状态池和 KV 池放在一张表里。按估算口径（TP1、`max-num-seqs=16`、MTP `k=3`、`align` 模式、NVFP4 主 KV + FP8 Indexer，L40S 退回 FP8 KV）：

```text
-- 多卡型配置排序（估算口径：seqs=16, MTP k=3, align, NVFP4 KV + FP8 Indexer）
   配置                             权重GiB   KV池GiB    估算KV token    1M条数       状态
   1×rtx5090 FP8 (nvfp4)          36.95   -16.12             0     0.0      放不下
   1×rtx5090 NVFP4 (nvfp4)        24.57    -3.74             0     0.0      放不下
   1×l40s FP8 (fp8)               36.95    -4.42             0     0.0      放不下
   1×h100 BF16 (nvfp4)            67.69    -3.92             0     0.0      放不下
   1×h100 FP8 (nvfp4)             36.95    26.82     4,736,176     4.5   可起(1M)
   1×rtxpro6000 FP8 (nvfp4)       36.95    41.12     7,261,765     6.9   可起(1M)
   1×rtxpro6000 BF16 (nvfp4)      67.69    10.38     1,832,571     1.7   可起(1M)
   1×dgxspark FP8 (nvfp4)         36.95    44.87     7,924,024     7.6   可起(1M)
   1×h200 FP8 (nvfp4)             36.95    81.98    14,477,734    13.8   可起(1M)
   1×h200 BF16 (nvfp4)            67.69    51.24     9,048,540     8.6   可起(1M)
   1×b200 BF16 (nvfp4)            67.69    85.39    15,080,391    14.4   可起(1M)
   1×b300 FP8 (nvfp4)             36.95   196.82    34,758,739    33.1   可起(1M)
```

![单卡 H100 跑 FP8 还能留 26.82 GiB 给 KV，够 4.5 条 1M 请求](assets/27-qwen4-35b-a3b-deploy/fig-04.svg)

与上游 recipe 记录对照（标明「recipe 记录」，来自 `recipes/models/Qwen/Qwen4-35B-A3B.yaml`，2026-12-08 更新）[[3]](https://github.com/vllm-project/vllm/blob/6f7845a963/recipes/models/Qwen/Qwen4-35B-A3B.yaml)：

- **verified（NVIDIA）**：B300、B200、GB200、H200、RTX PRO 6000、DGX Spark GB10 均以 TP1 FP8 验证通过；H100 标为 `supported`。
- **verified（AMD）**：MI350X / MI355X（TP1），BF16 与 FP8 都在加载时将路由专家重量化为 MXFP4，并启用 `VLLM_ROCM_USE_AITER=1` 与 `--monokernel`（recipe 记录：c=1 解码步耗时降 **22%**）。
- **verified（PPU / NPU）**：Zhenwu M890（TP1 BF16/FP8）、810E（TP2 + EP BF16）；昇腾 Atlas 800I A2（Ascend 910B，TP2 + EP W4A8）在 recipe 中给有 `vllm-ascend:qwen4-35b-a3b` 实测配方。
- **32 GB 消费卡（RTX 5090）**：官方 FP8 权重 36.95 GiB 超过显存上限；社区 NVFP4 权重 24.57 GiB 在 `seqs=16, k=3` 下因状态池占 4.91 GiB 放不下，把并发压到 `seqs=4` 并关掉 MTP（或转 SGLang cookbook 的 5090 配方）才能腾出 KV 空间。

# 第 7 章 · 内置 MTP（k=3 + IndexShare）与 decode 带宽账

Qwen4-35B-A3B checkpoint 自带 1 层 full-attention QSA MTP 模块（2026-12-07 官方更新过一版 MTP 权重提升生成速度），共享主干 `embed_tokens` 与 `lm_head`，独立张量仅占 1.60 GiB（BF16）/ 0.85 GiB（FP8）。

vLLM recipe 的投机参数多了一个 Qwen4 专属开关（[nvidia/mtp.py:227](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/mtp.py#L227)）：

```json
{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}
```

`index_share_for_mtp_iteration: true` 让 3 步草稿迭代直接复用验证步的 QSA Top-K 索引，不必每步重跑 Indexer 选块。开启后验证效果不要只看肉眼流畅度，用 `bench.sh mtp-snapshot` 在压测前后各抓一次 `/metrics`，算 `Δspec_decode_num_accepted_tokens_total / Δspec_decode_num_draft_tokens_total`。

再看单流 decode 理论上限（估算）：每次前向只激活 8 个路由专家加 1 个共享专家及非专家层，BF16 每步读权重约 6.1 GB、FP8 约 4.5 GB（大部分非专家层仍是 BF16，所以 FP8 读取量并没有减半）。按标称带宽除读取量，H100 80G 理论上限约 744 tok/s（FP8）、H200 约 1,067 tok/s、RTX PRO 6000 约 398 tok/s、DGX Spark（0.273 TB/s）约 61 tok/s。受小 GEMM 发射、GDN 递推与 UVA 主机取行开销约束，真实 batch 1 速度通常落在理论上限的 30%–65%，开启 MTP k=3 后单流吞吐可再往上抬。

# 第 8 章 · 启动、压测、已知坑与三引擎对照

## 8.1 离线规划与启动命令

先在 CPU 上核对账本，再按卡型起服（完整脚本见 `27-qwen4-35b-a3b-deploy/serve.sh` 与 `bench.sh`）：

```bash
cd zero-to-vllm/27-qwen4-35b-a3b-deploy
python3 deploy_planner.py --scenario all
python3 commands.py --profile h200-fp8 --mtp 3
python3 -m unittest test_deploy_planner -v
```

主力 NVIDIA 单卡命令（需要 `vllm >= 0.36.0` nightly 或 `vllm/vllm-openai:qwen4` 镜像）：

```bash
export VLLM_USE_RUST_FRONTEND=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
flashinfer download-kernels   # 可选：提前下载预编译核，缩短首次启动时间

vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len auto \
  --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

服务就绪后按三步验收：`bash bench.sh smoke` 校验算术与 `qwen4` 工具调用解析（关思考务必传 `reasoning_effort="none"`），再用 `bash bench.sh decode` 扫并发，前后抓 `bash bench.sh mtp-snapshot` 核对接受率。

## 8.2 上游 recipe 记录的四个高频坑

1. **首次 pip 启动超 600s 超时**：FlashInfer 核首次 JIT 编译耗时长，recipe 记录 GB200 上首次启动撞上 600s 超时，设 `VLLM_ENGINE_READY_TIMEOUT_S=3600` 后 460s 就绪；提前执行 `flashinfer download-kernels` 可省掉现场编译环节。
2. **DGX Spark GB10 镜像与驱动双坑**：`vllm/vllm-openai:qwen4` 镜像早于 SM121 NVFP4 QSA 支持，GB10 上要用 `vllm/vllm-openai:nightly`（或退回 `--kv-cache-dtype fp8`）；视觉塔 FlashAttention 需 R595+ 驱动（CUDA 13.2 PTX），旧驱动报 PTX unsupported 时加 `--language-model-only` 绕过。
3. **关闭思考传错字段值**：Qwen4 模型卡与 SGLang 接受 `reasoning_effort="off"`，但 vLLM recipe 明确注明关思考必须传 `"none"`（不是 `"off"`），否则仍会吐出完整思考链。
4. **`--disable-flashinfer-autotune` 的取舍**：加上能加快启动，但长 prompt prefill 极限吞吐要去掉它让 autotune 挑最优核。

## 8.3 与 SGLang、llama.cpp 的路线对照

![三套引擎各有所长：vLLM 省 KV，SGLang 拼吞吐，llama.cpp 省内存](assets/27-qwen4-35b-a3b-deploy/fig-05.svg)

三套引擎在同一天（2026-12-11，对应主干 `6f7845a` / `13e05b5` / `5303dd9`）对 Qwen4-35B-A3B 的取舍完全不同：vLLM 打通了原生 NVFP4 主 KV + FP8 Indexer，是单卡跑 1M 上下文最省显存的方案；SGLang 主 KV 保持 BF16 但支持社区 NVFP4 权重、DFlash2 块扩散投机与 16 GB 分页专家，消费卡与高并发吞吐更强（见 `zero-to-sglang` SGL-26）；llama.cpp 靠 `--lazy-mode auto` 把 n-gram 表留在磁盘按需读、适合本地轻内存机器，但 Indexer 缓存存 raw+pooled 双倍宽且 FP8 KV 尚未合入（见 `zero-to-llama` LCPP-23）。

# 第 9 章 · 上线前核对清单与未核实边界

> 📌 **上线前逐条核对**
> - 确认镜像或 wheel 版本为 `vllm/vllm-openai:qwen4` 或 `>=0.36.0` nightly（`v0.35.0` 正式版不含完整 Qwen4 recipe 依赖）
> - 同时核对显存与主机 RAM：FP8 至少 48 GB 显存 + 20.5 GB 以上可用主机内存；BF16 至少 88 GB 显存 + 41 GB 以上主机内存
> - 首次启动设置 `VLLM_ENGINE_READY_TIMEOUT_S=3600` 并可选运行 `flashinfer download-kernels`
> - 启动参数核对：`--kv-cache-dtype nvfp4`、`--attention-config.indexer_kv_dtype fp8`、`--tool-call-parser qwen4`、`--reasoning-parser qwen4`、`--trust-remote-code`
> - 确认日志打印的 `Available KV cache memory` 与自动收敛后的 `max_model_len`，不把规划器估算当成硬上限
> - DGX Spark GB10 已设 `--gpu-memory-utilization 0.75`，并确认使用 `nightly` 镜像与 R595+ 驱动（或加 `--language-model-only`）
> - 客户端关思考传 `reasoning_effort="none"`；思考模式采样 `temperature=1.0, top_p=0.95, top_k=20`，非思考 `temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`
> - 开启 MTP k=3 时用 `bench.sh mtp-snapshot` 验证接受率确实大于 0

**未核实边界（诚实清单）**：
- 本章规划器的 KV 池容量、1M 并发条数和单流 decode 带宽上限均为基于 `config.json` 与源码公式的**估算**，未复刻混合页池 padding 与碎片，真实上限以启动日志为准。
- 编辑方未在真实 H100 / H200 / B200 / GB10 上独立启动 vLLM 复测，所有硬件验证状态与 460s / -22% 等真机数字均直接引自上游 vLLM recipe（2026-12-08）。
- 社区 `RadixArk/Qwen4-35B-A3B-NVFP4` 在 vLLM 下的端到端精度与性能未在上游 recipe 覆盖，生产使用需自行回归评测。

# 参考文献

按正文首次引用顺序编号，资料核对于 2026 年 12 月 11 日。源码以 vllm-project/vllm 主干提交 `6f7845a963`（2026-12-11）和 `v0.35.0` 发行版为基线。

[1] Qwen. Qwen4-35B-A3B 模型卡. Hugging Face [https://huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

[2] Qwen. Qwen4-35B-A3B config.json (c93e56b887). Hugging Face [https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)

[3] vLLM Project. Qwen4-35B-A3B Serving Recipe (6f7845a963). GitHub / vLLM Recipes [https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)

[4] Qwen. Qwen4-35B-A3B-FP8 模型卡. Hugging Face [https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)

[5] RadixArk. Qwen4-35B-A3B-NVFP4 模型卡. Hugging Face [https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)

[6] vLLM Project. `vllm/utils/torch_utils.py` (`nvfp4_kv_cache_full_dim`). GitHub [https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/utils/torch_utils.py#L566](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/utils/torch_utils.py#L566)

[7] vLLM Project. `vllm/models/qwen4_exp/` (qsa, qsa_indexer, ngram_embedding, mtp). GitHub [https://github.com/vllm-project/vllm/tree/6f7845a963/vllm/models/qwen4_exp](https://github.com/vllm-project/vllm/tree/6f7845a963/vllm/models/qwen4_exp)

---

上一章：[VLLM-26｜专题｜Embedding 与 Rerank 服务：只有 prefill 的引擎怎么配](./26-embedding-rerank.md) · [目录](./README.md)
