# VLLM-27｜实战｜Qwen4-35B-A3B 部署：原生 NVFP4 KV、PLE 卸载与源码全账

> **主张（一句话结论）**：Qwen4-35B-A3B 把 1,048,576 token（1M）原生上下文装进单张 80 GB 显卡，依赖四笔联动账同时成立——20.48B PLE n-gram 嵌入表经异步预取常驻主机 pinned RAM（省下 19.07–38.15 GiB 显存）、30 层 GDN 把线性历史折成固定状态（`align + MTP k=3` 下每序列 314.2 MiB）、10 层 QSA 启用原生 QAT 训练的 NVFP4 主 KV 加 4:1 FP8 Indexer（把 1M 单请求从 20.63 GiB 压到 5.94 GiB），以及四路 Hyper-Connections 多流状态零拷贝直喂内置 MTP；上线前必须把显存账、主机 RAM 账与首次 FlashInfer JIT 超时一起核清，缺任何一笔都会在起服阶段或高并发处 OOM 翻车。
>
> **阅读地图**：导读先摆出 6 条可验证结论；第 1 章把 Qwen4-35B-A3B 与 Qwen3.8-27B / Qwen3.5-35B-A3B 逐字段对照，拆出 QSA、Hyper-Connections、PLE 三个新增部件；第 2 章按 HF safetensors header 逐张量拆解 BF16 / FP8 / NVFP4 三套 checkpoint；第 3 章算清 30 层 GDN 加第 1 层 PLE `short_conv` 在 `none` 与 `align` 模式下的固定状态账；第 4 章读 `nvidia/qsa.py` 与 `common/qsa_indexer.py` 源码，推导 144 B/head 的 NVFP4 KV、双层 Indexer 缓存与 `QSARawKeyCache` 环形尾缓冲；第 5 章读 `nvidia/ngram_embedding.py`，讲清异步预取、UVA 零拷贝、DP 共享与磁盘卸载四级后端；第 6 章把 12 种卡型配置排在一起，逐项拆解 H100 / PRO 6000 / H200 / B200 / B300 与消费卡 5090 / L40S 的真边界；第 7 章走完上游全平台 recipe（Hopper/Blackwell、DGX Spark GB10、AMD MI350X/MI355X `--monokernel`、昇腾与真武）并横评三套推理引擎；第 8 章拆 `nvidia/mtp.py` 的零拷贝多流直喂、`index_share_for_mtp_iteration` 与 `/metrics` 接受率实算；第 9 章算 6 种卡型的单流 decode 带宽理论墙，并写清原生 `tiktoken` 分词器、多模态、思考四档与两套采样参数的坑；第 10 章给离线规划器、启动日志逐行核对、压测、6 类高频故障排障与 10 条上线前核对清单。
>
> **配套代码**：[27-qwen4-35b-a3b-deploy](../27-qwen4-35b-a3b-deploy)（`deploy_planner.py` 十场景规划器、`commands.py` 命令生成器、`bench_checks.py` 冒烟与 `/metrics` 校验、`serve.sh` / `bench.sh`、17 个单测与 `results/sim.txt`） · [Colab Notebook](../colab/27-qwen4-35b-a3b-deploy.ipynb)

# 导读 · 先给结论

- **只看 Hugging Face 仓库总大小会直接误判卡型，显存与主机 RAM 必须分账。** 官方 FP8（`Qwen/Qwen4-35B-A3B-FP8`）磁盘总计 60.16 GB（56.03 GiB），其中 20.48 GB（19.07 GiB）是只在第 2 层参与查表的 20.48B PLE n-gram 嵌入表，vLLM 默认把它放进主机 pinned RAM 经 UVA 零拷贝预取；真正常驻 GPU 的权重只有 **39.68 GB（36.95 GiB）**（BF16 为 GPU **72.69 GB** + 主机 **40.96 GB**）[[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)[[2]](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)。多 DP 实例不开启 `SharedHost` 会把主机内存乘以 DP 数倍增，DP8 跑 BF16 会直接吃掉 305.2 GiB 主机内存。
- **官方 FP8 不是全模型 FP8，只有 MoE 专家、MTP 和 n-gram 表被量化。** 逐张量扫描 safetensors 文件头确认：`embed_tokens`/`lm_head`（2.03 GB）、30 层 GDN（2.02 GB）、Hyper-Connections（0.69 GB）、10 层 QSA（0.55 GB）、27 层视觉塔（0.89 GB）全部保持 BF16。这解释了为什么从 BF16 换到 FP8 时 GPU 权重从 72.69 GB 降到 39.68 GB（下降 45.4% 而非 50.0%）。
3. **原生 NVFP4 主 KV 加 4:1 压缩 FP8 Indexer 把 1M 单请求压到 5.94 GiB，仅为全 BF16 的 28.8%。** `vllm/utils/torch_utils.py:566` 给出物理公式 `nvfp4_kv_cache_full_dim(256) = 256 // 2 + 256 // 16 = 144` 字节/头，相对 BF16（512 字节）精确压缩 **3.556×**；10 层 QSA 主 KV 为 5,760 B/token（5.625 KiB/token），加 FP8 压缩 Indexer 320 B/token，合计 **5.938 KiB/token**（1,048,576 token 占 5.938 GiB，对照全 BF16 的 20.625 GiB 与全 FP8 的 10.312 GiB）[[3]](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/utils/torch_utils.py#L566)[[4]](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/common/qsa_indexer.py)。
4. **GDN 固定状态比 Qwen3.8-27B 轻一半以上，但 recipe 默认开 prefix caching + MTP `k=3` 后单序列仍占 314.2 MiB。** 30 层 GDN 加第 1 层 PLE `short_conv` 在 `none`、`k=0` 下仅 **61.5 MiB/序列**（TP1）；开启 `--enable-prefix-caching`（`align` 模式，2 页基准）和 MTP `k=3`（再加 3 页草稿快照）后涨到 **314.2 MiB/序列**，16 并发吃掉 4.91 GiB。
5. **选卡门槛与带宽墙都一清二楚。** 统一估算口径（TP1、`seqs=16`、MTP `k=3`、`align`、NVFP4 KV）下，H100 80G 跑 FP8 剩 26.82 GiB KV 池（约 4.5 条 1M 请求）；RTX PRO 6000 96G 跑 FP8 剩 41.12 GiB（6.9 条 1M），跑 BF16 剩 10.38 GiB（1.7 条 1M）；DGX Spark 128G 设 `gmu=0.75` 剩 44.87 GiB（7.6 条 1M），但统一内存带宽 0.273 TB/s 把单流 FP8 理论上限钉在 **61 tok/s**；H200 141G 跑 FP8 剩 81.98 GiB（13.8 条 1M）；B200 180G 跑 BF16 剩 85.39 GiB（14.4 条 1M）；B300 288G 跑 FP8 剩 196.82 GiB（33.1 条 1M）。32 GB 的 RTX 5090 连社区 NVFP4 也放不下 16 并发 MTP（KV 池 −3.74 GiB）。
6. **版本与运行边界是第一道拦路虎。** vLLM 截至 2026-12-11 的最新正式发行版是 `v0.35.0`，但 Qwen4 官方 recipe 要求 **`v0.36.0` nightly 或 `vllm/vllm-openai:qwen4` 镜像**（源码基线 `6f7845a963`）；DGX Spark SM121 必须用 `nightly` 镜像才支持 NVFP4 QSA，视觉塔需要 R595+ 驱动；首次 pip 启动 JIT 编译 FlashInfer 核可能撞上 600 s 超时（GB200 recipe 设 `VLLM_ENGINE_READY_TIMEOUT_S=3600` 后 460 s 就绪）；vLLM 关思考必须传 `reasoning_effort="none"`，传 `"off"` 不生效[[5]](https://github.com/vllm-project/vllm/blob/6f7845a963/recipes/models/Qwen/Qwen4-35B-A3B.yaml)。

# 第 1 章 · 先认识模型：从 Qwen3.8-27B 到 Qwen4-35B-A3B 的四处结构变化

![40 层里只有 10 层存 KV，20B n-gram 表默认卸到主机内存](assets/27-qwen4-35b-a3b-deploy/fig-01.svg)

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 于 2026-12-03 发布（仓库提交 `c93e56b887`，2026-12-07 单独更新了 MTP 权重，主干未动，Apache 2.0 许可），是 Qwen4 架构的首个开源 MoE 成员 [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)[[6]](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)。在 vLLM 主干 `6f7845a963` 中，`config.json` 声明的 `architectures: ["Qwen4MoeForConditionalGeneration"]` 对应 `vllm/models/qwen4_exp/` 目录，该目录按加速卡平台显式拆成 `common/`、`nvidia/`、`amd/` 与 `xpu/` 四个子包——这本身就说明 Qwen4 的注意力、n-gram 查表和 MTP 已经高度绑定底层硬件内核，而不是套一层通用 Transformer 外壳就能跑快。

## 1.1 和 Qwen3.8-27B（VLLM-25）及 Qwen3.5-35B-A3B 同口径对照

为了不让新名词淹没主线，把 Qwen4-35B-A3B 与上一篇实战章 [VLLM-25｜实战｜Qwen3.8-27B 部署：混合注意力的显存账](./25-qwen38-27b-deploy.md) 以及前代同量级 MoE `Qwen3.5-35B-A3B` 摆在同一张结构表里：

| 维度 | Qwen3.8-27B（VLLM-25） | Qwen3.5-35B-A3B | Qwen4-35B-A3B（本篇） |
|---|---|---|---|
| 语言主干参数 | 27B 稠密 | 35B MoE（3B 激活） | 35B MoE（3B 激活）+ 20.48B PLE + 0.859B 独立 MTP |
| 层数与混排 | 64 层 = 48 GDN + 16 全注意力 | 40 层 = 30 GDN + 10 全注意力 | 40 层 = 30 GDN + 10 **QSA**（`full_attention_interval=4`） |
| 隐藏维与词表 | `H=5120`，`V=248320` | `H=2048`，`V=248320` | `H=2048`，`V=248320`（不共享 `embed`/`lm_head`） |
| MoE 布局 | 无（稠密 `intermediate=17408`） | 256 路由选 8 + 1 共享（`512`） | 256 路由选 8 + 1 共享（`moe_intermediate_size=512`） |
| 全注意力 KV | 16 层 × 4 KV 头 × 256 | 10 层 × 2 KV 头 × 256 | 10 层 × 2 KV 头 × 256 + **原生 QAT NVFP4 KV** + **4:1 Indexer** |
| 残差路径 | 标准单流 `[T, H]` | 标准单流 `[T, H]` | **4 分支 Hyper-Connections**（`hc_count=4, hc_lowrank=256`，宽 8,192） |
| 外部记忆查表 | 无 | 无 | **第 2 层 PLE n-gram 表**（`ngram_size=3`，16 heads，10M 桶） |
| 原生上下文 | 262,144（YaRN 扩至 1M） | 262,144（YaRN 扩至 1M） | **原生 1,048,576（1M）**，无需 YaRN override |
| 视觉塔 | 27 层原生视觉 | 27 层原生视觉 | 27 层 `qwen4_moe_vision`（`patch=16, merge=2, dim=1152`，0.89 GB） |
| Parser 与前端 | `qwen3_coder` / `qwen3` | `qwen3_coder` / `qwen3` | `qwen4` / `qwen4`（Rust 与 Python 前端均支持） |

## 1.2 从 `config.json` 读懂三个新增部件的物理尺寸

Qwen4-35B-A3B 的骨干依然延续了 Qwen3.5-35B-A3B 的“10 × (3 层 GDN + 1 层全注意力)”与“256 专家选 8 + 1 共享”，但真正改写部署账本的是新引入的三个机制：

1. **Qwen Sparse Attention（QSA）替代稠密全注意力**：10 层全注意力不再对 1M 历史做全量 $O(L^2)$ 扫描，而是给每层挂了一个轻量级多查询（MQA）Indexer：`indexer_n_heads=4`、`indexer_kv_heads=1`、`indexer_head_dim=128`、`indexer_compress_ratio=4`、`indexer_budget=2048`。每 4 个连续 token 的 Indexer key 压缩成一个块摘要，decode 时先用 4 个 Indexer Q 头扫一遍压缩块摘要，挑出 top-512 个块（$512 \times 4 = 2048$ token），主注意力 16 个 Q 头只对这 2,048 个被选中的 token 做精确 NVFP4 KV 注意力计算。主 KV 依然要全量存下来，但计算量从随 1M 线性爆炸封顶到 2,048 token 的常数区间。
2. **Hyper-Connections（模型卡称 Gated Residual）**：`hc_count=4`、`hc_lowrank=256`。模型进入第 0 层前，把 `[T, 2048]` 的 token embedding 复制拼接成 `[T, 8192]` 的 4 路并行残差流；每个 decoder layer 内部靠一个低秩 256 的门控混合器在 4 条支流间动态汇聚与写回，直到第 39 层出口才归并回 `[T, 2048]`。这虽然只增加了 0.69 GB 权重，却直接改变了 PLE 卷积通道数（$2048 \times 4 = 8192$）和 MTP 的隐状态接口。
3. **第 2 层 PLE N-gram 嵌入表**：`ple_layer_ids=[2]`、`ngram_size=3`（覆盖 bigram 和 trigram）、`heads_per_ngram=8`（共 $(3-1)\times 8 = 16$ 个哈希头）、`ngram_vocab_size_base=10,000,000`、`ple_embed_dim=2048`、`ple_conv_kernel_size=4`。模型卡写“20B n-gram embedding”，精确值是 20.480B 参数：它在前向计算中不增加矩阵乘 FLOPs，只是一次按 token bigram/trigram 哈希的稀疏查表，随后在第 1 层与第 2 层之间过一段核宽 4 的短卷积再注入残差流。因为是纯稀疏查表，每 token 只读极少数几行，放在主机 RAM 里通过 PCIe 异步预取几乎没有带宽压力，却能把 19.07–38.15 GiB 显存完整腾给 KV cache。

> **回到主线**：Qwen4-35B-A3B 在骨干参数量不变的前提下，用 QSA 把 1M 长文本注意力算力封顶到 2,048 token、用 4 路 HC 与第 2 层 20.48B PLE 换取模型质量，并把最占空间却最不吃算力的 PLE 表设计成可安全剥离到主机内存的独立部件。

---

# 第 2 章 · Checkpoint 逐张量拆账：为什么 FP8 没把 GPU 权重砍半

直接看 Hugging Face 页面上显示的磁盘总大小（BF16 113.65 GB、FP8 60.16 GB）会得出完全错误的买卡结论——因为那里面包含了一张根本不常驻显存的 20.48B n-gram 嵌入表。我们在 2026-12-11 直接读取三个公开仓库所有 `.safetensors` 分片的 JSON 文件头，按模块归类统计了全部张量精确字节，并与 vLLM 官方 recipe（`recipes/models/Qwen/Qwen4-35B-A3B.yaml`）的 `vram_minimum_gb` 逐项核对 [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)[[2]](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)[[7]](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)[[5]](https://github.com/vllm-project/vllm/blob/6f7845a963/recipes/models/Qwen/Qwen4-35B-A3B.yaml)。

## 2.1 三套 Checkpoint 总账与 GPU/主机拆分

| 仓库与精度 | 分片数 / commit | 张量总字节 | GPU 常驻权重（含视觉+MTP） | 主机 PLE n-gram 表 | vLLM recipe 记法 | recipe `vram_minimum_gb` |
|---|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B`（BF16） | 33 / `c93e56b887` | 113.65 GB（105.84 GiB） | **72.69 GB（67.69 GiB）** | 40.96 GB（38.15 GiB） | 72.7 GB + 41 GB | **88 GB**（72.7 × 1.2） |
| `Qwen/Qwen4-35B-A3B-FP8`（官方 FP8） | 33 / `96ea0a8503` | 60.16 GB（56.03 GiB） | **39.68 GB（36.95 GiB）** | 20.48 GB（19.07 GiB） | 39.7 GB + 20.5 GB | **48 GB**（39.7 × 1.2） |
| `RadixArk/Qwen4-35B-A3B-NVFP4`（社区） | 11 / `b5e5f103d0` | 46.86 GB（43.64 GiB） | **26.38 GB（24.57 GiB）** | 20.48 GB（19.07 GiB） | 未收录（SGLang 主推） | — |

![剥离主机 n-gram 表后，FP8 的 GPU 常驻权重只有 39.68 GB](assets/27-qwen4-35b-a3b-deploy/fig-02.svg)

vLLM recipe 里的 `vram_minimum_gb`（FP8 写 48 GB、BF16 写 88 GB）源码注释写明公式是 `GPU-resident weights × 1.2` 向上取整（$39.68 \times 1.2 = 47.62 \to 48$，$72.69 \times 1.2 = 87.23 \to 88$）。这就是为什么官方把 H100 80G 划在 FP8 的 `supported` 列表里，却明确排除 H100 跑 BF16（80 GB < 88 GB）。

## 2.2 十一项模块逐张量明细：看清哪些层保持 BF16

把 BF16 与官方 FP8 的 11 个模块并排摊开，就能一眼看清官方量化配方的克制之处（所有字节来自 2026-12-11 safetensors header 实测）：

| 模块 | 参数量 | BF16 字节（GB / GiB） | 官方 FP8 字节（GB / GiB） | 社区 NVFP4 字节 | 放置位置 |
|---|---|---|---|---|---|
| `moe_experts`（40 层 × 256 专家） | 32.212B | 64.42 GB / 60.00 GiB | **32.22 GB / 30.01 GiB（FP8）** | **18.12 GB / 16.88 GiB（NVFP4）** | GPU |
| `ngram_ple_embed`（第 2 层） | 20.480B | 40.96 GB / 38.15 GiB | **20.48 GB / 19.07 GiB（FP8）** | **20.48 GB / 19.07 GiB（FP8）** | 主机 RAM（默认） |
| `embed_lm_head`（词表 248,320） | 1.017B | 2.03 GB / 1.90 GiB | 2.03 GB / 1.90 GiB（保持 BF16） | 2.03 GB（BF16） | GPU |
| `gdn_linear_attn`（30 层） | 1.012B | 2.02 GB / 1.88 GiB | 2.02 GB / 1.88 GiB（保持 BF16） | 2.02 GB（BF16） | GPU |
| `mtp`（1 层全注意力，共享词表） | 0.859B | 1.72 GB / 1.60 GiB | **0.91 GB / 0.85 GiB（FP8）** | 1.72 GB（保持 BF16） | GPU |
| `vision`（27 层视觉编码器） | 0.447B | 0.89 GB / 0.83 GiB | 0.89 GB / 0.83 GiB（保持 BF16） | 0.89 GB（BF16） | GPU（可跳过） |
| `hyper_connection`（4 路门控） | 0.343B | 0.69 GB / 0.64 GiB | 0.69 GB / 0.64 GiB（保持 BF16） | 0.69 GB（BF16） | GPU |
| `qsa_attn`（10 层稀疏注意力） | 0.273B | 0.55 GB / 0.51 GiB | 0.55 GB / 0.51 GiB（保持 BF16） | 0.55 GB（BF16） | GPU |
| `other_lm`（router + 共享专家） | 0.147B | 0.29 GB / 0.27 GiB | 0.29 GB / 0.27 GiB（保持 BF16） | 0.29 GB（BF16） | GPU |
| `ple_other`（short_conv / proj / norm） | 0.021B | 0.04 GB / 0.04 GiB | 0.04 GB / 0.04 GiB（保持 BF16） | 0.04 GB（BF16） | GPU |
| `qsa_indexer`（10 层 Indexer 投影） | 0.013B | 0.03 GB / 0.02 GiB | 0.03 GB / 0.02 GiB（保持 BF16） | 0.03 GB（BF16） | GPU |
| **合计（张量数据）** | **56.823B** | **113.65 GB / 105.84 GiB** | **60.16 GB / 56.03 GiB** | **46.86 GB / 43.64 GiB** | — |

从这张明细表能直接读出三条工程推论：
- **没有“均匀量化”**：官方 FP8 刻意保住了所有对数值分布最敏感的非专家层（`embed_lm_head`、GDN 线性递推投影、Hyper-Connections 门控、QSA 投影、Indexer 和视觉塔），合计 6.54 GB 纹丝不动；只压缩占主干 88.6% 体积的 `moe_experts`、独立 `mtp` 和主机 `ngram_ple_embed`。
- **跳过视觉塔和 MTP 省不了大头**：传 `--language-model-only` 省下的视觉塔只有 **0.83 GiB**（0.89 GB）；不开 MTP 省下的独立草稿权重在 FP8 下只有 **0.85 GiB**（模型卡称“2B MTP”是连同共享的 1.017B `embed_tokens`/`lm_head` 一起算的，独立加载只多 0.859B 参数）。真正决定一张卡放不放得下的，永远是 30.01 GiB 的 FP8 MoE 专家与 60.00 GiB 的 BF16 MoE 专家。
- **社区 NVFP4 不能直接套进 vLLM 官方 recipe**：`RadixArk/Qwen4-35B-A3B-NVFP4` 把路由专家压到 16.88 GiB、GPU 主干压到 24.57 GiB，但它没有 `model.safetensors.index.json`（11 个分片按命名约定切分），且 vLLM 官方 recipe 未收该变体；在 vLLM 上落地生产优先用官方 FP8 或 BF16，想拿 32 GB 卡跑社区 NVFP4 请对照 SGL-26。

> **回到主线**：把 56.82B 张量按模块摊平后，官方 FP8 的真实落地门槛落定为“GPU 36.95 GiB + 主机 RAM 19.07 GiB”，BF16 落定为“GPU 67.69 GiB + 主机 RAM 38.15 GiB”，后续所有容量推算都从这组实测数字出发。

---

# 第 3 章 · 固定状态账：30 层 GDN 加第 1 层 PLE `short_conv`

和 VLLM-25 的 Qwen3.8-27B 一样，Qwen4 的线性注意力层不分配随序列长度增长的 KV 块，但每条正在运行的序列必须常驻一份固定大小的递推状态。所不同的是，Qwen4 在 30 层 GDN 之外，还在第 1 层多出一小块 PLE 短卷积状态。

## 3.1 单层公式与完整推导

1. **30 层 GDN 状态**（`config.json` 锚定：`linear_num_key_heads=16`、`linear_num_value_heads=32`、`linear_key_head_dim=128`、`linear_value_head_dim=128`、`linear_conv_kernel_dim=4`、`mamba_ssm_dtype="float32"`）：
   - 卷积通道数 $C = 2 \times (16 \times 128) + (32 \times 128) = 4096 + 4096 = 8192$；
   - 单层 conv 历史状态（长度 $k-1 = 3$，BF16 占 2 B）：$8192 \times 3 \times 2 = 49,152\text{ B} = \mathbf{48.0\text{ KiB}}$，30 层合计 1.406 MiB；
   - 单层 SSM 状态矩阵（$32 \times 128 \times 128 = 524,288$ 元素，FP32 占 4 B）：$524,288 \times 4 = 2,097,152\text{ B} = \mathbf{2,048.0\text{ KiB}}$（2.000 MiB），30 层合计 60.000 MiB；
   - 单层 GDN 合计 **2,096.0 KiB**，30 层合计 **61.406 MiB**。
2. **第 1 层 PLE `short_conv` 状态**（`vllm/models/qwen4_exp/nvidia/model.py:900-927`）：
   - 位于 `ple_layer_ids[0] - 1 = 1` 层，作用于 4 路 Hyper-Connections 拼接后的宽度 `hidden_size × hc_count = 2048 × 4 = 8192`；
   - 卷积核宽 4、按 `ngram_size = 3` 展开的状态长度 $(4 - 1) \times 3 = 9$；
   - BF16 占用 $8192 \times 9 \times 2 = 147,456\text{ B} = \mathbf{144.0\text{ KiB}}$（0.141 MiB）。
3. **单页总状态**：$61.406 + 0.141 = \mathbf{61.547\text{ MiB}}$（约 61.5 MiB）。

## 3.2 为什么 `--enable-prefix-caching` + MTP `k=3` 会把它放大到 314.2 MiB

只算单页 61.5 MiB 就以为 16 并发只占 1 GiB，会漏算两笔倍数放大：

- **前缀缓存 `align` 模式（`2` 页基准）**：因为 GDN 状态不能像 softmax KV 那样在任意 token 处切片回退，开启 `--enable-prefix-caching` 后，vLLM 在 `align` 模式下为每条序列保留双页状态（当前运行页 + 最近对齐块检查点页），状态先翻倍到 $2 \times 61.547 = \mathbf{123.0\text{ MiB}}$。
- **MTP `k=3` 投机回滚快照（再加 `k` 页）**：一次前向提议 3 个草稿 token 时，如果第 2 个 token 被拒绝，GDN 状态必须回滚到第 1 个被接受 token 对应的快照，不能重算整条前缀。因此 vLLM 为每条序列额外分配 $k$ 页（加 1 份草稿步卷积尾）的状态槽。按 `deploy_planner.py` 精确计算（含 TP 切分 GDN 头，但 PLE `short_conv` 视并行方式保留）：

| 状态缓存模式 | TP1, `k=0` | TP1, `k=3`（recipe 默认） | TP2, `k=3`（每卡） | 16 并发总占用（TP1, `k=3`） |
|---|---|---|---|---|
| `none`（关前缀缓存） | 61.5 MiB/序列 | 251.4 MiB/序列 | 125.8 MiB/序列 | 3.93 GiB |
| `align`（开前缀缓存） | 123.0 MiB/序列 | **314.2 MiB/序列** | 157.2 MiB/序列 | **4.91 GiB** |

对比 VLLM-25 的 Qwen3.8-27B（48 层 GDN、48 个 V 头，`align + k=3` 单序列高达 748 MiB），Qwen4-35B-A3B 的状态池轻了 58%，但开到 64 并发时仍然会吃掉 **19.64 GiB**——在 H100 80G 跑 FP8 时，盲目把 `--max-num-seqs` 从 16 抬到 128 会直接把 KV 池挤干。

> **回到主线**：30 层 GDN 加第 1 层 PLE `short_conv` 虽然单页只有 61.5 MiB，但在 recipe 默认的 `align` 前缀缓存加 MTP `k=3` 下会放大 5.1 倍到 314.2 MiB/序列，设置 `--max-num-seqs` 时必须按这笔固定槽数留足显存。

---

# 第 4 章 · QSA 与原生 NVFP4 主 KV：源码走读与 5.938 KiB/tok 精确推导

10 层 QSA（层号 3, 7, 11, ..., 39）是全模型唯一随上下文长度线性增长的显存大头。vLLM 之所以能把 1M 单请求压到 5.94 GiB，是因为同时改写了主 KV 量化格式、Indexer 缓存布局和前向算子路径。

## 4.1 主 KV 的物理布局：`nvfp4_kv_cache_full_dim(256) = 144` 字节/头

打开 `vllm/utils/torch_utils.py:566-568` 与 `vllm/models/qwen4_exp/nvidia/qsa.py:454-456` [[3]](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/utils/torch_utils.py#L566)[[8]](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/qsa.py)，vLLM 对 NVFP4 KV cache 的存储字节定义成一行纯整数算术：

```python
def nvfp4_kv_cache_full_dim(head_size: int) -> int:
    return head_size // 2 + head_size // 16
```

拆解这行公式：
- `head_size // 2`：每两个 4-bit FP4（E2M1）数值打包进 1 个 `uint8` 字节，256 维占 **128 字节**；
- `head_size // 16`：每 16 个元素共享 1 字节 FP8（E4M3）块缩放因子（block scale），256 维有 16 个块，占 **16 字节**；
- 单个 K 头或 V 头合计 **144 字节**（`uint8` 视图），对比 BF16 的 $256 \times 2 = 512$ 字节，精确压缩比为 $512 / 144 = \mathbf{3.556\times}$（这就是 recipe 文案里写“about 3.6×”的精确出处）。

因为 Qwen4-35B-A3B 在训练期做了原生 NVFP4 KV 的量化感知训练（QAT），每层只有 2 个 KV 头、共 10 层 QSA，乘起来每 token 主 KV 为：
$$10 \times 2\text{ (K/V)} \times 2\text{ (heads)} \times 144\text{ B} = \mathbf{5,760\text{ B/token}}\text{（5.625 KiB/token）}$$

当 `kv_cache_spec.kv_quant_mode.is_nvfp4` 为真时，`nvidia/qsa.py:214-240` 会绕过常规 FlashInfer QSA 路径，切进专用的 `qsa_nvfp4_primts_attention`（prefill / 稀疏块选择）、`qsa_nvfp4_paged_attention`（decode）与 `qsa_store_nvfp4_cache`，并按 `qsa_nvfp4_max_workspace_size` 预留 `qsa_nvfp4_primts_workspace`。同时，`nvidia/qsa.py:96` 定义了 `Qwen4ExpQSAQKVIndexerLinear(MergedColumnParallelLinear)`，把按 TP 切分的 Q/gate、K、V 与全副本化的 Indexer Q/K 打包进**同一发 GEMM**，避免每层 QSA 多发射一次小矩阵乘。

## 4.2 双层 Indexer 缓存：`MLAAttentionSpec` 压缩块 + `QSARawKeyCache` 环形尾缓冲

只看 recipe 里的 `--attention-config.indexer_kv_dtype fp8`，容易误以为 Indexer 只有一块缓存。读 `vllm/models/qwen4_exp/common/qsa_indexer.py:665-974`（压缩比例与缓存大小计算落在第 971 行） [[4]](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/common/qsa_indexer.py) 会发现它实际上拆成两层协同工作：

1. **长期压缩 Indexer 缓存（随上下文线性增长）**：复用 `MLAAttentionSpec.tokens_per_state = compress_ratio = 4`，每 4 个 token 池化为 1 个 128 维 MQA Key（`indexer_kv_heads = 1`）。均摊到每 token：
   - FP8（`indexer_kv_dtype=fp8`）：$10 \times 1 \times 128 \times 1 / 4 = \mathbf{320\text{ B/token}}$（1M token 占 320 MiB = **0.3125 GiB**）；
   - BF16（`indexer_kv_dtype=bf16`）：$10 \times 1 \times 128 \times 2 / 4 = \mathbf{640\text{ B/token}}$（1M token 占 640 MiB = **0.625 GiB**）。
2. **短期未压缩环形尾缓冲 `QSARawKeyCache`（按请求固定，不随 1M 增长）**：位于 `common/qsa_indexer.py:908-950`，用于暂存尚未凑够 4 token 压缩组的尾部原始 key 以及 MTP 草稿尚未提交的 key。它的关键代码在 `get_block_size_alignment`（第 939–941 行）：
   ```python
   def get_block_size_alignment(self, vllm_config: VllmConfig) -> int:
       return next_power_of_2(self.compress_ratio + vllm_config.num_speculative_tokens)
   ```
   不开 MTP（`k=0`）时，每请求环形槽位为 `next_power_of_2(4 + 0) = 4`；开 MTP `k=3` 时为 `next_power_of_2(4 + 3) = 8` 槽/请求/层（10 层 × 8 × 128 × 1 B ≈ 10 KiB/请求，显存极小），但它会直接参与全局 KV block size 的最小公倍数（LCM）对齐，确保每个物理注意力块都能整除压缩组与环形尾。

## 4.3 三档 KV 精度精确对账（TP1）

把主 KV 与压缩 Indexer 相加，三档配置在 262K 与 1M 长度下的占用对比一目了然（`deploy_planner.py --scenario kv`）：

| 主 KV / Indexer | 主 KV (B/tok) | Indexer (B/tok) | 合计 (KiB/tok) | 262,144 tok (GiB) | 1,048,576 tok (GiB) | 相对全 BF16 |
|---|---|---|---|---|---|---|
| `bf16` / `bf16` | 20,480 | 640 | 20.625 | 5.156 | **20.625**（图记 20.63） | 100.0% |
| `fp8` / `fp8` | 10,240 | 320 | 10.312 | 2.578 | **10.312**（图记 10.31） | 50.0% |
| `nvfp4` / `fp8`（recipe 默认） | 5,760 | 320 | **5.938** | 1.484 | **5.938**（图记 5.94） | **28.8%** |

![原生 NVFP4 KV 加 FP8 Indexer 把 1M 单请求压到 5.94 GiB](assets/27-qwen4-35b-a3b-deploy/fig-03.svg)

注意一个常见误区：如果硬件不支持 SM90/SM100/SM120/SM121 的 NVFP4 QSA 内核（或者在 DGX Spark 上误用了旧版 `qwen4` 镜像而非 `nightly`），退回到 `--kv-cache-dtype fp8` 后，1M 单请求立刻从 5.94 GiB 涨到 10.31 GiB，单卡 1M 并发条数几乎腰斩。

> **回到主线**：`nvfp4_kv_cache_full_dim(256)=144` 字节/头与 4:1 FP8 Indexer 联手把 1M 单请求压缩到 5.938 GiB，再加上 `QSARawKeyCache` 环形尾缓冲无缝承接 MTP 草稿，这是单张 80 GB 卡能并发跑 4.5 条 1M 上下文的核心原因。

---

# 第 5 章 · 20.48B PLE n-gram 表与四级存储后端：为什么放主机 RAM 几乎不掉速

![Qwen4 推理热路径：四路 HC、异步 PLE 预取与双层 QSA Indexer](assets/27-qwen4-35b-a3b-deploy/fig-06.svg)

第 2 章拆出 PLE n-gram 表在 BF16 下占 40.96 GB（38.15 GiB）、在 FP8 下占 20.48 GB（19.07 GiB）。把一张 20–41 GB 的权重表放进主机内存，直觉上会担心 PCIe 成为瓶颈；读完 `vllm/models/qwen4_exp/nvidia/model.py:287-291, 610` 与 `nvidia/ngram_embedding.py:73-494` [[9]](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/model.py)[[10]](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/ngram_embedding.py) 就会明白为什么这套设计跑得飞快。

## 5.1 哈希布局与 Layer 1 异步预取

- **质数模表布局**（`nvidia/ngram_embedding.py:275-345`）：`Qwen4ExpNGramEmbedding` 用 `_splitmix64` 和 `_nth_prime_after` 为 bigram 与 trigram 的 16 个哈希头（`heads_per_ngram=8`，`(3-1)×8=16`）各自构造互质哈希表段，总计 10,000,000 行基准（按 512 对齐）。
- **每 token 传输量极小**：不管表本身是 20 GB 还是 41 GB，decode 阶段单个 token 只需取 16 个头对应的一行向量（最终维 2,048，FP8 约 2 KiB、BF16 约 4 KiB）。即使 batch=64，单步总 PCIe 读取量也不到 256 KiB，在 PCIe Gen5 x16（64 GB/s）上传输只需微秒级。
- **提前一层发起异步预取**（`nvidia/model.py:288, 610`）：由于 `ple_layer_ids = [2]`，vLLM 在 `(layer_idx + 1) in ple_layer_ids`（也就是第 1 层运行期间）调用 `_start_layer_ple_prefetch` → `ngram_embedding.start_prefetch(ngram_ids)`，把主机 RAM 的异步取行和第 1 层 GDN + MoE 的 GPU 计算完全重叠，等执行流走到第 2 层时直接 `finalize_prefetch` 拿到结果。

## 5.2 四级存储后端与多 DP 内存爆炸陷阱

`nvidia/ngram_embedding.py:440-466` 按配置与硬件能力自动在四个后端之间路由：

| 后端类 | 触发条件 | 主机 RAM 占用 | 适用场景与限制 |
|---|---|---|---|
| `Qwen4ExpPLEPinnedHostEmbedding` | **默认**（单机单实例或未开 DP 共享） | 每进程 1 份（FP8 19.07 GiB / BF16 38.15 GiB） | `is_uva_available()` 时走 UVA 零拷贝；若环境不支持 UVA（第 451–455 行日志告警），自动降级为 host staging copy |
| `Qwen4ExpPLESharedHostEmbedding` | `engram_config.dp_shared_memory=True` | **整机共享 1 份**（复用 DeepSeek-V4.1 的 `DPSharedEngramStorage`） | 8 卡 DP8 必开：BF16 从 **305.2 GiB** 压回 **38.15 GiB**，FP8 从 **152.6 GiB** 压回 **19.07 GiB** |
| `Qwen4ExpPLEDiskOffloadEmbedding` | `engram_config.disk_offload=True` | 近乎 0 常驻（依赖 OS page cache） | 通过 `bind_file_shards()` 直接按行 `_read_rows` 读 safetensors 分片；**限制**：第 111–116 行写死不支持 RL 权重热重载（weight reload），且只能按磁盘原生 dtype 读行 |
| `Qwen4ExpPLEPoolEmbedding` | 显式要求全放 GPU 显存 | 0 主机 RAM | 仅在 B300 288G 等显存极度富余且主机 RAM 紧张的卡上考虑 |

特别注意 **DGX Spark（GB10，128 GB 统一内存）**：CPU 与 GPU 共用同一池 128 GB LPDDR5x，把 19.07 GiB FP8 n-gram 放在“主机 RAM”并不会凭空变出额外显存，它依然从 128 GB 总额里扣。所以 recipe 专门给 DGX Spark 加上 `--gpu-memory-utilization 0.75`（留 25% ≈ 32 GB 给 19.07 GiB n-gram + Linux OS + 驱动页表）。

> **回到主线**：单步微秒级的查表量加上 Layer 1 异步预取让 pinned RAM + UVA 几乎零开销；但在多 DP 部署时务必打开 `SharedHost` 防止主机内存 8 倍膨胀，而在统一内存的 DGX Spark 上必须压低 `--gpu-memory-utilization` 到 0.75 给主机侧留余量。

---

# 第 6 章 · 十二种配置排在一起：单卡分账与 1M 长上下文真实边界

把前面 4 章的所有公式放进 `27-qwen4-35b-a3b-deploy/deploy_planner.py`，统一按 `TP1、seqs=16、MTP k=3、align 模式、NVFP4 主 KV + FP8 Indexer`（每 1M token 占 5.938 GiB，每序列固定状态 314.2 MiB，16 并发状态池 4.91 GiB，激活与 CUDA Graph 其他预留约 2.52 GiB）算出 12 种常见卡型的精确落点（全部为估算，不替代上机日志核对）：

## 6.1 单卡逐项拆账示范：1×H100 80G 跑官方 FP8

以最常见的单卡 H100 80G（79.11 GiB 实测可用总显存，`--gpu-memory-utilization 0.90`）为例，每一笔显存怎么扣得一清二楚：

```text
单卡显存预算（79.11 × 0.90）             = 71.20 GiB
  - GPU 常驻权重（FP8，含视觉+MTP）       - 36.95 GiB
  - CUDA 上下文 + 激活 + CUDA Graph（估） -  2.52 GiB
  - GDN + PLE 状态池（16 × 314.2 MiB）    -  4.91 GiB
  = 剩余可用 KV 池（估算）                = 26.82 GiB
主机内存另需（pinned RAM，UVA）           = 19.07 GiB（另留 OS/缓冲 ≥12 GiB）
每 token KV+Indexer（NVFP4+FP8）          = 6,080 B（5.938 KiB）
估算 KV 容量                              = 4,736,176 token（262K 约 18.1 条，1M 约 4.5 条）
```

如果把 H100 80G 换成官方 BF16（GPU 权重 67.69 GiB），权重加状态池加其他开销合计 75.12 GiB，超出 71.20 GiB 预算 **−3.92 GiB**，根本起不来——这与 recipe 给 BF16 标 `vram_minimum_gb: 88` 的门槛严丝合缝。

## 6.2 十二种硬件配置总表与消费卡反例

![NVFP4 主 KV 让单卡 1M 并发从 PRO 6000 BF16 的 1.7 条拉到 B300 的 33.1 条](assets/27-qwen4-35b-a3b-deploy/fig-07.svg)

| 配置（TP1, `seqs=16`, MTP `k=3`, `align`） | GPU 权重 (GiB) | 主机 PLE (GiB) | 剩余 KV 池 (GiB) | 估算 KV token | 1M 并发条数 | 结论 |
|---|---|---|---|---|---|---|
| `1×RTX 5090 32G` FP8 (`nvfp4` KV) | 36.95 | 19.07 | −16.12 | 0 | 0.0 | **放不下**（权重超整卡显存） |
| `1×RTX 5090 32G` 社区 NVFP4 (`nvfp4` KV) | 24.57 | 19.07 | −3.74 | 0 | 0.0 | **放不下**（16 并发 MTP 挤爆） |
| `1×L40S 48G` FP8 (`fp8` KV，无原生 NVFP4) | 36.95 | 19.07 | −4.42 | 0 | 0.0 | **放不下**（需缩 `seqs=4` 或关 MTP） |
| `1×H100 80G` BF16 (`nvfp4` KV) | 67.69 | 38.15 | −3.92 | 0 | 0.0 | **放不下**（recipe 门槛 88 GB） |
| `1×H100 80G` FP8 (`nvfp4` KV) | 36.95 | 19.07 | **26.82** | 4,736,176 | 4.5 | **可起（1M 起点）** |
| `1×RTX PRO 6000 96G` BF16 (`nvfp4` KV) | 67.69 | 38.15 | **10.38** | 1,832,571 | 1.7 | **可起（1M）** |
| `1×RTX PRO 6000 96G` FP8 (`nvfp4` KV) | 36.95 | 19.07 | **41.12** | 7,261,765 | 6.9 | **可起（1M 性价比甜点）** |
| `1×DGX Spark GB10 128G` FP8 (`gmu=0.75`) | 36.95 | 19.07（同 UMA） | **44.87** | 7,924,024 | 7.6 | **可起（1M，受 0.273 TB/s 带宽限速）** |
| `1×H200 141G` BF16 (`nvfp4` KV) | 67.69 | 38.15 | **51.24** | 9,048,540 | 8.6 | **可起（1M，BF16 主力卡）** |
| `1×H200 141G` FP8 (`nvfp4` KV) | 36.95 | 19.07 | **81.98** | 14,477,734 | 13.8 | **可起（1M 高并发）** |
| `1×B200 180G` BF16 (`nvfp4` KV) | 67.69 | 38.15 | **85.39** | 15,080,391 | 14.4 | **可起（1M）** |
| `1×B300 288G` FP8 (`nvfp4` KV) | 36.95 | 19.07 | **196.82** | 34,758,739 | 33.1 | **可起（1M 超大池）** |

![单卡 H100 跑 FP8 还能留 26.82 GiB 给 KV，够 4.5 条 1M 请求](assets/27-qwen4-35b-a3b-deploy/fig-04.svg)

这张总表直接把“消费卡能不能用 vLLM 跑 Qwen4”说死：
- **RTX 4090 24G / RTX 5090 32G**：官方 FP8 仅 GPU 主干就占 36.95 GiB，4090 与 5090 物理上就装不下；即便换社区 NVFP4（24.57 GiB），在 vLLM 默认 16 并发 + `align` + MTP `k=3` 口径下仍缺 3.74 GiB。32 GB 消费卡跑 Qwen4-35B-A3B 应走 **SGLang（SGL-26，NVFP4 + PLE 主机卸载 + 关 RadixCache 限 4 并发）** 或 **llama.cpp（LCPP-23，UD-Q4_K_M + `--lazy-mode auto`）**。
- **L40S 48G（Ada SM89）**：没有原生 NVFP4 硬件支持，FP8 权重 36.95 GiB + 16 并发 MTP 状态 4.91 GiB + 其他 2.52 GiB 超出 48G × 0.90 预算 −4.42 GiB；只有在把 `--max-num-seqs` 压到 4、关 prefix caching 或关 MTP 并退回 `--kv-cache-dtype fp8` 后才能勉强起服跑短上下文，不是 1M 场景的合理选型。

> **回到主线**：在 vLLM 里跑 Qwen4-35B-A3B，**80 GB（H100 FP8）是 1M 上下文单卡真起点，96 GB（RTX PRO 6000）与 141 GB（H200）才开始放得下 BF16**；32 GB 及以下消费卡不要硬套 vLLM recipe，直接换 SGLang 或 llama.cpp。

---

# 第 7 章 · 全平台 Recipe 对照与三套引擎选型

vLLM 的 `recipes/models/Qwen/Qwen4-35B-A3B.yaml`（2026-12-08 更新）覆盖了四条硬件线，各自有完全不同的量化和内核开关，不能互相照抄 [[5]](https://github.com/vllm-project/vllm/blob/6f7845a963/recipes/models/Qwen/Qwen4-35B-A3B.yaml)。

## 7.1 四条硬件线的标准启动命令

**1. NVIDIA Hopper / Blackwell 主力配方（H100 / H200 / RTX PRO 6000 / B200 / B300，FP8）**：

```bash
export VLLM_USE_RUST_FRONTEND=1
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

要点：`--max-model-len auto` 会在 KV 池够时自动开满 1,048,576，不够时按实际 KV 池向下收敛并在启动日志打印；`--disable-flashinfer-autotune` 缩短冷启动耗时，压极限 prefill 吞吐时可去掉；使用 pip nightly 首次启动前建议先跑 `flashinfer download-kernels`，并给 `VLLM_ENGINE_READY_TIMEOUT_S=3600`。

**2. DGX Spark GB10（128 GB 统一内存，SM121）**：
- 必须用 `vllm/vllm-openai:nightly` 镜像（`qwen4` 标签旧镜像缺 SM121 NVFP4 QSA，若只能用旧镜像须改 `--kv-cache-dtype fp8`）；
- 必加 `--gpu-memory-utilization 0.75` 给共享主机 RAM 里的 19.07 GiB PLE 表与 OS 留出余量；
- 视觉编码器需要 **R595+** 驱动（CUDA 13.2 PTX），旧驱动报 PTX unsupported 时加 `--language-model-only` 先跑纯文本；
- 首次下载后起服超时（>600 s）设 `VLLM_ENGINE_READY_TIMEOUT_S=1800` 或先清系统 page cache。

**3. AMD MI350X / MI355X（ROCm，MXFP4 + `--monokernel`）**：
- 使用 `vllm/vllm-openai-rocm:qwen4`，设 `VLLM_ROCM_USE_AITER=1`；
- BF16 checkpoint 在加载期通过 `--quantization mxfp4 --quantization-config '{"linear":{"activation":null,"weight":null}}'` 只把路由专家转成 MXFP4、保留注意力与其他线性层 BF16；FP8 checkpoint 则传 `--quantization-config '{"moe":"mxfp4"}'` 重压路由专家；
- MTP 额外打开 `"draft_lm_head_quantization":"fp8"`；
- 加 **`--monokernel`**（`vllm/models/qwen4_exp/amd/specialized_decode/`）：把 ≤16 行（如 4 条并发请求 × MTP `k=3`）的 decode 步合并为持久 kernel 发射，recipe 记录在 **c=1 下每步 decode 延迟下降 22%**，更大 batch 和 prefill 自动回落常规路径，因此可常驻开启。

**4. 昇腾 Atlas 800I A2/A3/A5 与真武 M890 / 810E**：
- 昇腾 A2（910B）用 `quay.io/ascend/vllm-ascend:qwen4-35b-a3b` 跑 `Eco-Tech/Qwen4-35B-A3B-w4a8`，配 `--tensor-parallel-size 2 --enable-expert-parallel --engram-config '{"cpu_offload":true,"dp_shared_memory":false}'`；
- 真武 M890 单卡 TP1 跑 BF16/FP8，810E 用 TP2 + EP 跑 BF16，二者均设 `VLLM_ENGINE_READY_TIMEOUT_S=3600`。

## 7.2 同一模型跨三套引擎怎么选

![三套引擎各有所长：vLLM 省 KV，SGLang 拼吞吐，llama.cpp 省内存](assets/27-qwen4-35b-a3b-deploy/fig-05.svg)

| 选型场景 | 优先引擎 | 决定性原因 |
|---|---|---|
| 单卡 80–288 GB 跑 256K–1M 超长上下文 | **vLLM**（本篇） | 唯一主干原生支持 NVFP4 主 KV（5.625 KiB/tok）+ FP8 Indexer，1M 单流仅 5.94 GiB |
| 96 GB PRO 6000 / 32 GB RTX 5090 拼高吞吐或短中上下文 | **SGLang**（SGL-26） | NVFP4 + DFlash2（PRO 6000 ShareGPT c=32 实测 1,757.2 tok/s）、5090 248.74 tok/s、BF16 GDN 状态省一半 |
| 24–32 GB 本地消费卡、Mac 或主机 RAM 受限 | **llama.cpp**（LCPP-23） | `--lazy-mode auto` 把 10.73–20.27 GiB PLE 留在 SSD mmap 不占 RAM/VRAM，支持 `-ot` 按层卸载 MoE 专家 |

> **回到主线**：NVIDIA Hopper/Blackwell 吃透 NVFP4 KV、AMD MI35x 吃透 MXFP4 + `--monokernel`、DGX Spark 避开 SM121 旧镜像与驱动坑；超出 vLLM 擅长区（如 32 GB 卡或高并发 DFlash2）时直接按三引擎分工切走，不硬扛。

---

# 第 8 章 · 内置 MTP（`k=3`）：多流零拷贝直喂、IndexShare 与 `/metrics` 核对

Qwen4-35B-A3B checkpoint 自带 1 层全注意力 MTP（`mtp_num_hidden_layers=1`，`mtp_use_dedicated_embeddings=false`，共享主干词表与 `lm_head`；2026-12-07 官方专门更新过一版 MTP 权重提升生成速度）。在 vLLM 里开启不需要下载第二份模型，但必须搞清它在源码里做的两项专门优化与观测方式。

## 8.1 源码里的两处巧思：`nvidia/model.py` 与 `nvidia/mtp.py`

1. **零拷贝多流 `[T, hc_count * H]` 直喂草稿层**（`nvidia/model.py:574-586, 753-759` 与 `nvidia/mtp.py:5-13` [[9]](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/model.py)[[11]](https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/mtp.py)）：常规模型的 MTP 模块需要把 `[T, H]` 隐状态与新 token embedding 拼接后过一层 `Linear(2H, H)` 再投影回主干维度。Qwen4 主干走 4 路 Hyper-Connections，在最后一层聚合之前天然持有 `[T, 4*H]`（宽 8,192）的多流隐状态；vLLM 零额外计算地把这份多流张量直接保留并传给 `Qwen4ExpMTP`，后者前向完再把更新后的 `[T, 4*H]` 传给下一个草稿步，既省了投影开销，又保住了多分支残差信息。
2. **`index_share_for_mtp_iteration: true`**（`nvidia/mtp.py:227-230`）：MTP 层本身是稀疏全注意力，如果连猜 3 个草稿 token 时每步都重新跑一遍 QSA Indexer 选 top-512 块，投机增益会被 Indexer 吃掉大半。打开 `index_share_for_mtp_iteration` 后，草稿迭代直接复用主干/draft-extend 算好的 QSA top-k 块索引，免去每步重复跑 Indexer。

## 8.2 代价账与 `/metrics` 接受率实算

开启 `k=3` 的显存代价有两笔：
- 独立 MTP 权重：FP8 占 **0.85 GiB**（0.91 GB），BF16 占 **1.60 GiB**（1.72 GB）；
- GDN + PLE 状态槽增幅：`align` 模式下单序列从 `k=0` 的 123.0 MiB 增至 **314.2 MiB**（**+191.2 MiB/序列**）。

上线后怎么确认 MTP 真的赚回了这笔显存？不要看客户端主观体感，按 `VLLM-25` 同款方法在压测前后各抓一次 Prometheus `/metrics` 快照，用 `27-qwen4-35b-a3b-deploy/bench_checks.py` 算计数器差值：
$$\text{acceptance\_rate} = \frac{\Delta \text{vllm:spec\_decode\_num\_accepted\_tokens\_total}}{\Delta \text{vllm:spec\_decode\_num\_draft\_tokens\_total}}, \quad \text{mean\_accept\_len} = 1 + k \cdot \text{acceptance\_rate}$$

如果业务是代码补全、结构化 JSON 或长文档摘录，平均接受长度通常能稳在 2.5–3.5（`k=3` 理论满值为 4.0）；若是高温度创意写作、接受率掉到 0.3 以下，MTP 的草稿校验与额外状态槽反而拖慢高并发吞吐，应果断去掉 `--speculative-config`。

> **回到主线**：MTP `k=3` 借多流零拷贝直喂和 `index_share_for_mtp_iteration` 把草稿开销压到最低，但每序列要多付 191.2 MiB 状态池；上线后必须拿 `/metrics` 前后快照核实真实接受率，不凭感觉开。

---

# 第 9 章 · 单流 Decode 带宽理论墙、原生分词器与业务接口

MoE 模型的单流 decode（`batch=1`）和稠密模型一样受显存带宽限制，但每生成一个 token **不是读完整份 39.68 GB / 72.69 GB 权重**，而是只读：
- 全部常驻非专家层（`embed_lm_head`、30 层 GDN、10 层 QSA、HC、共享专家、router 等，BF16 保持约 5.65 GB，不含视觉塔与主机 PLE）；
- 加上每层 256 个路由专家里被激活的 **8 个**（占全部路由专家的 $8 / 256 = 1/32$：FP8 下 $32.22 / 32 \approx 1.01\text{ GB}$，BF16 下 $64.42 / 32 \approx 2.01\text{ GB}$）；
- 再加上每步单请求小量激活读写、GDN 状态（61.5 MiB）与 10 层 QSA 被选中的 2,048 token NVFP4 KV（约 12 MiB）。

在 `deploy_planner.py --scenario decode` 中，按工程保守读取量（FP8 单步读约 **4.5 GB**，BF16 单步读约 **6.1 GB**，已扣去 `embed_tokens` 查单行不扫整张词表、留足 `lm_head` + 活跃专家 + GDN/QSA + 状态读取）算出 6 种卡型的单流 decode 理论带宽上限：

![按 4.5 GB 激活读量估算，DGX Spark 带宽墙仅 61 tok/s，B200 达 1,778 tok/s](assets/27-qwen4-35b-a3b-deploy/fig-08.svg)

| 卡型 | 显存带宽 (TB/s) | FP8 理论上限 (~4.5 GB 读) | BF16 理论上限 (~6.1 GB 读) | 实测预期区间（30%–65% 折损，未开 MTP） |
|---|---|---|---|---|
| DGX Spark GB10 128G (UMA) | 0.273 | **61 tok/s** | 45 tok/s | 18–40 tok/s |
| RTX 5090 32G / RTX PRO 6000 96G | 1.792 | **398 tok/s** | 294 tok/s | 120–259 tok/s |
| H100 80G SXM | 3.350 | **744 tok/s** | 549 tok/s | 223–484 tok/s |
| H200 141G SXM | 4.800 | **1,067 tok/s** | 787 tok/s | 320–694 tok/s |
| B200 180G SXM | 8.000 | **1,778 tok/s** | 1,311 tok/s | 533–1,156 tok/s |

这张表把两件事讲透了：
1. **DGX Spark 容量大但带宽窄**：虽然它靠 128 GB 统一内存放得下 7.6 条 1M 请求，但 0.273 TB/s 的 LPDDR5x 带宽决定了它天生是单用户开发调试机，单流速度永远追不上 1.792 TB/s 的 RTX PRO 6000 或 4.8 TB/s 的 H200。
2. **为什么实际速度只有理论上限的 30%–65%（而 MTP 能反超理论上限）**：MoE 每层 `moe_intermediate_size=512` 极窄，batch=1 时的 8 专家小 GEMM、30 层 GDN 串行递推和 kernel launch 延迟吃掉大量有效带宽；但一旦打开 MTP `k=3`，一次权重扫描能同时校验 4 个 token，只要平均接受长度达到 3.0，单流有效输出速度就能乘以 ~2.5×，甚至越过单 token 读权重的理论天花板。

> **回到主线**：单流 decode 看的是“激活读量 ÷ 显存带宽”，而不是总参数量；选 DGX Spark 买的是 128 GB 统一内存容量，选 H200 / B200 / PRO 6000 买的才是带宽与 MTP 并发扩展空间。

---

## 9.1 原生 `tiktoken` 分词器、思考四档、采样参数与多模态

服务拉起来以后，业务联调阶段最常出问题的是客户端参数，而不是 GPU 内核 [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)[[5]](https://github.com/vllm-project/vllm/blob/6f7845a963/recipes/models/Qwen/Qwen4-35B-A3B.yaml)。

### 原生 `tiktoken` 分词器与 `--trust-remote-code`

Qwen4 仓库自带参考实现 `Qwen4Tokenizer`（底层依赖 `tiktoken`），必须传 `--trust-remote-code` 加载。它与 `tokenizer-compat/` 下仅作向后兼容的 Jinja 模板有一个容易忽略的差别：**参考分词器在 token ID 层严格区分控制 token 与普通文本**，而 Jinja 模板只保证格式化后的字符串相同，切出来的 token ID 可能不一致，从而拉低工具调用和思考分隔的准确率。因此 vLLM 启动时不要覆盖 `--chat-template` 去硬塞旧模板，直接走 `--tool-call-parser qwen4 --reasoning-parser qwen4`（Rust 前端 `VLLM_USE_RUST_FRONTEND=1` 与 Python 前端均已支持）。

### 思考控制四档与两套官方采样参数

Qwen4 默认以 `reasoning_effort="high"` 且 `preserve_thinking=True` 运行，支持四档调节：

| 档位 | vLLM OpenAI 请求写法 | 适用任务 | 注意事项 |
|---|---|---|---|
| `xhigh` | `"reasoning_effort": "xhigh"` | 复杂架构设计、长链排障、高难编码 | 思考 token 最长，优先配高 `max_tokens` |
| `high`（默认） | 省略或 `"high"` | 常规推理与多轮 Agent | 简单问题模型仍可能自行跳过思考直接作答 |
| `low` | `"reasoning_effort": "low"` | 轻量问答、低延迟交互 | **多轮 Agent 反例**：HF 卡明确指出压低 effort 可能因分析不足导致失败重试，反而增加总耗时和总 token |
| 关思考 | **`"reasoning_effort": "none"`** | 分类、抽取、低延迟工具路由 | **vLLM 陷阱**：HF 卡写 `"off"`，SGLang 兼容 `"off"`/`"none"`，但 **vLLM 必须传 `"none"`** |

两套官方采样参数也不要混用：
- **开思考（Thinking Mode）**：`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`；
- **关思考（Non-thinking Mode）**：`temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`（注意 `presence_penalty=1.5` 用来压制非思考模式下的重复循环）。

### 视觉多模态口径

Qwen4-35B-A3B 内置 27 层 `qwen4_moe_vision`（`patch_size=16`, `spatial_merge_size=2`, `hidden_size=1152`, `out_hidden_size=2048`），OpenAI 接口直接传标准 `image_url` 内容块即可。纯文本服务可加 `--language-model-only` 省 0.83 GiB 显存并跳过视觉塔初始化（在 DGX Spark 旧驱动上这也是临时绕过 PTX 报错的手段）。做图表 OCR / 密集界面理解时，模型卡基准（ChartoGraphy）使用 `min_pixels = 4096 × 32 × 32`，调高分辨率前记得把额外图像 token 计入请求长度。

> **回到主线**：接通业务前务必盯死三件事——保留原生 `tiktoken` 分词与 `qwen4` 双 parser、在 vLLM 里用 `"none"`（不是 `"off"`）关思考，以及把思考与非思考两套采样参数分开配置。

---

# 第 10 章 · 动手实验、日志核对与六类高频故障排障

## 10.1 不需要 GPU 的 CPU 练习

在本地或 Colab 直接跑完 10 场景规划器和 17 个单元测试，核对每笔字节公式：

```bash
cd 27-qwen4-35b-a3b-deploy
python3 -m unittest test_deploy_planner -v
python3 deploy_planner.py --scenario all
python3 deploy_planner.py --scenario mem --gpu h100 --quant fp8 --kv nvfp4 --seqs 16 --mtp 3
python3 commands.py --gpu h200 --quant fp8
python3 commands.py --gpu dgxspark --quant fp8
```

`--scenario all` 的完整输出已固化在 `27-qwen4-35b-a3b-deploy/results/sim.txt`，且单测 `test_sim_txt_matches_planner` 会逐字比对，防止公式修改后文档与代码脱节。

## 10.2 起服与启动日志必看 7 行

用 `serve.sh` 起服后，在放开线上流量前，逐行核对启动日志里的这 7 个信号（和离线 `deploy_planner.py` 对账）：

1. **权重常驻量**：日志里的 `Model loading took ... GiB` 应贴近 FP8 **36.95 GiB** 或 BF16 **67.69 GiB**（而非磁盘总大小 56.03 / 105.84 GiB）；若接近总大小，说明 PLE 表没有卸载到主机 RAM。
2. **PLE 后端与 UVA 确认**：检查 `Qwen4ExpNGramEmbedding` 日志中的 `weight_device=cpu, pinned=True`；如果出现 `UVA is unavailable; staging the CPU-offloaded PLE rows from host RAM`，说明容器或内核未开启 UVA，需检查 `--ipc=host` 与驱动配置。
3. **有效最大上下文**：`--max-model-len auto` 最终打印的 `max_model_len` 是否达到 `1048576`；若被自动调低，说明 `gpu_memory_utilization`、并发数或 KV 精度没留出至少 5.94 GiB 净 KV 池。
4. **KV 池与块对齐**：核对 `Available KV cache memory` 与 `deploy_planner.py --scenario mem` 估算值（通常偏差在 ±2 GiB 以内，取决于 CUDA Graph 捕获档位），确认主 KV dtype 显示 `nvfp4`、Indexer 显示 `fp8`。
5. **MTP 加载与 IndexShare**：确认日志加载 `Qwen4ExpMTP`、`num_speculative_tokens=3` 且无 `index_share_for_mtp_iteration` 回退告警。
6. **Parser 就绪**：确认 `--tool-call-parser qwen4` 与 `--reasoning-parser qwen4` 均绑定成功，没有静默落回纯文本输出。
7. **宿主机内存余量**：起服稳态后在宿主机执行 `free -h`，确认可用内存仍留有 ≥12 GiB 给操作系统与请求缓冲，避免高并发触发 Linux OOM Killer。

## 10.3 冒烟、压测与 `/metrics` 接受率脚本

服务就绪后运行 `bench.sh`（自动执行关思考/开思考/工具调用冒烟、抓取 `/metrics` 前快照、`vllm bench serve` 压测、抓取 `/metrics` 后快照并交 `bench_checks.py` 算真实接受率）：

```bash
MODEL=Qwen/Qwen4-35B-A3B-FP8 PORT=8000 ./serve.sh
URL=http://127.0.0.1:8000 ./bench.sh
```

## 10.4 六类高频踩坑排查表

| 现象 | 根因 | 处理办法 |
|---|---|---|
| 首次 pip 启动报 `engine input registration timed out after 600s` | Blackwell / Hopper 首次 JIT 编译 FlashInfer 内核超时（GB200 recipe 实测需 460 s+） | 设 `VLLM_ENGINE_READY_TIMEOUT_S=3600`，提前跑 `flashinfer download-kernels`；二次启动复用缓存 |
| DGX Spark 报 `the provided PTX was compiled with an unsupported toolchain` | 视觉塔 FlashAttention 无 GB10 预编译二进制，需驱动 JIT 编译 CUDA 13.2 PTX | 升级至 **R595+** 驱动，或纯文本场景加 `--language-model-only` 跳过视觉塔 |
| DGX Spark 使用 `vllm/vllm-openai:qwen4` 报 NVFP4 QSA 不支持 | `qwen4` 标签镜像早于 SM121 NVFP4 QSA 合入 | 换用 `vllm/vllm-openai:nightly` 镜像，或临时回退 `--kv-cache-dtype fp8` |
| DGX Spark 起服 600 s 超时或运行中系统卡死 | 128 GB 统一内存里 page cache 挤占或 `gmu=0.90` 把主机 PLE 挤爆 | 设 `--gpu-memory-utilization 0.75`、`VLLM_ENGINE_READY_TIMEOUT_S=1800`，起服前按 NVIDIA 文档清 page cache |
| 8 卡 DP 部署宿主机直接 OOM 被杀 | 未开 `SharedHost`，每 DP rank 各自在主机 RAM 加载一份 19.07 / 38.15 GiB PLE 表（DP8 达 152.6 / 305.2 GiB） | 开启 `engram_config.dp_shared_memory=True` 切到 `Qwen4ExpPLESharedHostEmbedding` |
| 客户端传 `reasoning_effort="off"` 但模型照常输出长思考链 | vLLM OpenAI 接口只识别 `"none"` 作为关思考值，不识别 HF 文档里的 `"off"` | 改为 `"reasoning_effort": "none"` 并切到 Non-thinking 采样参数（`temp=0.7, top_p=0.80, presence_penalty=1.5`） |

## 10.5 上线前十条核对清单

1. **版本门禁**：确认使用 `vllm/vllm-openai:qwen4`（DGX Spark 用 `nightly`）或 `vllm>=0.36.0` nightly wheel，不要用 `v0.35.0` 正式版硬跑。
2. **显存与主机 RAM 双账**：FP8 留 ≥48 GB 显存 + ≥32 GB 主机 RAM（含 19.07 GiB PLE）；BF16 留 ≥88 GB 显存 + ≥56 GB 主机 RAM（含 38.15 GiB PLE）。
3. **多 DP 必开共享内存**：DP > 1 时启用 `dp_shared_memory=True`，防止主机内存按 DP 数线性爆炸。
4. **KV 精度确认**：Hopper / Blackwell 显式传 `--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8`；确认启动日志没有回退到 FP8/BF16。
5. **并发与状态池配平**：按 `314.2 MiB/序列 × max_num_seqs`（TP1, `align`, MTP `k=3`）预留固定状态池，不要在 80 GB 卡上把 `--max-num-seqs` 设得过大。
6. **超时与预热**：首次启动设 `VLLM_ENGINE_READY_TIMEOUT_S=3600`（DGX Spark ≥1800）并预拉 `flashinfer download-kernels`。
7. **分词器与 Parser**：保留 `--trust-remote-code --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4`，不要覆盖 `--chat-template`。
8. **业务端思考与采样**：关思考传 `reasoning_effort="none"`；思考/非思考采样参数分开封装，多轮 Agent 不要盲目降到 `low`。
9. **视觉按需开关**：纯文本业务加 `--language-model-only` 省 0.83 GiB 显存并规避旧驱动 PTX 问题。
10. **MTP 验收闭环**：用 `bench_checks.py` 对压测前后 `/metrics` 算真实接受率，接受率偏低时下线 `--speculative-config` 释放每序列 191.2 MiB 状态池。

> **回到主线**：把 6 类高频故障和 10 条上线前检查逐一钉死，Qwen4-35B-A3B 在 vLLM 里的显存、主机 RAM、NVFP4 KV、MTP 与业务接口五条线才算全部闭环。

---

# 诚实清单（边界与未实测项）

- **本地未在真机 GPU 集群复测**：本机无 Hopper/Blackwell/MI35x GPU，`deploy_planner.py`、`commands.py`、`bench_checks.py` 与 17 个单元测试全部在 CPU 上实跑通过；所有容量、KV token 数与单流带宽上限均为按源码公式与 safetensors 实测字节推导的「估算」，启动前仍须以 `Available KV cache memory` 真实日志为准。
- **上游硬件验证状态来自 2026-12-08 recipe**：H100/H200/B200/B300/GB200/PRO 6000/DGX Spark/MI350X/MI355X/M890/810E 的支持状态、GB200 的 460 s 启动记录与 AMD `--monokernel` 的 −22% 单流步延迟降幅均转引自 `recipes/models/Qwen/Qwen4-35B-A3B.yaml`，未自行重测。
- **激活与 CUDA Graph 预留为固定经验项**：`deploy_planner.py` 中 `other = 2.52 GiB` 为经验近似，不同 `--max-num-batched-tokens` 和 CUDA Graph 捕获档位会带来 ±1–2 GiB 浮动。
- **vLLM `0.36.0` 正式版尚未发布**：截至 2026-12-11 仍须依赖 nightly wheel 或 `vllm/vllm-openai:qwen4` 镜像，部分命令行参数名称在正式版发布时可能微调。

# 修订记录

| 日期 | 版本 | 说明 |
|---|---|---|
| 2026-12-11 | v1.0 | 初版发布，锚定 Qwen4-35B-A3B（`c93e56b887`）与 vLLM 主干 `6f7845a963`（`v0.35.0` / `0.36` nightly），配套 10 场景 CPU 规划器与 17 单测 |
| 2026-12-12 | v2.0 | 对齐 VLLM-25 深度与结构全面扩写至 10 章、8 张图：补齐 11 项 safetensors 逐张量拆账、Hyper-Connections 多流、`nvidia/qsa.py` + `common/qsa_indexer.py` + `nvidia/ngram_embedding.py` + `nvidia/mtp.py` 源码走读、四平台 recipe、12 配置总表、原生分词器与 6 类故障排障 |

# 参考文献

[1] Qwen. Qwen4-35B-A3B 模型卡（`c93e56b887`，2026-12-03 发布 / 2026-12-07 MTP 更新）. Hugging Face <https://huggingface.co/Qwen/Qwen4-35B-A3B>

[2] Qwen. Qwen4-35B-A3B-FP8 模型卡（`96ea0a8503`）. Hugging Face <https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8>

[3] vllm-project/vllm. `vllm/utils/torch_utils.py:566` (`nvfp4_kv_cache_full_dim`, commit `6f7845a963`). GitHub <https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/utils/torch_utils.py#L566>

[4] vllm-project/vllm. `vllm/models/qwen4_exp/common/qsa_indexer.py` (`QSARawKeyCache` 与压缩 Indexer, `6f7845a963`). GitHub <https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/common/qsa_indexer.py>

[5] vllm-project/vllm. `recipes/models/Qwen/Qwen4-35B-A3B.yaml` (`6f7845a963`, 2026-12-08). GitHub <https://github.com/vllm-project/vllm/blob/6f7845a963/recipes/models/Qwen/Qwen4-35B-A3B.yaml>

[6] Qwen. `Qwen/Qwen4-35B-A3B` `config.json` (`c93e56b887`). Hugging Face <https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json>

[7] RadixArk. `RadixArk/Qwen4-35B-A3B-NVFP4` (`b5e5f103d0`). Hugging Face <https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4>

[8] vllm-project/vllm. `vllm/models/qwen4_exp/nvidia/qsa.py` (`Qwen4ExpQSAQKVIndexerLinear` 与 NVFP4 PrimTS 路径, `6f7845a963`). GitHub <https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/qsa.py>

[9] vllm-project/vllm. `vllm/models/qwen4_exp/nvidia/model.py` (Hyper-Connections 多流与 `_start_layer_ple_prefetch`, `6f7845a963`). GitHub <https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/model.py>

[10] vllm-project/vllm. `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` (四级 PLE 存储后端与 `splitmix64` 哈希布局, `6f7845a963`). GitHub <https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/ngram_embedding.py>

[11] vllm-project/vllm. `vllm/models/qwen4_exp/nvidia/mtp.py` (多流直喂与 `index_share_for_mtp_iteration`, `6f7845a963`). GitHub <https://github.com/vllm-project/vllm/blob/6f7845a963/vllm/models/qwen4_exp/nvidia/mtp.py>

[12] vLLM Recipes. Qwen4-35B-A3B 交互式配方页 <https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B>

[13] NVIDIA. DGX Spark Known Issues（统一内存与页缓存说明） <https://docs.nvidia.com/dgx/dgx-spark/known-issues.html>

[14] SGLang Cookbook. Qwen4-35B-A3B 部署手册（三引擎对照出处，`13e05b5`） <https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx>

[15] ggml-org/llama.cpp PR #33626: `model: qwen4`（三引擎对照出处，`5303dd9`） <https://github.com/ggml-org/llama.cpp/pull/33626>

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-vllm/blob/main/colab/27-qwen4-35b-a3b-deploy.ipynb) · 上一章：[VLLM-26｜专题｜Embedding 与 Rerank 服务：只有 prefill 的引擎怎么配](./26-embedding-rerank.md) · [目录](./README.md)
