# VLLM-26｜专题｜Embedding 与 Rerank 服务：只有 prefill 的引擎怎么配

> 🎯 **一句话结论**：embedding 和 rerank 服务的调参只剩三个问题：一步塞多少 token，能不能分块和复用前缀，在线要算多少个句对。前两个由注意力方向和池化方式决定，起服时就定了；第三个由召回和精排怎么分工决定，差距最大，精排 100 篇的在线算力是召回的 1274 倍。本篇的吞吐与显存数字是 Roofline 估算加源码推导，没有在 GPU 上实测。
>
> **这篇文档解决什么问题**：RAG 系统里除了生成模型，还要跑两类模型：把文本变成向量的 embedding 模型，和给候选文档打相关性分的 rerank 模型。vLLM 用同一个引擎服务它们，但请求只有一次 prefill、没有 decode，生成模型那套以 TPOT 和 KV 容量为中心的调参在这里大部分失效。

> 💡 **使用方式**：第 1 章讲池化请求在调度器里怎么走。第 2 至 3 章是起服参数、默认开关与变长排批，只想把服务起起来的话看这两章和第 8 至 9 章。第 4 章拆解显存账本、一步时间和吞吐上限，第 5 章拆解召回与精排的句对批处理、前缀复用和超时降级，第 6 章讲截维。第 7 章对照 SGLang，第 8 章汇总生产隔离、排障表和上线清单，第 9 章是真机实验。

> 💻 **代码**：[26-embedding-rerank](../26-embedding-rerank)。`sim_pool.py` 有 4 个场景：`models` 移植了 vLLM 对池化模型的 chunked prefill 和 prefix caching 判定，并列出两家的起服参数；`ledger` 算一步的时间；`rerank` 算一次查询的在线算力；`mrl` 算截维后的存储。`pool_client.py` 是只用标准库的客户端，覆盖 `embed`、`search`、`rerank` 和压测。16 个单测钉住了参数量、默认开关、每步预算、`rerank` 的 token 账，并让客户端对着本地假服务端核对两家的响应格式。`serve_pool.sh` 是真机实验。

## 导读：先给结论

1. **池化请求一步就结束**。调度器对池化模型每步不预留采样位，拿到 pooler 输出就把请求标成结束。没有 decode，所以没有 TPOT 和 ITL，`vllm bench serve` 对池化模型默认只报端到端延迟 `e2el`。
2. **Qwen3-Embedding 要写 `--runner pooling`，Qwen3-Reranker 还要改架构**。Qwen3-Embedding 的 `config.json` 写的是 Qwen3ForCausalLM，vLLM 靠仓库里 sentence-transformers 的 `modules.json` 认出它是池化模型，显式写上更稳。Qwen3-Reranker 要用 `--hf-overrides` 改成 Qwen3ForSequenceClassification，并配官方模板。bge 系列架构本身就是池化模型，不用加参数。
3. **注意力方向决定能不能分块、能不能复用前缀**。双向注意力的 bge-m3 和 bge-reranker-v2-m3 两样都默认关，单条输入必须整条放进一步，长文档容易阻塞短查询。因果注意力配 LAST 池化的 Qwen3-Embedding 和 Qwen3-Reranker 两样都默认开。
4. **没有 decode，几乎每一步都在算力区，显存大头挪到激活峰值**。H100 上 Qwen3-Embedding-0.6B 一步只要超过 111 个 token 就进入算力受限区；每条 512 token、MFU 按 40% 假设，上限是 822 条/秒，换 8B 只剩 55 条/秒。双向编码器持久化 KV 为 0，长序列 OOM 通常来自注意力分数矩阵未融合回退，或每步 token 预算过高。
5. **精排的在线算力是召回的上千倍**。一次查询带 100 篇 512 token 的候选，bi-encoder 在线只算 query，28.3 GFLOP；bge-reranker-v2-m3 要算 100 个句对，36,050 GFLOP，是前者的 1274 倍，在单卡上还要拆成 8 步才能返回完整结果。所以先用向量召回，再只对前几十篇精排，并在网关侧设好超时降级。
6. **截维在 vLLM 里要先声明**。请求带 `dimensions` 时，模型 config 里要有 `is_matryoshka` 或 `matryoshka_dimensions`，否则直接返回 400。Qwen3-Embedding 的 `config.json` 两个都没有，要在启动时用 `--hf-overrides` 补上。

## 第 1 章 请求路径：池化请求只走一次 prefill

![池化请求一步就结束：没有 decode，也就没有 TPOT](assets/26-embedding-rerank/fig-01.svg)

### 1.1 调度器里的两处分支

池化请求和生成请求走同一个 v1 调度器，只有两处分支。第一处在构造函数里：`num_sampled_tokens_per_step` 对池化模型是 0，调度时不为采样出的 token 预留上下文位置（`vllm/v1/core/sched/scheduler.py:154`）。第二处在处理模型输出时：请求带 `pooling_params` 且拿到了 pooler 输出，就直接标成 `FINISHED_STOPPED`（`scheduler.py:2417`，注释写的是 “Pooling stops as soon as there is output”）。

所以一个池化请求的生命周期是：排队，被调度进某一步做 prefill，算完池化，结束。长输入如果允许分块，会跨几步 prefill，最后一块算完才有 pooler 输出。中间没有 decode，也就没有逐 token 的输出流。

### 1.2 接口和指标

池化模型暴露的接口和生成模型不同：`/v1/embeddings`（OpenAI 兼容）、`/v2/embed`（Cohere 兼容）、`/pooling`（通用），以及 `/score`、`/rerank`、`/classify` 各一组。`/score` 怎么算分取决于池化任务：embed 任务是 bi-encoder，算两个向量的相似度；classify 任务是 cross-encoder，把句对一起过模型（`vllm/tasks.py:34` 的 `SCORE_TYPE_MAP`）。

压测时 TTFT、TPOT、ITL 都没有意义。`vllm bench serve` 的 `--percentile-metrics` 对池化模型默认只报 `e2el`（`vllm/benchmarks/serve.py:1856`）。我们关心的指标只剩两个：每秒处理多少条，端到端延迟的分位数。

> 🔁 **回到主线**：池化请求在一步 prefill 之后就结束，生成模型调参里围绕 decode 的那一半旋钮在这里全部失效。剩下的问题是 prefill 本身怎么排，而怎么排先取决于起服时引擎把模型认成了什么，这是下一章的内容。

## 第 2 章 起服：六个模型各要什么参数

### 2.1 引擎识别池化模型的判定顺序

vLLM 的 `--runner` 默认是 auto。判定顺序是：先看仓库里有没有 sentence-transformers 的 `modules.json`，有就判成 pooling（`vllm/config/model.py:1296`，注释写的是 “Some Sentence Transformers models use \*ForCausalLM archs”）；再查架构注册表。Qwen3-Embedding 的 `config.json` 写的是 Qwen3ForCausalLM，靠 `modules.json` 才被认出来，所以本篇统一显式写 `--runner pooling`，避免换了镜像或离线目录缺文件时退回生成模式。

池化方式也来自 sentence-transformers 的配置。Qwen3-Embedding 的 `1_Pooling/config.json` 里 `pooling_mode_lasttoken` 为 true，取最后一个 token；bge-m3 是 `pooling_mode_cls_token`，取第一个 token。两者的 `modules.json` 都带 Normalize 模块，输出的是 L2 归一化后的向量。

### 2.2 六个模型的起法

| 模型 | 结构 | vLLM 起服参数 |
|-|-|-|
| Qwen3-Embedding-0.6B / 4B / 8B | Qwen3ForCausalLM，因果注意力，LAST 池化，矩阵乘参数 440M / 3633M / 6946M | `--runner pooling` |
| bge-m3 | XLMRobertaModel，双向注意力，CLS 池化，302M | 不用加 |
| bge-reranker-v2-m3 | XLMRobertaForSequenceClassification，cross-encoder，302M | 不用加 |
| Qwen3-Reranker-0.6B | config 写 Qwen3ForCausalLM，用 yes 与 no 两个 token 的 logit 打分，440M | `--runner pooling --hf-overrides '{"architectures": ["Qwen3ForSequenceClassification"], "classifier_from_token": ["no", "yes"], "is_original_qwen3_reranker": true}' --chat-template examples/pooling/score/template/qwen3_reranker.jinja` |

矩阵乘参数是按 `config.json` 逐项累加的，只算注意力投影和 MLP，不含词表 embedding：embedding 是按行查表，每步只读用到的几行。embedding 和 rerank 也都不需要整张 `lm_head`。

### 2.3 Qwen3-Reranker 改写分类头的原理

Qwen3-Reranker 发布的是一个普通的因果语言模型，打分方式是让模型判断「文档是否满足 query」，取下一个 token 是 yes 和 no 的概率。vLLM 把它改造成单行分类头：加载权重时取 `lm_head` 里 yes 和 no 两行，相减后作为 score 层的权重，然后删掉整张 `lm_head`（`vllm/model_executor/models/adapters.py:566`）。这一行算出的是 $`\text{logit}(\text{yes}) - \text{logit}(\text{no})`$，过 sigmoid 后正好等于 $`P(\text{yes}) / (P(\text{yes}) + P(\text{no}))`$。这样每个句对只多算一个 1024 维的点积，不用投影到 151,669 维的词表上。

模板决定了输入长什么样。官方模板把 system 指令、instruction 和 query 放在前面，document 放在后面，最后接上 assistant 的开头和空的思考段。用 Qwen3 tokenizer 对默认 instruction 数一遍：query 之前 61 个 token，query 和 document 之间 4 个，document 之后 9 个。第 5 章会用到这组数。

> 🔁 **回到主线**：起服参数决定了引擎把模型认成什么结构、用什么池化方式。结构里最关键的一项是注意力方向，下一章看它怎样决定 chunked prefill、prefix caching 和变长文档的排批方式。

## 第 3 章 默认开关与变长排批：注意力方向、分块与长尾阻塞

![注意力方向决定能不能分块、能不能复用前缀](assets/26-embedding-rerank/fig-02.svg)

### 3.1 判定规则

生成模型的 chunked prefill 和 prefix caching 默认都开。池化模型要看两件事（`vllm/config/model.py:2200` 和 `:2246`）：

- 双向注意力（`encoder_only`）：两样都不支持。每个 token 都要看到整条输入，切成两块算，第一块就看不到第二块；前缀的 KV 也依赖后面的内容，不能复用。
- 因果注意力配 MEAN 或 CLS 池化：两样都不支持。
- 因果注意力配 LAST 池化（以及取最后一个位置的分类头）：两样都支持。因果注意力下前缀的 KV 与后文无关，分块和复用都成立。

启动后还有一道保护检查：引擎核心收集各 worker 的 KV spec，只要有一层标了 `non_causal`，就强制关掉这两项，并打日志 “Disabling chunked prefill: model has non-causal attention layers.”（`vllm/v1/engine/core.py:274`）。手动用参数打开不支持的开关时，`arg_utils.py:3076` 会警告 “This model does not officially support chunked prefill”。

### 3.2 不分块时的每步预算规则

每步 token 预算 `--max-num-batched-tokens` 的默认值按显存和卡名分档：显存不少于 70 GiB 且不属于 A100 的卡，API server 默认 8192；A100 和小显存卡是 2048（`vllm/engine/arg_utils.py:2995` 起）。不开 chunked prefill 时，预算会被抬到 $`\max(\text{max\_model\_len}, \text{默认值})`$（`:3202`），保证最长的一条输入能整条放进一步。

这条规则在跨卡部署时会带来容易忽略的差异。bge-m3 的 `max_model_len` 是 8192，即使部署在 A100 80GB 或 L40S 上，默认每步预算也会被自动抬到 8192；而 Qwen3-Embedding 支持 chunked prefill，在 A100 和 L40S 上默认预算保持 2048，超过 2048 的长文档会被自动拆成多块跨步执行。

### 3.3 变长文档排批：Jagged Batching 与长尾阻塞

线上检索的输入长度高度不均：短查询 32 到 64 token，知识库切片 256 到 512 token，长文档直达 4096 至 8192 token。混合流量下的效率与尾延迟取决于三点：

1. **Jagged Batching 消除填充浪费**：如果把 1 条 8192 token 文档和 15 条 64 token 短查询补零对齐成 $`[B, L_{\max}]`$，矩阵要算 $`16 \times 8192 = 131,072`$ 个位置，实际有效 token 仅 $`8192 + 15 \times 64 = 9,152`$ 个，浪费 93.0%（算量放大 14.32 倍）。vLLM 走扁平打包：把同一步的 token 拼成一维流 `[total_tokens, hidden]`，用 `cu_seqlens` 标明边界，线性和注意力只按有效 token 算。
2. **不分块下的长尾队头阻塞**：chunked prefill 关闭时（bge-m3 与 bge-reranker-v2-m3），单条输入必须整条入步。H100 上一条 8192 token 文档独自占满默认 8192 预算，算力下限 29.18 ms，后面的 64 token 短查询只能干等；若队头连排两条 4097 token 文档，第二条装不进剩余 4095 槽位，预算直接空转近半。因果模型开启 chunked prefill 后，长文档可拆成多块（A100 与 L40S 默认 2048 一块），短查询可拼进同一预算步。
3. **`--max-num-batched-tokens` 与 `--max-model-len` 的权衡**：越过算力拐点（H100 上 0.6B 为 111 token）后，调大每步预算不再提升峰值算力，却线性拉长单步耗时。下表由 `sim_pool.py` 算出（Qwen3-Embedding-0.6B，H100 SXM，每条 512 token，MFU 40%）：

| `--max-num-batched-tokens` | 单步最多条数 | 读权重 | 算力耗时 | 单步时间下限 | 适用场景 |
|-|-|-|-|-|-|
| 1024 | 2 | 0.26 ms | 2.43 ms | 2.43 ms | 极低延迟在线查询，调度开销占比偏高 |
| 2048 | 4 | 0.26 ms | 4.86 ms | 4.86 ms | 在线交互查询，兼顾利用率与尾延迟 |
| 4096 | 8 | 0.26 ms | 9.73 ms | 9.73 ms | 在线召回与中等并发混合流量 |
| 8192（H100 默认） | 16 | 0.26 ms | 19.46 ms | 19.46 ms | 离线批量入库或高吞吐精排 |
| 16384 | 32 | 0.26 ms | 38.92 ms | 38.92 ms | 仅离线大批量，在线尾延迟明显恶化 |

同时应按业务截断上限显式收紧 `--max-model-len`（例如 2048）：双向模型不会被默认 8192 强抬预算，因果模型不会按 32768 原生上下文预留冗余显存，畸形超长输入也会在入口被拦截。

> 🔁 **回到主线**：注意力方向定开关，Jagged Batching 去填充，预算与长度上限控长尾。接下来进账本，把吞吐与显存逐项算清。

## 第 4 章 账本：显存拆解、一步时间与吞吐上限

![同一张 H100，0.6B 每秒 822 条，8B 只有 55 条](assets/26-embedding-rerank/fig-03.svg)

### 4.1 每 token 的运算量与长度缩放

前向一次，每个 token 的 FLOP 由线性矩阵乘与注意力两项构成。设矩阵乘参数量为 $`P_{\text{mm}}`$，层数为 $`N_L`$，查询头数为 $`H_q`$，每头维度为 $`d_h`$，单条序列长度为 $`L`$，则每 token 前向运算量为：

$$
\text{FLOP}_{\text{tok}}(L) = 2 P_{\text{mm}} + 4 N_L H_q d_h \cdot L_{\text{seen}}
$$

其中因果注意力平均每个位置看到 $`L_{\text{seen}} = (L + 1) / 2`$ 个 key，双向注意力每个位置看到整条序列 $`L_{\text{seen}} = L`$。`sim_pool.py` 的 `flops_per_token` 直接实现这个公式。输入 512 token 时，四个代表模型的账本如下：

| 模型 | GFLOP/token（矩阵乘 + 注意力） | 每步读权重（BF16） | H100 上限（条/秒） | 满预算 8192 一步 |
|-|-|-|-|-|
| Qwen3-Embedding-0.6B | 0.94（0.88 + 0.06） | 0.88 GB，0.26 ms | 822 | 19.46 ms |
| Qwen3-Embedding-4B | 7.42（7.27 + 0.15） | 7.27 GB，2.17 ms | 104 | 153.61 ms |
| Qwen3-Embedding-8B | 14.04（13.89 + 0.15） | 13.89 GB，4.15 ms | 55 | 290.80 ms |
| bge-m3 | 0.65（0.60 + 0.05） | 0.60 GB，0.18 ms | 1,181 | 13.55 ms |

口径：H100 SXM，BF16 稠密峰值 989 TFLOPS，HBM 3.35 TB/s；MFU 按 40% 假设；满预算是 8192 token，即每步 16 条 512 token 的输入。上限只算算力，不含排队、tokenize 和网络。

随着输入长度拉长，注意力项线性上升，小模型在长文本下会从线性层主导切换成注意力主导。用 `sim_pool.py --scenario ledger` 扫一遍 64 到 8192 token 可以看清这条曲线（H100 SXM，MFU 40%）：

| 模型 | 输入长度 $`L`$ | 矩阵乘 GFLOP/token | 注意力 GFLOP/token | 算力上限（条/秒） | 满预算一步 |
|-|-|-|-|-|-|
| Qwen3-Embedding-0.6B | 64 | 0.88 | 0.01 | 6,959 | 18.39 ms（128 条） |
| Qwen3-Embedding-0.6B | 512 | 0.88 | 0.06 | 822 | 19.46 ms（16 条） |
| Qwen3-Embedding-0.6B | 2048 | 0.88 | 0.23 | 173 | 23.11 ms（4 条） |
| Qwen3-Embedding-0.6B | 8192 | 0.88 | 0.94 | 27 | 37.70 ms（1 条） |
| bge-m3 | 64 | 0.60 | 0.01 | 10,129 | 12.64 ms（128 条） |
| bge-m3 | 512 | 0.60 | 0.05 | 1,181 | 13.55 ms（16 条） |
| bge-m3 | 8192 | 0.60 | 0.81 | 34 | 29.18 ms（1 条） |
| Qwen3-Embedding-8B | 2048 | 13.89 | 0.60 | 13 | 300.18 ms（4 条） |

到 8192 token 时，Qwen3-Embedding-0.6B 的注意力运算量（0.94 GFLOP/token）已经反超线性矩阵乘（0.88 GFLOP/token），bge-m3 同样从 0.05 涨到 0.81 GFLOP/token 并反超矩阵乘（0.60）。对 8B 大模型来说，2048 token 时矩阵乘仍占 95.8%，单卡吞吐跌到每秒 13 条、一步超过 300 ms。

### 4.2 几乎每一步都在算力区

以 Qwen3-Embedding-0.6B 为例：H100 上读一遍 0.88 GB 权重要 0.26 ms，而 40% MFU 下 0.26 ms 能算 111 个 token 的前向。一步里 token 超过 111 个，时间就由算力决定。生成模型的 decode 每步每条只有 1 个 token，要上百条并发才能越过这条线；池化请求一条就有几百个 token，一步就越过去了。所以第 3 章那组开关的意义不在省带宽，而在排批：能不能把长输入切开和短输入拼在一起，能不能少算共享的前缀。

换到常见中端卡与上一代旗舰卡，这个结论同样成立，但默认预算与算力带宽拐点不同（每条 512 token，MFU 40%，口径见 `common/specs.py`）：

| GPU（BF16 峰值、带宽） | 模型 | 默认预算 | 算力拐点 | 上限（条/秒） | 满预算一步 |
|-|-|-|-|-|-|
| H100 SXM（989 TFLOPS、3.35 TB/s） | Qwen3-Embedding-0.6B | 8192 | 111 token | 822 | 19.46 ms |
| H100 SXM（989 TFLOPS、3.35 TB/s） | bge-m3 | 8192 | 109 token | 1,181 | 13.55 ms |
| A100 80GB SXM（312 TFLOPS、2.04 TB/s） | Qwen3-Embedding-0.6B | 2048 | 57 token | 259 | 15.42 ms |
| A100 80GB SXM（312 TFLOPS、2.04 TB/s） | bge-m3 | 8192 | 56 token | 373 | 42.95 ms |
| L40S（362 TFLOPS、0.86 TB/s） | Qwen3-Embedding-0.6B | 2048 | 157 token | 301 | 13.29 ms |
| L40S（362 TFLOPS、0.86 TB/s） | bge-m3 | 8192 | 155 token | 432 | 37.02 ms |

L40S 带宽只有 A100 的 42%，跑生成 decode 吃亏，但 BF16 峰值高于 A100（362 对 312 TFLOPS）；池化服务落在算力区，L40S 跑 0.6B 和 bge-m3 的算力上限反而高出 A100 约 16%。bge-m3 每 token 算量比 Qwen3-Embedding-0.6B 少三成，上限高 44%；8B 上限只有 0.6B 的 1/15，换大模型前先核对召回增益。

### 4.3 显存账本：权重、KV 池与激活峰值

池化服务的显存由静态权重、瞬时 KV 和激活峰值三部分构成。`sim_pool.py` 的 `weight_bytes` 只计每步全量读取的矩阵乘参数，但词表 embedding 表同样常驻 HBM（只是按行查表），且两者都不保留整张 `lm_head`：

| 模型 | 矩阵乘权重（BF16） | 词表（BF16） | 静态权重合计 | 单条 512 KV | 单条 8192 KV |
|-|-|-|-|-|-|
| Qwen3-Embedding-0.6B | 0.88 GB | 0.31 GB | 1.19 GB | 56.0 MiB | 896.0 MiB |
| Qwen3-Embedding-4B | 7.27 GB | 0.78 GB | 8.04 GB | 72.0 MiB | 1,152.0 MiB |
| Qwen3-Embedding-8B | 13.89 GB | 1.24 GB | 15.13 GB | 72.0 MiB | 1,152.0 MiB |
| bge-m3 / bge-reranker-v2-m3 | 0.60 GB | 0.51 GB | 1.12 GB | 0 MiB | 0 MiB |
| Qwen3-Reranker-0.6B | 0.88 GB | 0.31 GB | 1.19 GB | 56.0 MiB | 896.0 MiB |

三项显存与生成模型的差别很清晰：

- **KV 缓存分化**：双向编码器（bge-m3、bge-reranker-v2-m3）没有跨步 decode，持久化 KV 为 0，多余显存不会被划作持久 KV 池，因此同卡混部时可以直接压低 `--gpu-memory-utilization` 腾出空间。因果解码器改池化（Qwen3 系列）在 prefill 时仍写 paged KV（0.6B 每条 512 token 占 56.0 MiB，2048 token 占 224.0 MiB；8B 每条 2048 token 占 288.0 MiB），拿到 pooler 输出即归还；单步 4 条 2048 token 的 8B 请求仅需 1.15 GiB 瞬时 KV，而同等规模的生成服务若挂 64 条 4K 对话则要吃掉数十 GiB。开 prefix caching 时，剩余显存会变成可淘汰前缀缓存池，池容量越大，热点查询和模板块的命中驻留时间越长。
- **线性与 MLP 激活（$`O(T \cdot d)`$）**：同一步打包 $`T = 8192`$ token，BF16 下单层隐状态加 QKV 加门控 MLP 中间张量，0.6B 约 $`16 + 64 + 96 = 176\text{ MiB}`$，bge-m3 约 $`16 + 48 + 64 = 128\text{ MiB}`$，8B 约 $`64 + 96 + 384 = 544\text{ MiB}`$，随 $`T`$ 线性可控。
- **注意力分数矩阵（未融合时 $`O(B H L^2)`$）**：若注意力回退到未融合路径并把 $`Q K^T`$ 落地到 HBM，单层分数矩阵占 $`M_{\text{score}} = B \cdot H_q \cdot L^2 \cdot \text{bytes}`$。仅 1 条 8192 token 序列，16 头的 bge-m3 或 0.6B 在 BF16 下单层就要 $`16 \times 8192^2 \times 2\text{ B} = 2,048\text{ MiB}`$（FP32 softmax 为 4,096 MiB），超过全部权重三倍；32 头的 4B 与 8B 达 4,096 MiB（BF16）和 8,192 MiB（FP32）。走 FlashAttention 或分块融合 Triton 核后，$`Q K^T`$ 在 SRAM 内分块归约、不落地 HBM，激活峰值回落到线性 $`O(T \cdot d)`$。

> 🔁 **回到主线**：池化请求的时间成本几乎全是 prefill 算力，显存风险集中在未融合注意力与单步预算。按这笔账看检索系统，开销大头在在线要过模型多少个 token，这是下一章召回和精排的分工问题。

## 第 5 章 召回与精排：句对拆批、前缀复用与超时降级

![精排 100 篇的在线算力是召回的 1274 倍](assets/26-embedding-rerank/fig-04.svg)

### 5.1 一次查询的账与多档候选敏感度

设一次查询的 query 有 32 个 token，候选文档 100 篇，每篇 512 token。三种做法的在线计算量如下：

| 做法 | 在线 token | GFLOP | 算力下限 |
|-|-|-|-|
| bi-encoder（Qwen3-Embedding-0.6B），只算 query | 32 | 28.3 | 0.072 ms |
| cross-encoder（bge-reranker-v2-m3） | 54,800 | 36,050 | 91.128 ms |
| Qwen3-Reranker-0.6B | 61,800 | 58,821 | 148.688 ms |
| Qwen3-Reranker-0.6B，前缀全部命中 | 53,880 | 51,283 | 129.633 ms |

bi-encoder 的文档向量在入库时离线算好，查询时只需算 query 的向量，再做 100 次点积。cross-encoder 要把每个 (query, 文档) 对整段过一遍模型：XLM-R 的句对格式是 `<s> query </s></s> document </s>`，每对 $`32 + 512 + 4 = 548`$ 个 token，100 对就是 54,800 个。两者差 1274 倍。这就是检索系统普遍分两级的原因：先用向量从百万篇里召回几百篇，再只对前几十篇做精排。

改变候选篇数 $`K`$、文档截断长度 $`d`$ 或 query 长度 $`q`$，算力几乎线性伸缩（`sim_pool.py --scenario rerank`，H100 SXM，MFU 40%）：

| 查询配置（`K` 篇，`q` 与 `d` token） | bge-reranker-v2-m3 下限 | Qwen3-Reranker 无复用 | Qwen3-Reranker 前缀全命中 | 前缀节省 |
|-|-|-|-|-|
| `K = 20`，`q = 32`，`d = 512` | 18.23 ms | 29.74 ms | 26.08 ms | 12.3% |
| `K = 50`，`q = 32`，`d = 512` | 45.56 ms | 74.34 ms | 64.91 ms | 12.7% |
| `K = 100`，`q = 32`，`d = 512` | 91.13 ms | 148.69 ms | 129.63 ms | 12.8% |
| `K = 100`，`q = 32`，`d = 256` | 46.70 ms | 84.41 ms | 65.94 ms | 21.9% |
| `K = 100`，`q = 128`，`d = 512` | 108.63 ms | 173.77 ms | 131.37 ms | 24.4% |

把候选从 100 篇压到 20 篇，或把送入精排的片段从 512 截到 256 token，延迟下限直接降为 1/5 或 1/2；当 query 拉长到 128 token 时，Qwen3-Reranker 的前缀复用收益从 12.8% 升至 24.4%。

### 5.2 句对拆批、长尾步骤与共享前缀

一次带 $`K = 100`$ 篇候选的 `/rerank` 请求进入 vLLM 后，会被扇出为 100 条独立打分序列，全部算完才返回 HTTP 响应。按 H100 默认 `--max-num-batched-tokens 8192` 拆步：bge-reranker-v2-m3 每对 548 token，单步最多 $`\lfloor 8192 / 548 \rfloor = 14`$ 对，需 $`\lceil 100 / 14 \rceil = 8`$ 步；Qwen3-Reranker-0.6B 每对 618 token（含 61 + 4 + 9 模板 token），单步最多 $`\lfloor 8192 / 618 \rfloor = 13`$ 对，同样跨 8 步。

Qwen3-Reranker 模板把指令和 query 放在文档前面，100 对共享前 $`61 + q`$ 个 token，按 16 token 一块向下对齐：$`q = 32`$ 时共享 93 token、可复用 80 token（5 块），后 99 对省下 7,920 token；$`q = 128`$ 时共享 189 token、可复用 176 token（11 块），省下 17,424 token。这一行是上限：同一步并发入批的首批句对未必互相命中，实际收益看 `/metrics` 中 `vllm:prefix_cache_hits` 与 `vllm:prefix_cache_queries` 的比值。

### 5.3 分数归一化、协议差异与超时降级

生产接入精排还有三处工程细节：

1. **分数口径与阈值校准**：Qwen3-Reranker 单行分类头输出 $`\sigma(\text{logit}(\text{yes}) - \text{logit}(\text{no})) \in (0, 1)`$，bge-reranker 原生输出无界 logit（部分接口会再过 sigmoid）。不同模型、甚至 Qwen3-Reranker 改写 `instruction` 后分数分布都会偏移，不能在网关里写死 0.5 截断阈值，应只按相对排序或对固定模型与模板单独标定阈值。
2. **双引擎响应格式与乱序保护**：`pool_client.py` 明确处理了两家差异：vLLM `/rerank` 返回 `{"results": [{"index", "relevance_score"}]}`，SGLang `/v1/rerank` 返回列表 `[{"index", "score"}]`；`/v1/embeddings` 的 `data` 数组允许乱序，客户端必须按 `index` 重排（`test_sim_pool.py` 用倒序假服务端钉住了这一点）。
3. **并发扇出与超时降级**：$`C = 10`$ 个并发查询各带 100 篇文档，瞬间产生 1,000 条句对（550k 至 618k token），单张 H100 排队加计算会拖到 1.0 至 1.5 秒。网关应限制单次 $`K`$（20 至 50 篇）与单篇长度（256 至 512 token），把精排阶段超时定在 150 至 300 ms（不要照搬压测脚本的 120 秒）；当并发爬升、队列深度超过阈值或发生超时，按两档降级处理：轻度过载时动态把 $`K`$ 从 50 缩到 20，只对召回最靠前的子集精排；超时或 503 时直接回退使用耗时不到 0.1 ms 的 bi-encoder 召回序，优先保住主链路尾延迟。上线前建议用 `pool_client.py bench --rerank-docs` 按目标并发和篇数跑一遍闭环压测，先拿到真实的 p99 再定超时阈值。

> 🔁 **回到主线**：在线算力的大头在精排，靠控制候选篇数、前缀复用和超时降级稳住成本与尾延迟。召回成本则挪到离线向量存储，这是下一章的截维问题。

## 第 6 章 截维：dimensions 在 vLLM 里要先声明

![1000 万个向量截到 256 维，存储从 41 GB 降到 10.2 GB](assets/26-embedding-rerank/fig-05.svg)

### 6.1 存储账与归一化顺序

1000 万个 FP32 向量的原始存储：Qwen3-Embedding-8B 输出 4096 维，163.8 GB；0.6B 和 bge-m3 输出 1024 维，41.0 GB；截到 512 维是 20.5 GB，256 维 10.2 GB，128 维 5.1 GB。改存 FP16 原始字节再减半，但还没算索引结构，HNSW 之类的图索引会按连边数额外增加 30% 到 100% 以上的内存开销。截维的前提是模型训练时用过 Matryoshka 表示学习（MRL），前几维已经携带主要语义信息；没训练过的模型截维后召回会明显变差。

截维之后还有一步不能省：**先截断前 $`d`$ 维，再对这 $`d`$ 维重新做 L2 归一化**。全维向量的 L2 范数是 1，直接切掉后半段后，剩下的前 $`d`$ 维子向量范数必然小于 1，而且不同文本的能量集中程度不同，直接用点积（IP）索引检索会引入长度偏差。vLLM 与 SGLang 的池化层都在截维后自动重做 L2 归一化，但如果业务侧选择离线存全维向量、在客户端自己截维，必须手动补上这步归一化。

### 6.2 vLLM 的校验

请求带 `dimensions` 时，vLLM 先检查模型是否声明支持 Matryoshka：config 里有 `is_matryoshka` 或 `matryoshka_dimensions` 才放行，否则返回 400（`vllm/pooling_params.py:246`，判定在 `vllm/config/model.py:2091`）。设了 `matryoshka_dimensions` 时，请求的维度必须在列表里。

Qwen3-Embedding 的模型卡说支持自定义输出维度，但 `config.json` 里这两个字段都没有，vLLM 也没有为它单独补。所以要在启动时加 `--hf-overrides '{"is_matryoshka": true}'`，或者用 `matryoshka_dimensions` 限定允许的几档。这是给引擎的声明，引擎不会替你验证模型是否真的训练过 MRL。

> 🔁 **回到主线**：截到 256 维能把离线存储降到四分之一，但在 vLLM 里要先在 config 里声明 Matryoshka，引擎不替你判断模型是否训练过 MRL。到这里，vLLM 侧的起服、开关、账本和截维都有了结论。SGLang 也能服务同样的六个模型，但起服参数、缓存开关和截维校验的取舍不同，下一章逐项对照，避免把一家的参数照抄到另一家。

## 第 7 章 对照 SGLang：同一个模型，两套起法

| 项目 | vLLM（`0d6f92a`） | SGLang（`8fabf5e`） |
|-|-|-|
| Qwen3-Embedding | `--runner pooling`，也能靠 `modules.json` 自动识别 | 必须加 `--is-embedding`，Qwen3ForCausalLM 不在非生成模型名单里（`srt/configs/model_config.py:2378`） |
| bge 系列 | 不用加参数，双向模型自动关分块和前缀复用 | 架构自动切 embedding 模式；文档给的命令另加 `--attention-backend triton --disable-radix-cache --chunked-prefill-size -1` |
| Qwen3-Reranker | 改成 Qwen3ForSequenceClassification，单行分类头 | 不能加 `--is-embedding`，走生成模式，取 yes 与 no 的 logprob；必须带 `--chat-template examples/chat_template/qwen3_reranker.jinja`，否则按模板认不出来，返回 400；文档命令还带 `--disable-radix-cache` |
| 省掉 KV | 无对应开关 | `--prefill-only-disable-kv-cache`：不写 paged KV，要求 `--is-embedding`、不分块、关 radix cache、FA3 或 FA4 prefill 后端 |
| 截维 | config 要声明 Matryoshka | 同样要 config 声明 Matryoshka，起服用 `--json-model-override-args` 补；再校验范围，先截维再归一化 |
| rerank 接口 | `/rerank`，返回 `{"results": [{"index", "relevance_score"}]}` | `/v1/rerank`，直接返回列表 `[{"index", "score"}]` |
| 压测 | `vllm bench serve` 有 `openai-embeddings` 和 `vllm-rerank` 两个后端 | `sglang.bench_serving --backend sglang-embedding`；没有 rerank 压测 |

两个差别最容易踩坑。第一，Qwen3-Reranker 在两家是两种实现：vLLM 把 `lm_head` 折成一行，SGLang 走生成模式算整张 `lm_head` 再取两个 token 的 logprob，两者算出的分数在数学上相同，但 SGLang 的启动命令必须不带 `--is-embedding`。第二，SGLang 文档给 Qwen3-Reranker 的命令带 `--disable-radix-cache`，第 5 章的共享前缀收益在 SGLang 上默认拿不到。SGLang 侧的细节见 SGL-25。

> 🔁 **回到主线**：两家对同一个模型的认法不同，参数不能互相照抄，但第 4 至 5 章的算力账两家通用。选好引擎和模型之后，上线前还要解决混部干扰与异常排查，这是下一章的内容。

## 第 8 章 生产部署与排障：资源隔离、典型故障与上线核对

### 8.1 Embedding、Rerank 与生成模型的资源隔离

把 Embedding、Rerank 与生成式 LLM 塞进同一张卡会同时破坏两边 SLO：生成模型的 decode 受限于 HBM 带宽且对 ITL 抖动敏感，池化 prefill 则是 13 到 38 ms 的纯算力突发，同卡争抢 SM 会把生成流的 ITL 打出毛刺。此外，离线批量入库会持续填满 8192 预算，与在线查询混用同一实例会直接拉高搜索 p99。生产拓扑建议按三层隔离：

1. **生成卡与池化卡物理分开**：H100、H200 留给大参数生成模型，Embedding 与 Rerank 放到 L40S 或 RTX 4090 等中端卡（0.6B 权重仅 1.2 GB，L40S 跑 Qwen3-Embedding-0.6B 仍可达 301 条/秒、bge-m3 可达 432 条/秒）。
2. **离线入库与在线查询分池**：离线实例保持 `--max-num-batched-tokens 8192` 拼吞吐；在线实例压到 2048 至 4096 控尾延迟。
3. **同卡共跑 Embedding 与 Rerank 设硬边界**：若 24 GB 或 48 GB 卡上起两个 0.6B 进程，须各自显式下调 `--gpu-memory-utilization`（如 0.40 和 0.45，预留至少 15% 给 CUDA 上下文、碎片与激活峰值），并锁死 `--max-model-len`。

### 8.2 典型故障排查表

| 线上现象 | 常见根因 | 定位信号 | 处理措施 |
|-|-|-|-|
| bge-m3 或 bge-reranker 长文档 CUDA OOM | 注意力回退未融合实现，物化 $`B H L^2`$ 分数矩阵（8192 单层占 2 到 4 GB）；或同卡混部显存上限过高 | 日志未走 Flash 或融合后端；长序列到达瞬间 OOM | 切回融合注意力后端，收紧 `--max-model-len`，按混部比例下调 `--gpu-memory-utilization` |
| 短查询 p99 飙升、吞吐掉崖 | 双向模型不分块被 8192 长文档队头阻塞；或离线批量入库与在线查询混用实例 | `/metrics` 排队数激增，尾延迟尖峰与长请求重合 | 拆分在线与离线实例；入口截断超长文档；因果模型把 `--max-num-batched-tokens` 压到 2048 至 4096 |
| `/v1/embeddings` 带 `dimensions` 报 400 | `config.json` 缺少 `is_matryoshka` 或 `matryoshka_dimensions`（`pooling_params.py:246`） | 响应体报 Matryoshka 不支持或维度越界 | 确认模型训练过 MRL，起服加 `--hf-overrides '{"is_matryoshka": true}'` |
| Qwen3-Embedding 路由异常或输出乱码 | 离线目录缺 `modules.json`，`--runner auto` 将 Qwen3ForCausalLM 判为生成模型 | 启动日志未进 pooling runner | 起服命令显式写死 `--runner pooling` |
| Qwen3-Reranker 报 400 或分数无法排序 | 漏配 `--hf-overrides` 分类头改写或 `--chat-template` 路径失效，或混用 SGLang 参数 | 日志报模板缺失、架构不匹配或分数聚集 | 按 2.2 节配全 Qwen3ForSequenceClassification、`classifier_from_token` 与官方模板 |
| Qwen3-Reranker 前缀缓存收益接近 0 | 同一 query 的句对都在同一步入批；或块对齐后可复用块少；或误关缓存 | `vllm:prefix_cache_hits / queries` 接近 0 | 核对未加 `--no-enable-prefix-caching`，按真实流量实测再定容量 |
| 检索错位或客户端报 `KeyError` | 混用 vLLM `results[].relevance_score` 与 SGLang `[].score`；或未按 `index` 重排向量 | 倒序测试失败或响应解析报错 | 客户端统一双协议适配，`/v1/embeddings` 强制按 `index` 排序 |

### 8.3 上线前部署核对清单

- **起服声明**：Qwen3-Embedding 显式带 `--runner pooling`；截维加 `--hf-overrides '{"is_matryoshka": true}'`；Qwen3-Reranker 核对 `hf_overrides` 与 `qwen3_reranker.jinja` 路径；bge 系列无分块警告。
- **调度与显存**：`--max-model-len` 对齐业务截断长度；在线池从 `--max-num-batched-tokens 2048` 至 4096 测起，离线池用 8192；同卡多进程显式切分 `--gpu-memory-utilization` 并留 15% 余量。
- **精排网关**：限宽候选数 $`K`$ 与单篇长度，设 150 至 300 ms 阶段超时与并发上限，超时回退 bi-encoder 排序，阈值按模型与模板独立标定。
- **压测与监控**：看板盯 `e2el` 分位数与每秒条数，不设 TTFT 和 TPOT 告警；Qwen3-Reranker 接入 `vllm:prefix_cache_queries` 与 `hits`；压测语料包含 1% 至 5% 的真实长尾文档。

> 🔁 **回到主线**：隔离拓扑、排障表和上线清单把账本收口为可执行配置。最后一章用真机命令把估算系数校准成实测值。

## 第 9 章 真机实验与参数校准

### 9.1 命令

先在 CPU 上跑账本和单测，确认第 4 至 6 章的数能复现：

```bash
python3 sim_pool.py --scenario models
python3 sim_pool.py --scenario ledger --model qwen3-emb-0.6b --doc-len 512
python3 sim_pool.py --scenario rerank --docs 100 --query-len 32 --doc-len 512
python3 sim_pool.py --scenario mrl
python3 test_sim_pool.py
```

再上 GPU。一个终端起 embedding 服务（带 `is_matryoshka` 覆盖），另一个终端依次跑 `embed`、带 `dimensions` 的 `embed`、`search` 和并发压测；然后换成 reranker 起服并压测，压完脚本会打印 prefix cache 的两个计数器。以下命令没有在 GPU 上实跑过：

```bash
bash serve_pool.sh emb
bash serve_pool.sh client
bash serve_pool.sh bench_emb 512
bash serve_pool.sh rr_qwen
bash serve_pool.sh bench_rr 100
```

### 9.2 实测后要核对的四件事

1. `bench_emb` 在 `--request-rate inf` 下的吞吐，和第 4 章的 822 条/秒相比，反推实际 MFU。
2. 起 bge-m3 时日志里没有 chunked prefill 相关的警告，起 Qwen3-Reranker 时手动加 `--no-enable-prefix-caching` 对比 rerank 吞吐。
3. `bench_rr` 之后 `vllm:prefix_cache_hits` 与 `vllm:prefix_cache_queries` 的比值，和第 5 章 80 对 93 的上限对比。
4. 不加 `is_matryoshka` 覆盖时，带 `dimensions` 的请求是否返回 400。

> 🔁 **回到主线**：真机数字回来以后，先用 `e2el` 吞吐反推 MFU，替换第 4 章的 40% 假设；再用 prefix cache 命中率校正第 5 章那一行上限。三个问题里，前两个靠起服参数一次定死，第三个靠召回和精排的分工持续省算力，实测只是把这三笔账的系数换成真值。

> 📌 **核对清单**
> - 知道池化请求没有 TPOT，压测只看 `e2el` 和每秒条数。
> - Qwen3-Embedding 显式写 `--runner pooling`；Qwen3-Reranker 用 `--hf-overrides` 改架构并配模板。
> - 能说出 bge-m3 和 Qwen3-Embedding 在 chunked prefill、prefix caching 和长尾阻塞上的差异与成因。
> - 能按 GFLOP/token、MFU 和显存三项（静态权重、KV、激活峰值）估出自己卡上的吞吐上限与 OOM 风险。
> - 精排只对召回的前几十篇做，配好超时降级；用 Qwen3-Reranker 时盯住 prefix cache 命中率。
> - 截维前确认模型训练过 MRL，在 vLLM 里声明 `is_matryoshka`，并确认截维后重做 L2 归一化。
> - 迁到 SGLang 时，Qwen3-Embedding 加 `--is-embedding`，Qwen3-Reranker 不加，并适配两家响应字段。

## 诚实清单

1. 第 4 至 5 章的吞吐、多卡对照和延迟全部是 Roofline 估算，MFU 40% 是假设值，没有在 GPU 上实测。验证方法见 9.2 第 1 条。
2. 第 4.3 节的静态权重、KV 与激活工作区字节数是按模型 `config.json` 与理论张量形状推导的下界，未包含 PyTorch 显存分配器碎片与 CUDA graph 预留，真机部署需留出余量。
3. 前缀全部命中的那一行是上限，同一步内的请求能否互相命中没有在源码里逐行核实，以 prefix cache 计数器为准。
4. `serve_pool.sh` 的命令和参数按 `0d6f92a` 的源码和文档写成，没有在 GPU 上跑过；vLLM 版本变化后参数名可能变。
5. Qwen3-Reranker 模板的 token 数（61、4、9）是用 Qwen3-0.6B 的 tokenizer 对默认 instruction 数的；改了 instruction 或换了 tokenizer 要重数。
6. Qwen3-Embedding 是否适合截到 256 维、召回损失多少，本篇没有测，以模型卡和自己的评测集为准。
7. 模型结构取自 Hugging Face main 分支的 `config.json`，2026 年 11 月 19 日读取。

## 参考文献

源码以 vllm-project/vllm 主干提交 `0d6f92a`（2026 年 10 月 29 日）为准，SGLang 对照以 sgl-project/sglang 主干 `8fabf5e` 为准。

[1] vllm-project. vllm/v1/core/sched/scheduler.py. GitHub (0d6f92a) [https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/v1/core/sched/scheduler.py](https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/v1/core/sched/scheduler.py)

[2] vllm-project. vllm/config/model.py. GitHub (0d6f92a) [https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/config/model.py](https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/config/model.py)

[3] vllm-project. vllm/engine/arg_utils.py. GitHub (0d6f92a) [https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/engine/arg_utils.py](https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/engine/arg_utils.py)

[4] vllm-project. vllm/model_executor/models/adapters.py. GitHub (0d6f92a) [https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/model_executor/models/adapters.py](https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/model_executor/models/adapters.py)

[5] vllm-project. vllm/pooling_params.py. GitHub (0d6f92a) [https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/pooling_params.py](https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/pooling_params.py)

[6] vLLM Docs. Embedding Usages (0d6f92a) [https://github.com/vllm-project/vllm/blob/0d6f92a/docs/models/pooling_models/embed.md](https://github.com/vllm-project/vllm/blob/0d6f92a/docs/models/pooling_models/embed.md)

[7] vLLM Docs. Scoring Usages (0d6f92a) [https://github.com/vllm-project/vllm/blob/0d6f92a/docs/models/pooling_models/scoring.md](https://github.com/vllm-project/vllm/blob/0d6f92a/docs/models/pooling_models/scoring.md)

[8] Qwen. Qwen3-Embedding-0.6B. Hugging Face [https://huggingface.co/Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

[9] Qwen. Qwen3-Reranker-0.6B. Hugging Face [https://huggingface.co/Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)

[10] BAAI. bge-m3. Hugging Face [https://huggingface.co/BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)

[11] BAAI. bge-reranker-v2-m3. Hugging Face [https://huggingface.co/BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)

[12] Kusupati A, et al. Matryoshka Representation Learning. NeurIPS (2022) [https://arxiv.org/abs/2205.13147](https://arxiv.org/abs/2205.13147)

[13] SGLang Docs. Embedding Models (8fabf5e) [https://github.com/sgl-project/sglang/blob/8fabf5e/docs/docs/supported-models/embedding_models.mdx](https://github.com/sgl-project/sglang/blob/8fabf5e/docs/docs/supported-models/embedding_models.mdx)

[14] SGLang Docs. Rerank Models (8fabf5e) [https://github.com/sgl-project/sglang/blob/8fabf5e/docs/docs/supported-models/rerank_models.mdx](https://github.com/sgl-project/sglang/blob/8fabf5e/docs/docs/supported-models/rerank_models.mdx)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-vllm/blob/main/colab/26-embedding-rerank.ipynb) · 上一章：[VLLM-25｜实战｜Qwen3.8-27B 部署：混合注意力的显存账](./25-qwen38-27b-deploy.md) · [目录](./README.md) · 下一章：[VLLM-27｜实战｜Qwen4-35B-A3B 部署：原生 NVFP4 KV 与 n-gram 主机卸载](./27-qwen4-35b-a3b-deploy.md)
