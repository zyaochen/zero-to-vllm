# VLLM-28｜专题｜多模态 VLM 推理：ViT 编码流水线、图像前缀哈希与显存账本

> **主张（一句话结论）**：多模态大语言模型（VLM）在 vLLM V1 里把推理拆成 ViT 视觉编码与 LLM 文本主干两段强耦合流水线，单靠文本 token 数规划显存与时延会把动态显存低估 5 到 46 倍；只有同时算清动态分辨率视觉 token 账、ViT 激活加编码缓存加 LLM KV 三笔显存账、按像素字节计算的 `MultiModalHasher` 内容哈希，以及单张图像不可跨步截断的 Chunked Prefill 边界约束，才能在高清文档 OCR、多图问答、长视频与 GUI Agent 四类负载下把 TTFT 与 OOM 风险控制在预期区间内。
>
> **阅读地图**：导读先给 5 条可复现的量化结论；第 1 章拆解多模态请求在 vLLM V1 里的双阶段瓶颈，说明纯文本视角失效的根源；第 2 章推导动态分辨率切块、视频时序合并与三笔联动显存账；第 3 章按源码调用链走读 `MultiModalRegistry`、`MultiModalProcessor`、`MultiModalFeatureSpec`、`MultiModalHasher`、`EncoderCacheManager`、`--mm-encoder-tp-mode` 与 EC 编码预填充分离；第 4 章分析图像前缀缓存与 Chunked Prefill 交汇处的不可截断边界、LRU 驱逐规律以及与 SGLang Radix 图像前缀树的工程取舍；第 5 章贴出 `sim_vlm_budget.py` 在 CPU 上的实跑输出并拆解四类典型工作负载；第 6 章给出关键启动参数、高频排障表与上线核对清单。
>
> **配套代码**：[28-multimodal-vlm](../28-multimodal-vlm)（`sim_vlm_budget.py` 四场景离线预算与流水线模拟器、`test_vlm_budget.py` 共 18 个单元测试）；[Colab Notebook](../colab/28-multimodal-vlm.ipynb)

## 导读：先给结论

1. **视觉 token 是 VLM 动态显存的真正主角，只看文本会低估 5 到 46 倍。** 在 Qwen3-VL-32B（BF16，TP1）的实算账本中，16 并发两页 A4 300dpi 高清文档 OCR 请求每条仅有 256 个文本 token，但动态分辨率切块后视觉 token 高达 **8,056 个**，真实动态显存总计 **35,461.4 MiB（34.63 GiB）**，是纯文本估算基线 1,024.0 MiB 的 **34.6 倍**；8 并发 120 秒 1fps 长视频（15,360 视觉 token）更是达到 **45.7 倍**低估。
2. **ViT 激活峰值在关闭 FlashAttention 时会呈平方级爆炸。** 视觉编码器处理的是合并前的原始 patch（2×2 空间合并前 patch 数是最终视觉 token 数的 4 倍）。两页 A4 高清文档单批 2 请求包含 **64,448 个原始 patch**，使用 FlashAttention 时激活峰值仅 **1,573.4 MiB**，若退化为标准 eager 注意力物化注意力分数矩阵，峰值瞬间飙升至 **128,329.6 MiB（125.3 GiB）**，单张 80 GB 显卡直接 OOM。
3. **像素内容哈希让编码器缓存跨越临时签名 URL 命中，可将多图与 Agent 的 TTFT P99 压缩 77% 以上。** `MultiModalHasher` 对解码后的像素张量字节做 SHA-256 摘要，忽略对象存储预签名参数和文件名差异。在 65,536 token 容量的 `EncoderCacheManager`（仅占 640.0 MiB 显存）下，多图对比问答缓存命中率达 **55.8%**，TTFT P99 从 2,129.6 ms 降至 **470.2 ms**；4 轮 GUI Agent 命中率达 **60.0%**，TTFT P99 从 676.1 ms 降至 **157.5 ms**。
4. **单张图像在 Chunked Prefill 步进中不可跨块截断，预算余量不足会整张推迟并产生空洞。** 当 `max_num_batched_tokens` 设为 4,096 时，6 张 1024×1024 图像（每张 1,225 视觉 token）加上 512 文本 token 在第 1 步装入文本与前两张图后剩 1,134 token 余量，不足以容纳第 3 张图，调度器只能把第 3 张图整张推迟到下一步。40 请求模拟中，多图问答产生 **40 次**边界推迟，高清文档 OCR 产生 **54 次**，120 帧长视频多达 **160 次**。
5. **EC 编码预填充分离只对重 ViT 长视频和高并发低复用场景有显著净收益，轻视觉高复用场景不必强上。** 在 120 帧长视频负载下，把 ViT 剥离到独立编码节点可让编码与 LLM 预填充并行流水，TTFT P50 从 1,564.6 ms 降到 **1,323.0 ms**，P99 从 1,810.1 ms 降到 **1,599.4 ms**；而在缓存命中率已达 60.0% 的 GUI Agent 上，EC 分离反而多了 0.3 ms 跨节点视觉嵌入传输延迟，同卡开启 `EncoderCacheManager` 已是甜点方案。

---

## 第 1 章 问题域：多模态请求在 vLLM V1 里的双阶段瓶颈

![多模态请求先过 ViT 编码，再进 LLM 主干算 KV](assets/28-multimodal-vlm/fig-01.svg)

许多团队把服务纯文本模型的经验直接照搬到 VLM 线上部署，往往在第一天就撞上两类反直觉故障：第一类是并发数只开到纯文本服务的一半，Prometheus 里平均 prompt 文本长度不到 400 字，GPU 却在高峰期频繁触发抢占甚至 CUDA OOM；第二类是明明显存还有富余，单步 `max_num_batched_tokens` 也留足了空间，客户端观察到的 TTFT P99 却在数百毫秒与数秒之间剧烈抖动，连带正在流畅输出的纯文本 decode 请求出现明显卡顿。

这两类故障的共同根因在于，一条多模态请求在 vLLM V1 内部经历的是两个截然不同的计算阶段，且这两个阶段共用同一块 GPU 与同一轮调度循环：

- **第一阶段（API Server CPU 预处理加 GPU ViT 编码）**：客户端发来的可能是 Base64 编码的 PNG、带临时鉴权参数的远程 JPEG 链接或 MP4 视频流。API Server 进程先在 CPU 上完成网络拉取、图像解码、动态分辨率缩放、归一化与 patch 切分，随后把张量交给 GPU Worker 上的视觉编码器（Vision Transformer，ViT）和 Patch Merger 投影层，生成与语言模型隐藏维对齐的视觉嵌入向量 `mm_embeds`。这一阶段的计算量取决于**合并前的原始 patch 总数**，而且当图像分辨率拉高或帧数变长时，ViT 的全局注意力层会出现平方级 FLOPs 增长。
- **第二阶段（LLM 文本主干 Prefill 与 Decode）**：视觉嵌入产出后，vLLM 用这些连续向量替换输入序列里的 `<|image_pad|>` 占位符 token，再把整条拼接后的序列送入 LLM 主干跑注意力计算并写入 Paged KV Cache。从这一刻起，每一个视觉 token 在 LLM 里占用的 KV 字节数、参与的注意力计算量与受限于 `max_num_batched_tokens` 的步进预算，与普通文本 token 完全等价。

如果容量规划表只统计了文本 prompt 里的几百个字，就会同时漏掉三笔巨大的隐性账：

1. **输入长度的隐性膨胀**：一张手机截屏（1280×720）在 Qwen3-VL 下会展开成 **1,196 个视觉 token**，一页 300dpi A4 扫描件在高清模式下会展开成 **4,028 个视觉 token**，一段 2 分钟每秒 1 帧的视频会展开成 **15,360 个视觉 token**。一个携带 6 张商品图的问答请求，真实进入 LLM 注意力层的上下文已经达到 7,862 token，文本占比不到 7%。
2. **ViT 编码抢占 LLM 算力与显存**：在默认同卡部署下，ViT 前向与 LLM Prefill 串行抢占同一套 SM 和显存池。未命中缓存的 120 帧视频光 ViT 编码在 H100 上就需要 **551.5 ms** 的纯计算时间，期间同卡上所有正在进行的 decode 步全部被迫排队，直接击穿 ITL 指标。
3. **CPU 预处理与进程间 IPC 带宽**：高并发多图请求下，单进程 API Server 的 Pillow 解码与缩放极易占满 CPU，经 ZMQ 与共享内存向 EngineCore 传递大尺寸浮点像素张量也会成为新的排队点。

| 瓶颈维度 | 纯文本 LLM 服务 | 多模态 VLM 服务 | 漏算时的线上症状 |
|---|---|---|---|
| 输入预处理 | 分词耗时微秒级，CPU 极轻 | 图像与视频解码、缩放与归一化耗时毫秒级 | API Server 事件循环卡顿，吞吐卡死在 CPU |
| 编码计算 | 无独立编码器，只有查表嵌入 | 27 到 45 层 ViT 对原始 patch 做自注意力 | 未命中缓存时单步延迟突增，拖慢同卡 decode |
| 显存账本 | 权重加 KV Cache 加少量激活 | 权重加 ViT 激活峰值加编码缓存加视觉文本混合 KV | 显存余量虚高，高清大图并发进来瞬间 OOM |
| 调度切块 | 任意文本 token 位置均可自由切分 | 单个视觉对象的占位区间不可跨块截断 | 步进预算留出大量空洞，TTFT 长尾拉长 |

---

## 第 2 章 视觉 token 预算与三笔联动显存账

要把 VLM 的显存和时延算明白，必须从像素尺寸出发，先推导视觉 token 的精确公式，再逐项汇总 ViT 激活峰值、多模态缓存与 LLM KV Cache 三笔联动显存。

### 2.1 动态分辨率切块（Smart Resize）与视频时序合并

早期多模态模型（如初代 LLaVA）习惯把任意长宽比的图像强行拉伸到固定 336×336，导致文档小字糊成一团。现代主流 VLM（以 Qwen2.5-VL、Qwen3-VL 与 Qwen4-VL 为代表）普遍采用原生动态分辨率切块算法 `smart_resize`：保持原图长宽比不变，把高和宽对齐到步长因子 $`f = p \times m`$ 的整数倍，其中 $`p`$ 为 ViT 的 `patch_size`（Qwen3-VL 为 14，Qwen4-VL 为 16），$`m`$ 为空间合并系数 `spatial_merge_size`（两者均为 2，因此 Qwen3-VL 的 $`f = 28`$，Qwen4-VL 的 $`f = 32`$）。

给定原始分辨率 $`(H, W)`$ 与配置的像素上下限 $`[P_{\min}, P_{\max}]`$，缩放后的目标尺寸 $`(\bar{H}, \bar{W})`$ 按三步确定：

1. 先按四舍五入对齐步长：$`\bar{H} = \max(f, \operatorname{round}(H / f) \cdot f)`$，$`\bar{W} = \max(f, \operatorname{round}(W / f) \cdot f)`$。
2. 若像素总数超上限（$`\bar{H} \cdot \bar{W} > P_{\max}`$），按等比缩放系数 $`\beta = \sqrt{(H \cdot W) / P_{\max}}`$ 向下对齐步长：
$$\bar{H} = \max\!\left(f,\; \left\lfloor \frac{H}{\beta f} \right\rfloor f\right), \qquad \bar{W} = \max\!\left(f,\; \left\lfloor \frac{W}{\beta f} \right\rfloor f\right)$$
3. 若像素总数低于下限（$`\bar{H} \cdot \bar{W} < P_{\min}`$），按 $`\beta = \sqrt{P_{\min} / (H \cdot W)}`$ 向上对齐步长。

对齐完成后，ViT 处理的原始 patch 数量 $`N_{\text{patch}}`$ 与经 $`m \times m`$ 空间合并后注入 LLM 的视觉 token 数量 $`N_{\text{vis}}`$ 满足精确的整数倍关系：

$$N_{\text{patch}} = \frac{\bar{H}}{p} \cdot \frac{\bar{W}}{p}, \qquad N_{\text{vis}} = \frac{\bar{H}}{f} \cdot \frac{\bar{W}}{f} = \frac{N_{\text{patch}}}{m^2}$$

再加上首尾两个模态边界标记 `<|vision_start|>` 与 `<|vision_end|>`，单张图像在 LLM 序列中占据的总长度为 $`N_{\text{vis}} + 2`$。

对于视频输入，模型按帧率 $`\text{fps}`$ 抽样并受限于上限 `max_frames`，得到采样帧数 $`F = \min(F_{\max}, \max(\tau, \operatorname{round}(T \cdot \text{fps})))`$，其中 $`\tau`$ 为时间维切块步长 `temporal_patch_size`（Qwen3-VL 与 Qwen4-VL 均为 2，即每相邻 2 帧在 3D 卷积处融合为一个时间网格）。因此视频的总视觉 token 数为：

$$N_{\text{vis,video}} = \left\lceil \frac{F}{\tau} \right\rceil \cdot \frac{\bar{H}_{\text{frame}}}{f} \cdot \frac{\bar{W}_{\text{frame}}}{f}$$

![动态分辨率与时序合并决定单请求视觉 token 账](assets/28-multimodal-vlm/fig-03.svg)

图里给出 `sim_vlm_budget.py --scenario tokens` 算出的五种典型输入精确对照：在标准像素上限（$`P_{\max} = 1280 \times 28^2`$）下，一张 3840×2160 的 4K 屏幕会被自动压回 728×1316，仅占 1,222 个视觉 token；一旦为了做密集文档 OCR 把 `max_pixels` 放宽到 $`4096 \times f^2`$，单页 A4 300dpi 扫描件就会产生 **16,112 个原始 patch** 和 **4,028 个视觉 token**。这说明调整处理器参数 `max_pixels` 时，实际上是在直接改写系统的最大输入长度上限。

### 2.2 三笔联动显存账本：ViT 激活、多模态缓存与 LLM KV

除去模型静态权重（如 Qwen3-VL-32B BF16 权重约 64 GB、Qwen4-35B-A3B 视觉塔权重 0.89 GB），VLM 运行期的动态 GPU 显存由三笔账联动组成：

$$M_{\text{dyn}} = M_{\text{ViT,act}} + M_{\text{enc\_cache}} + M_{\text{LLM,KV}} + M_{\text{fixed\_state}}$$

1. **第一笔：ViT 编码激活峰值 $`M_{\text{ViT,act}}`$**。设单次 ViT 前向批处理包含 $`P_{\text{batch}}`$ 个原始 patch（注意是合并前的原始 patch，而不是合并后的视觉 token），视觉塔隐藏维为 $`H_v`$、注意力头数为 $`n_{h,v}`$、激活精度为 BF16（2 字节）。采用 FlashAttention 时，不需要在 HBM 中物化 $`O(P^2)`$ 注意力分数矩阵，主要临时张量为 QKV 投影（$`3 H_v`$）、注意力输出（$`H_v`$）、4 倍宽 MLP 中间层（$`4 H_v`$）及残差归一化缓冲（$`2 H_v`$），合计约 $`10 H_v`$：
$$M_{\text{ViT,FA}} \approx \frac{10 \cdot P_{\text{batch}} \cdot H_v \cdot 2}{\text{TP}_{\text{act}}}$$
若因驱动或算子不兼容退回 eager 注意力，每层全局注意力会额外物化 $`n_{h,v} \cdot P_{\text{batch}}^2 \cdot 2`$ 字节的分数矩阵。对于 120 帧长视频（单请求 122,880 原始 patch），FlashAttention 激活为 **3,000.0 MiB**，而 eager 注意力理论峰值高达 **463,800.0 MiB（452.9 GiB）**，这正是现代 VLM 视觉塔必须同时依赖窗口注意力与 FlashAttention 的物理原因。

2. **第二笔：多模态缓存 $`M_{\text{enc\_cache}}`$ 与主机处理器缓存**。vLLM V1 把缓存分在主机内存与 GPU 显存两层：
   - **主机侧 `--mm-processor-cache-gb`**（默认 4 GiB）：在 API Server 进程内存里缓存解码缩放后的原始像素张量，省去重复图像解码与缩放的 CPU 耗时；
   - **GPU 侧 `EncoderCacheManager`**：在显存里缓存 ViT 与 Patch Merger 产出的视觉嵌入张量。每个视觉 token 占 $`H_{\text{llm}} \cdot b_{\text{embed}}`$ 字节（Qwen3-VL-32B 隐藏维 5,120、BF16 占 **10 KiB/token**；Qwen4-VL-35B 隐藏维 2,048、BF16 占 **4 KiB/token**）。配置 65,536 token 容量的 GPU 编码缓存，在 Qwen3-VL-32B 上只消耗 **640.0 MiB**，在 Qwen4-VL-35B 上只消耗 **256.0 MiB**。不到 1 GiB 的显存投入，换来的是整个 ViT 前向计算的彻底跳过。

3. **第三笔：LLM KV Cache $`M_{\text{LLM,KV}}`$**。这是动态显存里占比最大的一项。在并发度为 $`B`$、单请求文本长度 $`L_{\text{txt}}`$、视觉 token 数 $`L_{\text{vis}}`$、单 token KV 字节数 $`c_{\text{kv}} = 2 \cdot L_{\text{llm}} \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b_{\text{kv}}`$ 下（Qwen3-VL-32B 为 64 层、8 KV 头、128 维、BF16，单 token 占 **256 KiB**）：
$$M_{\text{LLM,KV}} = \frac{B \cdot (L_{\text{txt}} + L_{\text{vis}}) \cdot c_{\text{kv}}}{\text{TP}}$$

![只看文本 token 会把 VLM 动态显存低估 5 到 46 倍](assets/28-multimodal-vlm/fig-02.svg)

图里的五组对照直观揭示了显存压力的转移路径：在 Qwen3-VL-32B（标准全注意力 BF16 KV）上，16 并发两页高清 OCR 请求的 LLM KV 吃掉 **33,248.0 MiB（32.47 GiB）**，其中文本只占 1,024.0 MiB，97% 的显存全部被视觉 token 的 KV 拿走。而换到混合注意力加原生 NVFP4 KV 的 Qwen4-35B-A3B（见 [VLLM-27｜实战｜Qwen4-35B-A3B 部署：原生 NVFP4 KV 与 n-gram 主机卸载](./27-qwen4-35b-a3b-deploy.md)，每 token 主 KV 加 Indexer 仅 5.938 KiB）后，同样 16 并发两页高清 OCR 的 LLM KV 骤降 43 倍至 **771.1 MiB**，此时动态显存里的大头反而转移成了 GDN 固定状态（1,968.0 MiB）与 ViT 激活峰值（1,416.1 MiB）。架构不同，三笔账的主次顺序会随之翻转，必须每次按公式重算。

---

## 第 3 章 vLLM V1 多模态输入管线源码脉络

理解了账本之后，再沿一条多模态请求的生命周期走读 vLLM V1 源码（基线对照主干 `6f7845a` 与 `v0.35.0`，按类名与函数名在 `vllm/multimodal/` 与 `vllm/v1/core/` 定位即可）。

### 3.1 `MultiModalRegistry` 与 `MultiModalProcessor`：把预处理留在 API Server

V0 时代，vLLM 曾在模型前向或 Engine 线程里穿插部分图像预处理，导致异步调度循环被同步解码阻塞。V1 重写把整套多模态输入准备收口到 API Server 进程的 `InputProcessor` 中，核心组件位于 `vllm/multimodal/registry.py` 与 `vllm/multimodal/processing.py`：

1. **`MultiModalRegistry`**：每个支持多模态的模型类通过装饰器 `@MULTIMODAL_REGISTRY.register_processor(...)` 绑定三件东西——处理器类 `BaseMultiModalProcessor`、处理元信息 `BaseProcessingInfo`（负责暴露模型支持的最大像素、最大图像数与占位 token 估算）以及虚拟输入生成器 `BaseDummyInputsBuilder`（供启动期 `profile_run` 构造最坏情况的假图像来探测 ViT 峰值显存）。
2. **`MultiModalProcessor.apply()`**：收到请求后，处理器先把图像与视频解码并执行 `smart_resize`，再调用 HF processor 产出模型专属的张量字典（例如 Qwen-VL 的 `pixel_values` 与 `image_grid_thw`），最后将 prompt 里的单个 `<image>` 标记展开成精确长度的 `<|image_pad|>` 占位符序列，并记录每一项多模态对象在 `prompt_token_ids` 中的精确位置区间。
3. **启动期内存探测与 `--limit-mm-per-prompt` 的真实作用**：很多运维以为 `--limit-mm-per-prompt '{"image": 6}'` 只是入口校验拦截参数。实际上在 `EngineCore` 启动执行 `determine_available_memory()` 做显存探测时，`BaseDummyInputsBuilder` 会严格按这个上限构造虚拟满载多模态 batch 跑一遍真实 ViT 前向，测出安全激活峰值后再把剩余显存划给 KV 块池。把 `--limit-mm-per-prompt` 设得过大（例如随手写 64 张图），即便线上实际请求只带 2 张图，启动期探测也会扣掉巨量激活预留，平白缩小可用 KV 池。

### 3.2 `MultiModalFeatureSpec` 与 `MultiModalHasher`：脱离 URL 的像素内容哈希

在 `vllm/multimodal/inputs.py` 与 `vllm/multimodal/hasher.py` 中，vLLM V1 用两套精巧的数据结构解耦了「对象身份」与「传输方式」：

- **`MultiModalFeatureSpec`**：替代了早期的扁平字典，为每条请求里的每一个图像、视频或音频对象封装四项元数据：`data`（预处理后的张量字典）、`modality`（模态名）、`identifier`（唯一内容摘要字符串 `mm_hash`）与 `mm_position`（记录 `offset` 起始偏移、`length` 占位 token 数与 `is_embed` 标记的 `PlaceholderRange`）。有了 `PlaceholderRange`，调度器无需触碰像素数据就能在 O(1) 时间内知道某个 token 范围落在哪张图内部。
- **`MultiModalHasher`**：生产环境里，同一张商品主图或同一套业务表单经常因为 CDN 域名轮换、对象存储临时签名过期或不同业务方重新 Base64 编码而拥有完全不同的 URL 字符串。`MultiModalHasher.hash_kwargs()` 绕过 URL 与文件名，直接对解码后的 `PIL.Image` 字节缓冲区、NumPy 数组或 PyTorch Tensor 原始内存视图连同 `shape`、`dtype` 和模态名一起执行流式哈希（SHA-256 或 BLAKE3 兼容路径），生成确定性的 `mm_hash`。这意味着两个不同用户分别上传同一份 PDF 截图，只要像素一致，就能在处理器缓存、编码器缓存和 LLM KV 前缀缓存三处同时命中。

### 3.3 `EncoderCacheManager`、`--mm-encoder-tp-mode` 与 EC 编码预填充分离

请求穿过 API Server 进入 `EngineCore` 后，调度器在 `vllm/v1/core/encoder_cache_manager.py` 与 `vllm/v1/core/sched/scheduler.py` 里协同管理视觉编码资源：

1. **`EncoderCacheManager` 的三态生命周期**：管理一个以 token 数为容量单位的 GPU 视觉嵌入池（维护 `cached` 映射、`freed` LRU 队列和当前在途引用计数 `ref_cnt`）。
   - **检查（`check_and_update_cache`）**：按 `mm_hash` 查表；命中则增加引用计数并跳过本步 ViT 编码。
   - **预留（`allocate`）**：未命中时，检查本步剩余的 `encoder_compute_budget` 与缓存池空闲槽位；空间不足时按 LRU 从 `freed` 队列驱逐已完成预填充的历史图像嵌入。
   - **释放（`free_encoder_input`）**：一旦该张图像对应的占位 token 全部完成 LLM Prefill 并写入 Paged KV Cache，其引用计数归零并回退到 `freed` 队列（缓存保留供后续同图复用，直到显存槽位紧张被淘汰）。
2. **`--mm-encoder-tp-mode` 的两种并行切法**：在多卡张量并行（TP ≥ 2）下，ViT 权重本身通常很小（0.4B 到 6B），但每层都要做 AllReduce 同步。vLLM 提供两种模式：
   - **`weights`（默认）**：按常规 TP 把 ViT 每一层的 QKV 与 MLP 权重切分到多张卡，激活也按 TP 分摊，适合超大规模视觉塔（如 6B 参数的 InternViT-6B）；缺点是每次编码多张小图时，小矩阵 AllReduce 通信延迟占比较高。
   - **`data`（数据并行编码）**：每张 TP 卡保存一份完整 ViT 权重（对 Qwen3-VL 或 Qwen4-VL 这种 0.5B 到 1B 视觉塔仅多占 1 到 2 GiB），调度器把同一 batch 里的多张不同图像均匀分摊到各张 TP 卡独立编码，最后只需一次 AllGather 汇总视觉嵌入。当单请求带多张图或高并发多图场景跑 TP4 与 TP8 时，`--mm-encoder-tp-mode data` 能大幅消除 ViT 内部通信开销，同时把每卡处理的原始 patch 数缩小到 $`1/\text{TP}`$，对全局注意力激活的削减更剧烈。
3. **EC 分离（Encoder-Prefill Disaggregation）**：沿用 VLLM-15 的 PD 分离思路，vLLM V1 引入了独立的编码器连接器（EC Connector），允许把专跑 ViT 的 Encoder 实例（E 实例，只需较便宜的算力卡或低显存卡）与专跑 LLM Prefill 和 Decode 的实例（P 与 D 实例）解耦。E 实例只算 ViT 并把紧凑的 `mm_embeds` 经共享内存或 RDMA 推送给 P 实例——注意传输量非常小：1 张 1,225 token 的图像嵌入在 Qwen3-VL-32B 下只有 **12.0 MiB**，在 40 GB/s 互联上传输耗时仅 **0.3 ms**，比传输动辄数百兆的 KV Cache 轻量一个数量级。EC 分离让重型视频或超高分辨率图像的 ViT 计算完全移出 LLM 关键路径，不再打断 P 和 D 实例的稳定步进节奏。

---

## 第 4 章 图像前缀缓存与 Chunked Prefill 交汇：边界、驱逐与 SGLang 对照

多模态推理在调度器内部最容易出 Bug 也最影响性能的交叉点，是图像与 Chunked Prefill 及 Automatic Prefix Caching（APC）同时开启时的交互逻辑。

### 4.1 跨块图像边界不可截断的原因与预算空洞

在纯文本场景（见 [VLLM-06｜原理｜Chunked prefill 与异步调度：一步装多少 token](./06-chunked-prefill.md)）里，如果 `max_num_batched_tokens = 4096`，一个 8,000 token 的 prompt 可以丝滑地切成 4,096 + 3,904 两步执行。换成多模态输入后，事情多了一条硬约束：**在单步编码与注入链路中，不能把同一张图像的占位区间随意截成两半，更不能在编码器还没产出完整 `mm_embeds` 时就开始计算该图像区间的 LLM 注意力**。

具体来看 vLLM V1 调度器里 `encoder_budget` 与 `token_budget` 的双重约束：

- 设当前调度步剩余 LLM token 预算为 $`R_{\text{tok}}`$，剩余编码器计算预算为 $`R_{\text{enc}}`$。
- 当调度器扫描一条待预填充请求，推进到某张图像 $`i`$ 的 `PlaceholderRange(offset, length)` 时：
  - **情况 A（余量不足以装下整图）**：若当前步已经装入了一部分前置文本或前几张图（$`R_{\text{tok}} < \text{max\_num\_batched\_tokens}`$），但剩余预算 $`R_{\text{tok}} < \text{length}`$，且该图像尚未编码或模型配置不允许跨步切分视觉输入，调度器只能把当前步的预填充截断在 `offset` 之前，把整张图像 $`i`$ 推迟到下一步。这部分被放弃的 $`R_{\text{tok}}`$ 就形成了**步进预算空洞**。
  - **情况 B（单张图超过整步上限）**：如果业务把 `max_pixels` 调得很大，单张高清图达到 4,028 token，而 `max_num_batched_tokens` 被误设成 2,048，就会触发硬矛盾——要么启用局部视觉切片（要求 `EncoderCacheManager` 先整图算完并跨步分段拷贝，额外增加缓冲占用），要么被迫临时放宽单步预算或直接报配置校验错误。在生产配置里，一条必须守住的底线是：**`max_num_batched_tokens` 至少要大于单张最大图像视觉 token 数加上并发 decode 请求数的总和**。

![单张图像不可跨块截断，预算余量不足须整张推迟](assets/28-multimodal-vlm/fig-04.svg)

图里画出了 6 图问答（文本 512 + 6 张 1,225 token 图像）在 `max_num_batched_tokens = 4096` 下的三步排布：第 1 步装入文本 512 与前两张图合计 2,962 token 后，余量 1,134 token 比第 3 张图的 1,225 token 少了 91 token，第 3 张图被迫整张推迟到第 2 步，造成第 1 步 27.7% 的预算浪费。把 `max_num_batched_tokens` 适当调到 8,192 后，单步即可装入文本加全部 6 张图，边界推迟直接归零。

### 4.2 图像前缀命中机制、高并发 LRU 驱逐与两级缓存协同

图像怎么参与 LLM 的 Automatic Prefix Caching（见 [VLLM-08｜原理｜前缀缓存与混合 KV 管理：块哈希、驱逐与 Jenga](./08-prefix-caching.md)）？

单纯按 token ID 做链式块哈希会立刻出错——因为所有图像在 `prompt_token_ids` 里填的都是同一个占位 ID（例如 `<|image_pad|>`）。如果两张完全不同的猫和狗照片都展开成 1,225 个相同的 `<|image_pad|>` ID，纯 token 哈希会把它们算成完全相同的 KV 块，引发灾难性的「张冠李戴」错乱。

vLLM V1 的解法落在 `vllm/v1/core/kv_cache_utils.py` 的 `generate_block_hash_extra_keys()` 中：

![内容哈希把不同 URL 的同图映射为同一前缀块](assets/28-multimodal-vlm/fig-06.svg)

- 构造每一个 16-token 满块的 `BlockHash` 时，系统检查该块的 `[start_idx, end_idx)` 是否与请求里的任何 `MultiModalFeatureSpec.mm_position` 有交集；
- 一旦有交集，就把 `(mm_hash, relative_offset_inside_item)` 打包进 `extra_keys`，连同前驱块哈希与当前 16 个 token ID 一起算链式哈希。
- 因此，**只有像素内容哈希完全一致、且前置文本与前序图像完全一致的满块，才会命中 LLM KV 前缀缓存**。命中后，这条请求连 ViT 编码都不必跑（调度器直接跳过 `num_computed_tokens` 之前的视觉对象），一步直达增量 Prefill。

这带来了高并发下**两级缓存的分工差异**：
- **前缀完全一致（如多轮 GUI Agent）**：第 4 轮请求携带前 3 轮的历史截屏与对话，前面 3 张图直接命中 LLM KV 前缀缓存，连 ViT 和注意力计算全部跳过；只有第 4 轮新截屏需要过 ViT 和增量 Prefill。
- **同图不同前缀（如多图电商对比问答）**：用户 A 问「图 1 和图 2 哪个更轻」，用户 B 问「图 2 的材质说明是什么」。因为图 2 出现的位置和前文完全不同，LLM KV 链式哈希必然失配；但 `EncoderCacheManager` 按独立的 `mm_hash` 索引，**图 2 的视觉嵌入依然命中编码缓存**，省掉整个 ViT 编码耗时，只算 LLM Prefill。

在高并发场景下，两级缓存的容量配比决定了是否会发生 LRU 抖动：如果 `EncoderCacheManager` 容量小于「并发活跃去重图像总视觉 token 数」，热图刚编码完还没等下一次查询到来就被新请求挤出队列，缓存命中率会断崖下跌。

### 4.3 与 SGLang Radix 图像前缀树的工程取舍对照

把 vLLM V1 的方案和 SGLang（RadixAttention 多模态扩展）摆在一起看，两者的分歧本质上是块级哈希表与基数树架构在多模态维度上的自然延续：

| 对比维度 | vLLM V1 多模态管线 | SGLang 多模态 RadixAttention | 工程取舍与适用边界 |
|---|---|---|---|
| 图像标识方式 | `MultiModalHasher` 按像素字节算内容哈希 `mm_hash` | 同样对图像像素计算内容哈希，注入多模态 token 唯一键 | 两边都避开了 URL 漂移坑，跨签名链接均可命中 |
| LLM 前缀复用粒度 | 固定 16-token 满块链式哈希（`extra_keys` 混入 `mm_hash` 与块内偏移） | RadixTree 按 token 级节点切分，支持图像边界处精确分裂树节点 | vLLM 查表 O(1) 且天然兼容混合注意力块池；SGLang 不存在尾部不满 16 token 的块碎片 |
| 同图不同前缀复用 | `EncoderCacheManager` 独立缓存 `mm_embeds`，跨前缀跳过 ViT | 依赖独立多模态嵌入缓存或仅在树前缀一致时跳过，早期版本对非前缀同图复用较弱 | 多图乱序组合问答中，vLLM 的独立 `EncoderCacheManager` 优势明显 |
| 编码与预填充调度 | 统一 `Scheduler` 管理 `encoder_budget` 与 `token_budget`，支持 EC 分离 | 显式区分 prefill batch，通过视觉批处理与 overlap 调度器隐藏 CPU 准备开销 | 高分辨率长视频下 vLLM EC 分离更易独立扩缩容；中小分辨率混合负载下两者吞吐接近 |

---

## 第 5 章 离线 CPU 模拟器实算：四类典型工作负载拆账

所有公式和调度规则都已实现在纯标准库模拟器 `28-multimodal-vlm/sim_vlm_budget.py` 中。下面贴出在本机 CPU 上执行 `python3 28-multimodal-vlm/sim_vlm_budget.py --scenario all` 得到的真实完整输出（未删改任何一位数字），再逐一拆解四类工作负载的物理含义。

```text
=== Scenario 1: Dynamic Resolution (Smart Resize) & Video Visual Tokens ===
Input Case                       Profile                    Resized      Patches  VisTok   +2MM
------------------------------------------------------------------------------------------------
Thumb 512x512                    Qwen3-VL-32B (BF16)        504x504        1296     324    326
Square 1024x1024                 Qwen3-VL-32B (BF16)        980x980        4900    1225   1227
GUI 1280x720                     Qwen3-VL-32B (BF16)        728x1288       4784    1196   1198
4K Screen 3840x2160 (std cap)    Qwen3-VL-32B (BF16)        728x1316       4888    1222   1224
A4 300dpi 2480x3508 (HD OCR)     Qwen3-VL-32B HighRes (BF16) 2128x1484      16112    4028   4030
A4 300dpi 2480x3508 (Qwen4-VL)   Qwen4-35B-A3B-VL (NVFP4 KV) 2432x1696      16112    4028   4030

Video Frame Sampling (temporal_patch=2):
Video Case                       Frames TGrids FrameSz     Patches   VisTok
----------------------------------------------------------------------------
Short 30s @ 2fps (448x448)           60     30 448x448       61440     7680
Long 120s @ 1fps (448x448)          120     60 448x448      122880    15360
Long 120s @ 1fps (Qwen4-VL)         120     60 512x512      122880    15360

=== Scenario 2: Three-Part VLM Memory Ledger (TP=1) ===
Workload              Conc  VisTok   ViT-FA   ViT-Eag  EncCache   KV-Txt    KV-All    DynTot UnderEst
                              /req    (MiB)     (MiB)     (MiB)    (MiB)     (MiB)     (MiB)    Ratio
------------------------------------------------------------------------------------------------------
doc_ocr (2pg HD)        16    8056   1573.4  128329.6     640.0   1024.0   33248.0   35461.4    34.6x
multi_img_qa (6img)     16    7350   1435.5  106948.2     640.0   2048.0   31448.0   33523.5    16.4x
long_video (120f)        8   15360   3000.0  463800.0     640.0    768.0   31488.0   35128.0    45.7x
gui_agent (4-turn)      16    4784    233.6    3027.4     640.0   4800.0   23936.0   24809.6     5.2x
doc_ocr Qwen4-NVFP4     16    8056   1416.1  128172.2     256.0     23.8     771.1    4411.2     2.2x

=== Scenario 3: Four VLM Workloads Pipeline Simulation (Qwen3-VL-32B, 40 reqs) ===
Workload        AvgVis AvgTxt  EncHit Evict  AvgViT    AvgQ   AvgPF     P50     P99 Defer  Req/s
                 (tok)  (tok)     (%)          (ms)    (ms)    (ms)    (ms)    (ms)             
---------------------------------------------------------------------------------------------------
doc_ocr           5438    256   16.7%    29    76.7    73.2   356.8   534.6   658.4    54   2.15
multi_img_qa      7350    512   55.8%    53    46.9     6.0   354.9   390.2   470.2    40   2.38
long_video       15360    384   45.0%   107   303.3   127.3   905.8  1564.6  1810.1   160   0.74
gui_agent         2990    750   60.0%     0    17.2     0.0   119.7   132.8   157.5     0   5.89

=== Scenario 4: Encoder Cache OFF vs ON vs EC-Disaggregated ===
Workload       Mode         EncHit   AvgViT     AvgQ  TTFT-P50  TTFT-P99   Req/s
--------------------------------------------------------------------------------
doc_ocr        Cache-OFF      0.0%    92.1ms    88.7ms    534.6ms    658.4ms    2.15
doc_ocr        Cache-ON      16.7%    76.7ms    73.2ms    534.6ms    658.4ms    2.15
doc_ocr        EC-Disagg     16.7%    76.7ms    43.3ms    468.9ms    660.5ms    2.15
multi_img_qa   Cache-OFF      0.0%   107.8ms   833.4ms   1274.8ms   2129.6ms    2.16
multi_img_qa   Cache-ON      55.8%    46.9ms     6.0ms    390.2ms    470.2ms    2.38
multi_img_qa   EC-Disagg     55.8%    46.9ms     0.0ms    390.8ms    464.6ms    2.38
long_video     Cache-OFF      0.0%   551.5ms  2053.1ms   3495.6ms   5672.2ms    0.69
long_video     Cache-ON      45.0%   303.3ms   127.3ms   1564.6ms   1810.1ms    0.74
long_video     EC-Disagg     45.0%   303.3ms   112.2ms   1323.0ms   1599.4ms    0.74
gui_agent      Cache-OFF      0.0%    43.5ms    80.7ms    150.0ms    676.1ms    5.47
gui_agent      Cache-ON      60.0%    17.2ms     0.0ms    132.8ms    157.5ms    5.89
gui_agent      EC-Disagg     60.0%    17.2ms     0.0ms    133.1ms    157.8ms    5.89
```

![编码器缓存与 EC 分离按图像复用率和帧长选型](assets/28-multimodal-vlm/fig-05.svg)

把四类工作负载的实算结果摆在一起拆解，可以得出四条清晰的部署判断：

1. **高清文档 OCR（`doc_ocr`）**：每页 A4 300dpi 文档产生 4,028 视觉 token，双页即 8,056 token，16 并发动态显存 34.63 GiB（低估 34.6 倍）。因为业务文档大多唯一，编码缓存命中率仅 16.7%，且单页 4,028 token 几乎顶满 4,096 步进预算，导致 40 请求出现 **54 次**边界推迟。开启 EC 分离后，排队耗时从 73.2 ms 降到 43.3 ms、P50 从 534.6 ms 降到 **468.9 ms**；优化重点是调高 `max_num_batched_tokens` 到 8,192 以上，并在支持硬件上改用 FP8 或 NVFP4 KV（如 Qwen4-VL 直接把动态显存从 34.63 GiB 压到 4.31 GiB）。
2. **多图对比问答（`multi_img_qa`）**：单请求 6 张 1024×1024 图合计 7,350 视觉 token，其中约半数来自热门商品库或报表模板。关闭编码缓存时，平均 ViT 耗时 107.8 ms，叠加上到达间隔 420 ms 导致严重排队（平均排队 **833.4 ms**，TTFT P99 高达 **2,129.6 ms**）；打开 640 MiB 的 `EncoderCacheManager` 后，55.8% 的图像命中直接把平均 ViT 压回 46.9 ms，排队瞬间归零到 6.0 ms，TTFT P99 骤降 **77.9%** 到 **470.2 ms**。这是编码缓存性价比最高的典型场景。
3. **长视频抽帧分析（`long_video`）**：120 秒 1fps 视频包含 122,880 原始 patch 与 15,360 视觉 token，即便只跑 8 并发动态显存也要 34.30 GiB（文本估算低估 45.7 倍）。关闭缓存时平均 ViT 高达 **551.5 ms**，队列积压超过 2 秒、P99 恶化到 **5,672.2 ms**。开启 65,536 token 编码缓存后，热门视频命中 45.0% 把 P99 拉回 1,810.1 ms，但仍发生 107 次驱逐（单个视频就吃掉近四分之一缓存容量）；进一步开启 EC 分离后，ViT 编码与 LLM Prefill 流水线重叠，P50 再降 15.4% 至 **1,323.0 ms**，P99 降至 **1,599.4 ms**。长视频场景必须放大编码缓存容量并优先考虑 EC 分离。
4. **图文混排 GUI Agent（`gui_agent`）**：10 条会话各执行 4 轮操作，每轮追加一张 1280×720 截屏（1,196 视觉 token）。由于历史截屏和对话前缀严格递增，同时吃到 `EncoderCacheManager`（命中 60.0%、0 次驱逐）与 LLM 前缀缓存红利，平均 ViT 只有 **17.2 ms**，TTFT P50 压到 **132.8 ms**、P99 压到 **157.5 ms**，吞吐达 5.89 req/s。此时强行拆成 EC 分离反而平白多出 0.3 ms 传输延迟与运维复杂度，同卡开启前缀缓存加编码缓存即是最优形态。

---

## 第 6 章 调参手册、排障清单与上线核对清单

### 6.1 核心启动参数对照表

在生产环境部署 Qwen3-VL、Qwen4-VL 或 InternVL 等多模态模型时，优先核对以下 6 个直接控制显存与流水线的启动参数：

| 启动参数 | 作用与底层对应模块 | 推荐配置策略 | 误配后果 |
|---|---|---|---|
| `--limit-mm-per-prompt` | 限制单请求图像、视频、音频上限，并决定启动期 `profile_run` 虚拟满载探测规模 | 按真实业务 P99 设紧（如 `'{"image": 6, "video": 1}'`），纯文本服务直接加 `--language-model-only` | 随手填 32 或 64 会导致启动期扣除巨额 ViT 激活预留，平白缩小 KV 块池 |
| `--mm-processor-cache-gb` | API Server 主机内存中缓存解码后像素张量的容量（默认 4 GiB） | 多图高复用业务调大到 8 到 16 GiB；内存紧张的容器设 2 GiB 或 0 | 过小导致重复 URL 反复走 CPU 解码与缩放；过大引发容器宿主机内存 OOM |
| `--mm-encoder-tp-mode` | TP ≥ 2 时 ViT 编码的并行方式（`weights` 或 `data`） | 视觉塔 ≤ 2B 且多图并发时优先设为 `data`；超大 6B 视觉塔保持 `weights` | 小视觉塔在 TP4 或 TP8 下用 `weights` 会产生大量小张量 AllReduce 通信开销 |
| `--max-num-batched-tokens` | 单步 LLM 预填充加解码总 token 预算 | 至少大于「单张最大图像视觉 token 数加目标并发 decode 数」（高清 OCR 建议 ≥ 8,192） | 小于单张高分辨率图会触发跨步切分开销或大量边界推迟空洞 |
| `--mm-processor-kwargs` | 覆盖 HF 处理器默认的 `min_pixels`、`max_pixels`、`fps` | 在服务端强行锁死 `max_pixels` 上限（例如常规 QA 锁 1280×28×28，OCR 专池放开到 4096×28×28） | 放任客户端传 4K 或 8K 原图，单请求瞬间吃光整卡 KV 池 |
| `--enable-prefix-caching` | 启用 V1 块级前缀缓存（默认开启，自动混入 `mm_hash`） | 多轮 GUI Agent、共享模板问答保持开启；确认日志无禁用告警 | 关闭后多轮历史截屏每轮全量重算 LLM Prefill，TTFT 暴涨 3 到 5 倍 |

一份面向 2×H100 80G（TP2）运行多图与文档混合负载的参考起服命令：

```bash
vllm serve Qwen/Qwen3-VL-32B-Instruct \
  --tensor-parallel-size 2 \
  --kv-cache-dtype fp8 \
  --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"image": 8, "video": 1}' \
  --mm-processor-cache-gb 12 \
  --mm-processor-kwargs '{"max_pixels": 1605632}' \
  --max-num-batched-tokens 8192 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.90
```

### 6.2 五类高频多模态故障排查表

| 线上现象 | 根因定位 | 排查命令与修复手段 |
|---|---|---|
| 启动正常，高分辨率图片一进来立即 CUDA OOM | 业务实际图像分辨率超过启动期 `profile_run` 假图尺寸，或 ViT 退回 eager 注意力物化 $`O(P^2)`$ 矩阵 | 在服务端通过 `--mm-processor-kwargs` 钉死 `max_pixels`；核对启动日志确认 ViT 启用 FlashAttention 而非 SDPA eager 回退 |
| 同图反复请求但 `EncoderCache` 命中率持续接近 0% | 客户端每次上传前对图片做了有损重压缩（JPEG 质量漂移或随机水印），导致像素字节改变、`mm_hash` 全部不同 | 在网关层规范化图像上传（直接透传原图字节或统一无损缓存键），验证同图两次请求的 `mm_hash` 一致性 |
| 视频请求进来时，同卡纯文本 decode 的 ITL 出现 300 ms 以上毛刺 | 未命中缓存的 120 帧视频在同卡串行霸占 ViT 编码数百毫秒，阻塞所有 running 序列 | 调小视频抽帧 `fps` 或单帧 `max_frame_pixels`；流量达到阈值后拆分独立长视频池或启用 EC 编码预填充分离 |
| GPU 利用率只有 40%，但请求排队积压、API Server CPU 占满 | 单进程 API Server 的 Pillow 解码、resize 与 ZMQ 大张量序列化耗尽单核或少数核 | 增加 `--api-server-count` 水平扩展前端进程，开启 `--mm-processor-cache-gb` 减少重复解码 |
| 6 图请求无缓存失配，但 Prefill 耗时比理论慢 20% 到 30% | `max_num_batched_tokens` 偏小导致单步余量装不下整张图，连续发生图像边界推迟与空洞 | 用 `sim_vlm_budget.py` 核算单图 token 数，把 `--max-num-batched-tokens` 抬升至单图 token 的 4 倍以上 |

### 6.3 上线前八条核对清单

1. **像素上限服务端锁死**：确认 `--mm-processor-kwargs` 已明确限制 `max_pixels` 与视频 `max_frames`，不允许客户端无约束输入超大分辨率原图。
2. **多模态数量上限贴合业务**：确认 `--limit-mm-per-prompt` 按真实业务 P99 设置，未随意放大导致启动期浪费 KV 显存预留；纯文本部署显式加 `--language-model-only`。
3. **三笔显存账全额对账**：用 `sim_vlm_budget.py --scenario mem` 算清目标并发下的 ViT 激活峰值、编码缓存与视觉加文本总 KV，并与启动日志 `Available KV cache memory` 逐项核对。
4. **单步预算覆盖整图边界**：确认 `--max-num-batched-tokens` 严格大于单张最大图像视觉 token 数加最大并发 decode 数，避免步进空洞。
5. **多卡 ViT 并行模式选对**：TP ≥ 2 且视觉塔 ≤ 2B 时优先验证 `--mm-encoder-tp-mode data` 的吞吐收益与显存余量。
6. **缓存容量匹配热图工作集**：核对 GPU `EncoderCacheManager` 容量与主机 `--mm-processor-cache-gb` 足以容纳高频复用图像（如热门商品图、GUI 截屏），观察驱逐速率未发生剧烈抖动。
7. **内容哈希有效性验收**：用两条带不同临时签名 URL 但像素字节一致的测试图压测，确认日志与指标里编码缓存及 KV 前缀缓存均正常命中。
8. **EC 分离按负载决定**：仅在重 ViT 长视频或超高清文档并发且同卡 ITL 毛刺不可接受时引入 EC 分离；高复用多轮 Agent 优先用同卡编码缓存加前缀缓存，控制架构复杂度。

---

## 诚实清单（边界与未实测项）

- **离线 CPU 仿真口径**：本机未连接真机多卡 Hopper GPU，`sim_vlm_budget.py` 中的 ViT 耗时基于第一性原理层数与隐藏维 FLOPs（线性投影 $`24 P H_v^2`$ 加全局与窗口注意力）按 380 TFLOPs 有效算力估算，LLM Prefill 按 14,500 tok/s（Qwen3-VL-32B BF16）估算，实际部署须用 `vllm bench serve` 携带真实图像集复测。
- **动态分辨率适配范围**：`smart_resize` 实现严格对齐 Qwen2.5-VL、Qwen3-VL 与 Qwen4-VL 家族；对于采用固定多瓦片切分（AnyRes，如 LLaVA-OneVision 或 InternVL 动态分块）的模型，单图 token 数为（瓦片数加 1 张缩略图）乘以单瓦片 token 数，但三笔显存账与不可截断边界规律完全一致。
- **EC 分离传输开销近似**：模拟器中 EC 分离的嵌入传输按 40 GB/s 互联带宽线性估算，未计入跨机控制面握手抖动与拥塞退避，真实集群部署须结合 RDMA 实测延迟校准。

## 参考文献

[1] vLLM Docs. Multimodal Inputs & Processor Cache <https://docs.vllm.ai/en/latest/features/multimodal_inputs/>

[2] vLLM Project. `vllm/multimodal/hasher.py` (`MultiModalHasher`), `vllm/multimodal/inputs.py` (`MultiModalFeatureSpec`), `vllm/v1/core/encoder_cache_manager.py` (`EncoderCacheManager`). GitHub <https://github.com/vllm-project/vllm>

[3] vLLM Project. Disaggregated Encoder-Prefill Serving (EC Disaggregation) RFC & Design Docs. GitHub <https://docs.vllm.ai/en/latest/design/arch_overview/>

[4] Bai S, et al. Qwen2.5-VL Technical Report (Dynamic Resolution Smart Resize & Windowed ViT). arXiv (2025) <https://arxiv.org/abs/2502.13923>

[5] Qwen. Qwen4-35B-A3B `config.json` (27-layer `qwen4_moe_vision`, `patch_size=16`, `spatial_merge_size=2`). Hugging Face <https://huggingface.co/Qwen/Qwen4-35B-A3B>

[6] Zheng L, et al. SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention). NeurIPS (2024) <https://arxiv.org/abs/2312.07104>

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-vllm/blob/main/colab/28-multimodal-vlm.ipynb) · 上一章：[VLLM-27｜实战｜Qwen4-35B-A3B 部署：原生 NVFP4 KV 与 n-gram 主机卸载](./27-qwen4-35b-a3b-deploy.md) · 下一章：[VLLM-29｜专题｜Agentic Serving 与前缀感知集群路由：多轮 KV 保活、工具暂停与 llm-d 调度](./29-agentic-serving-router.md) · [目录](./README.md)
