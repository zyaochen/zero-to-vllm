# VLLM-30｜前沿｜V1 确定性、精度对齐与插件扩展：批不变算子、多流 Trace 归因与多平台入口

> **这篇文档解决什么问题**：在 vLLM V1 引擎走向大规模生产后，工程团队最常踩中三类深水区问题：第一，即便 `SamplingMetadata` 已经按请求隔离了随机源，动态批处理下的 Split-KV、Piecewise `torch.compile` 分段图与量化打包差异，依然会让 RL 采样与回归验证出现难以定位的数值漂移；第二，做容量压测与三流并发（计算、NCCL 与 NIXL KV 传输）剖析时，混入过载被支配点与跨流直接累加 kernel 耗时，会把严重违约的并发档或 159.3% 的虚假 GPU 忙碌度当成优化依据；第三，为了接入定制加速芯片、私有模型或企业级观测而长期维护源码 Fork，每次上游发版都会付出惨痛的合并成本。本篇把这三条线全部落进 vLLM V1 的源码契机与可运行模拟器，形成与姐妹仓 SGL-29、SGL-30 严密对称的工程收口。

**阅读地图**：导读先给出五条量化结论；第 1 章拆解 vLLM V1 在采样、编译归约与运行时三层的非确定性来源与 `VLLM_BATCH_INVARIANT` 取舍；第 2 章建立以 `--enforce-eager` 和 `-O0` 为参照的逐层二分定位流程与量化两段误差拆解，并对比 SGLang 对齐路径；第 3 章剖析 `vllm bench serve` 的 Pareto 非支配前沿、双口径 Goodput、三流 Trace 区间并集归因，以及 V1 双微批重叠 DBO 拐点与 DCP 全局 `logsumexp` 精确合并；第 4 章完整拆解 vLLM 四组 `entry_points` 插件发现、硬件优先级判定与 Out-of-Tree `CustomOp` 的 `register_fake`、CUDA Stream 透传红线；第 5 章贴出 `sim_vllm_align_plugin.py` 全部真实运行输出；第 6 章提供生产命令模板、排障表与上线核对清单。

**代码**：配套目录 [`30-determinism-alignment-plugins/`](../30-determinism-alignment-plugins/) 包含纯 Python 3.11+ 标准库模拟器 `sim_vllm_align_plugin.py` 与 9 个单元测试 `test_vllm30.py`，在线运行见 [Colab 入口](https://colab.research.google.com/github/zyaochen/zero-to-vllm/blob/main/colab/30-determinism-alignment-plugins.ipynb)。

## 导读：五条量化结论

1. **Split-KV 切分数变动即可在末位制造不可逆漂移**：在 2,048 token 序列上对比单趟归约与 16 路 Split-KV 归约，即便完全使用双精度浮点且数学等价，输出也会产生 `9.714e-17` 的浮点非结合偏差（`bit_eq = False`）；在 BF16 与动态批处理下，该量级放大到 $`10^{-4}`$ 到 $`10^{-3}`$，撞上窄余量位置即触发贪心翻盘。
2. **先关编译建 Eager 基线再二分定位，36 层模型只需 5 次探针**：面对 `torch.compile` 分段图与定制核函数引入的精度回归，先用 `--enforce-eager` 跑固定 `input_ids` 参照，再沿层号做 Teacher Forcing 二分搜索，5 次探针即可锁定第 23 层首发漂移；在量化回归样例中，方案固有损失相对 L2 仅 0.0036（KL 0.00057），而实现误差高达 0.0270（KL 0.03788），两段拆解立刻区分算法局限与代码缺陷。
3. **三流并发下直接求和会虚增到 159.3%，并发 64 吞吐微涨但达标率雪崩至 31%**：在计算流、NCCL 通信流与 NIXL KV DMA 流三路并发的 140.0 μs 窗口内，原始 kernel 累加高达 223.0 μs（159.3%），改用闭区间并集才还原出 137.0 μs（97.9%）的真实忙碌与 86.0 μs 并发重叠；容量扫描中并发 48 被并发 32 严格支配，并发 64 虽然总吞吐微涨 3% 但 SLO 达标率跌至 31%，必须同时报 Goodput 与达标率。
4. **DBO 双微批重叠存在 64 到 128 tok/GPU 拐点，DCP 全局 LSE 合并达机器精度**：Decode 阶段每卡仅 32 token 时开启 DBO 会令吞吐倒退 **24.5%**，只有跨过拐点推到 256 tok/GPU 才兑现 **+24.8%** 收益；4 卡 Decode Context Parallel 的全局 `logsumexp` 合并相对全量单卡注意力最大绝对误差仅 `7.980e-17`。
5. **零 Fork 插件化须守住优先级、白名单与 FakeTensor 三条线**：vLLM 四组 `entry_points` 依赖安装期 `.dist-info` 元数据而非 `PYTHONPATH`；经硬件探测与 `VLLM_PLUGINS` 白名单门控，可保证未选中或硬件缺失的插件零导入；所有 Out-of-Tree 自定义算子必须同时补齐 `register_fake()` 与当前 CUDA Stream 透传，否则一开 `FULL_AND_PIECEWISE` 即刻触发图断裂或 CUDA Graph 崩溃。

---

## 第 1 章 vLLM V1 的三层非确定性与批不变治理

在 VLLM-19 里我们简要提过 RL 训练同分布对推理确定性的诉求。放到真实线上排障现场，「设了 `temperature = 0` 却偶发不同回答」之所以难查，是因为非确定性叠加在采样、编译核函数与运行时环境三层上，单堵一层永远留有漏网之鱼。

![vLLM V1 确定性需要同时锁住采样、编译归约与平台算子三层](assets/30-determinism-alignment-plugins/fig-01.svg)

### 1.1 采样层与动态批归约的分界

vLLM V1 在采样层已经比早期版本干净得多：`SamplingMetadata` 为每条活跃请求维护独立的 `torch.Generator` 状态，按请求 `seed` 与生成步号推进，彻底切断了不同并发请求共用全局 PRNG 带来的排位串扰。当 `temperature = 0` 时，V1 直接走纯 `argmax` 路径而非极小温度多项式抽样。

但真正拦不住的漂移潜伏在第二层——**连续批处理下的浮点非结合性与自适应核派发**：
- V1 调度器把 Prefill 与 Decode 统一装进同一个混合 token 预算批里。同一条请求，今天与 3 条短请求混跑、明天与 30 条长请求混跑，送入 `vllm::unified_attention`、GEMM 与 RMSNorm 的张量形状完全不同。
- 为了压榨 SM 利用率，注意力后端（FlashAttention 与 FlashInfer）会根据当前批大小和序列长度动态调整 **Split-KV 分块数**，GEMM 也会在 cuBLAS 内动态切换 Split-K 规约树。即便数学公式完全等价，IEEE-754 浮点加法不满足结合律，归约树一变，末位尾数必然产生微小抖动。
- 一旦自回归生成走到某个 Top-1 与 Top-2 分数相差不到 0.001 的窄余量位置，千分位级抖动就会把贪心选词翻盘，随后经多步自回归把整段上下文彻底带偏。

### 1.2 `VLLM_BATCH_INVARIANT` 与三层锁定清单

为了服务 RL 策略同分布回放与合规审计，vLLM 引入了批不变确定性路径：通过 `VLLM_BATCH_INVARIANT=1` 强制把 RMSNorm、矩阵乘与注意力归约锁定到不随批大小变化的固定归约树拓扑，配合 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 禁止 cuBLAS 非确定性算法切换，并限制 Split-KV 随并发动态改切分度。

这一能力的代价与硬件定律直接挂钩：放弃跨批量的并行度自适应拆分，中小批量下的 SM 占用率会下降，整体吞吐通常折损两成到三成五。因此线上部署必须明确区分两档目标：
- **强确定性档（RL rollout 复现、回归门检、金融审计）**：开启 `VLLM_BATCH_INVARIANT=1`，锁定单一硬件代际、单一量化版本与固定注意力后端；
- **统计稳定档（常规高吞吐在线问答）**：保持默认高性能核路径与 `FULL_AND_PIECEWISE`，靠每请求独立 `seed` 管好采样层，用分布一致性指标（而非逐比特相等）做版本回归验收。

### 1.3 与 SGLang 确定性路径对照

SGLang 的 `--enable-deterministic-inference` 与 vLLM 的 `VLLM_BATCH_INVARIANT=1` 走的是同一条底层物理路线——用批不变算子换取任意混批下的归约树恒定，且两者都要在 CUDA Graph 下支付约三成左右的吞吐溢价。差别主要在控制面暴露方式与编译栈边界：vLLM V1 默认启用了 `torch.compile` 分段图编译，必须额外把编译档位纳入确定性变量排查清单，确保编译融合 pass 没有在不同捕获档位间改写浮点结合顺序：

| 控制维度 | vLLM V1 对应开关与机制 | 确定性影响边界 |
|---|---|---|
| 采样随机源 | `SamplingMetadata` 每请求独立 `torch.Generator` | 彻底隔离并发批排位对随机抽样的串扰 |
| 核函数归约树 | `VLLM_BATCH_INVARIANT=1` + 固定 Split-KV 切分 | 消除动态批大小引发的 RMSNorm、GEMM 与 Attention 末位抖动 |
| 底层矩阵库 | `CUBLAS_WORKSPACE_CONFIG=:4096:8` | 禁止 cuBLAS 随矩阵形状切换非确定性启发式算法 |
| 图编译与捕获 | `--enforce-eager`（`-O0`）对比 `FULL_AND_PIECEWISE` | 隔离 Inductor 融合重排与分段图捕获边界引入的舍入差异 |

在排查线上「同一 prompt 两次输出不一致」时，按上表从上到下逐项锁定：如果连 `--enforce-eager` 加单并发都无法复现，问题一定出在采样器、模板或外部 RAG 顺序；如果单并发完全一致而高并发才偶发分叉，则是典型的动态批归约漂移命中窄余量位置，按业务级别决定是否开启批不变模式。

---

## 第 2 章 V1 逐层精度对齐：从 Eager 参照到量化两段拆解

每当接入新模型权重、升级注意力后端、改写 `torch.compile` 融合规则或上线 FP8、NVFP4 量化时，最忌讳直接跑自由生成拿肉眼读几条样本。vLLM V1 的精度对齐需要一套专门针对「分段图编译加多量化后端」的逐层定位流程。

![先关编译跑 Eager 基准，再用二分搜索六步锁定 Piecewise 首发漂移层](assets/30-determinism-alignment-plugins/fig-02.svg)

### 2.1 四步隔离法与 Teacher Forcing 二分定位

排查精度异常时，先锁死权重修订号、架构配置（RoPE `rope_theta`、RMSNorm `eps`、GQA 与混合 GDN 层布局）、**完全一致的整数 `input_ids`**、四类独立 dtype（权重、激活、KV 缓存与 Softmax 累加器）以及 GPU 架构与 TP、DCP 拓扑，随后按四步逐层剥离变量：

1. **建立 `--enforce-eager`（`-O0`）数学基线**：彻底关闭 `torch.compile` 与 CUDA Graph，以最干净的 Eager 前向作为第一参照，先确认模型定义和权重加载本身零偏差；
2. **逐项打开加速栈**：先切目标注意力后端（如 FlashInfer 或 FA3），再切 `FULL_AND_PIECEWISE` 编译与 CUDA Graph，最后再打开异步调度与 KV 量化——每开一项对拍一次，立刻知道是哪一层优化引入了偏差；
3. **禁用自由生成，跑 Teacher Forcing 二分搜索**：把同一条固定 token 序列喂给参照端和待测端，只在每个有效位置提取 next-token logits 计算相对 L2 误差与 KL 散度：

$$
E_{\text{rel}} = \frac{\|x_{\text{test}} - x_{\text{ref}}\|_2}{\|x_{\text{ref}}\|_2 + \epsilon}, \qquad
D_{\text{KL}}(p \,\|\, q) = \sum_v p_v \log \frac{p_v + \epsilon}{q_v + \epsilon}
$$

对于 36 层模型，用二分法只需 **5 到 6 次探针**就能直接钉死第一个把误差推过预设阈值的层（如第 5 章模拟锁定第 23 层），避免 36 层逐层全导出的巨额 I/O 与时间浪费；
4. **联合指标判级且预先写死阈值**：数值精确档（架构移植与算子重写）卡死 `allclose` 与极低相对 L2；行为贴近档（编译与后端切换）盯紧余弦相似度、Next-Token KL 与宽余量零翻盘；质量预算档（低比特量化）结合 KL、困惑度与业务评测集综合裁定。

### 2.2 量化两段误差拆解与常见 V1 陷阱

面对 FP8、AWQ、MXFP4 或 NVFP4 精度回退，直接拿 BF16 基准减线上量化输出永远分不清「这个位宽本来就掉点」还是「量化核函数写错了」。必须插入一份离线反量化或伪量化的**量化参照实现**，把总偏差切开成两段：
- **第一段（BF16 参照 vs 量化参照）**：度量**方案固有损失**。如第 5 章算例所示，方案固有相对 L2 仅 0.0036、KL 散度仅 0.00057，证明量化方案本身在预算之内；
- **第二段（量化参照 vs vLLM 服务核）**：度量**引擎实现误差**。算例里实现相对 L2 骤增至 0.0270、KL 跳到 0.03788（放大 66 倍），一眼即可锁定是服务侧核函数出错。

在 vLLM V1 生产实践中，第二段实现误差最常落在四处：
1. **FP8 KV 静态缩放缺失**：开启 `--kv-cache-dtype fp8` 却未加载配套校准缩放因子，短 prompt 下看似正常，序列一拉长到 32K 立刻出现注意力分数截断崩坏；
2. **`group_size` 与权重位打包错位**：ModelOpt、Compressed-Tensors 与 Marlin 核函数对 4 比特打包字节序和零点偏移约定不同，配置字段漏配会造成静默数值污染；
3. **混合注意力块大小与状态位宽混用**：在 Qwen3.8 或 Qwen4 这类 GDN 线性注意力与全注意力混排模型上，误把低精度 KV 策略套到递归状态槽位上，会引发长程遗忘；
4. **TP 偏置重复累加与分段图自定义算子副作用**：多卡并行中线性层 `bias` 漏做 rank 0 门控、或自定义算子原地修改了被 `torch.compile` 视作只读的输入张量。

完整上线验收时，务必把单条前向对拍扩展为**五路递进覆盖**：（1）单请求完整 Prefill 对拍；（2）带块表 KV 缓存的单步 Decode 对比全前缀重算，专抓块表偏移错位与 KV 缩放漏乘；（3）单请求对比混合长度 Chunked Prefill 批处理，专抓 `cu_seqlens` 越界与块哈希误命中；（4）`FULL_AND_PIECEWISE` 对比 `-O0` Eager，专抓分段图融合副作用；（5）前四路全绿后再放开完整多步生成与结构化输出掩码回归。

---

## 第 3 章 可审计容量压测、三流 Trace 归因与 DBO、DCP 边界

精度对齐过关后，接下来要把容量压测、时间线剖析和大规模并行重叠的账本全部收紧到同一套可审计标尺上。

### 3.1 可审计压测：Pareto 非支配前沿与双口径 Goodput

使用 `vllm bench serve` 跑并发扫描时，最容易产出误导决策的报表——把热身请求混进稳态、用不透明抽样算 P99，或只挑吞吐最高的过载点汇报。一套可审计的压测报告必须守住四条规范：
1. **显式过滤与固定基线**：先跑固定输入长度与固定输出长度（ISL、OSL）洁净基线，再回放真实业务分布；逐请求日志按「稳态剖析阶段、无报错、未取消」严格过滤，并用线性插值计算 P50、P90、P95、P99；
2. **剔除被支配的过载点**：对所有并发扫描点提取 **Pareto 非支配前沿**（吞吐越高越好、P99 TPOT 越低越好）。如图 3 所示，并发 48 的吞吐跌回 2,210 tok/s 且 P99 飙到 58.2 ms，在两个维度上同时输给并发 32（2,340 tok/s、38.4 ms），属于严格被支配的队列拥塞退化区，必须从推荐曲线剔除；
3. **双口径汇报 Goodput**：满足 TTFT 与 TPOT 双 SLO 的有效吞吐必须同时列出**达标速率**（req/s）与**达标占比**（`good_request_fraction`）。并发 64 虽然总吞吐冲到 2,410 tok/s，但达标率已暴跌至 31%、Goodput 反降为 1.46 req/s（远低于并发 32 的 4.41 req/s），单看总吞吐会直接把线上推向超时雪崩。

![vLLM 并发扫描须剔除被支配点，并发 64 吞吐微涨但达标率跌至 31%](assets/30-determinism-alignment-plugins/fig-03.svg)

### 3.2 三流并发下的闭区间并集归因

在 vLLM V1 开启多卡 TP、EP 通信与 NIXL、LMCache 异步 KV Connector 后，单张 GPU 在同一微秒内可能同时活跃着三条流：**主计算流（Piecewise GEMM 与 Unified Attention）、NCCL 集合通信流与异步 KV DMA 传输流**。

通过 `VLLM_TORCH_PROFILER_DIR` 配合 `/start_profile` 或 `nsys profile --cuda-graph-trace=node` 导出时间线后，如果用脚本简单把窗口内所有 CUDA kernel 的 `dur` 累加再除以窗口长度，会立刻算出 **159.3%** 这种违背物理守恒的荒谬忙碌占比。

![计算、NCCL 与 KV Connector 三流并发时，原始累加虚增到 159.3%](assets/30-determinism-alignment-plugins/fig-04.svg)

正确归因必须把三流上的所有 kernel 区间 `(start_us, end_us)` 排序合并为**互不相交的闭区间并集**，求得真实 GPU 忙碌时间 `union_us`（必然守恒满足 `union_us <= window_us`）：
- `window_us - union_us` 是真正暴露在关键路径上的主机调度空洞或同步等待气泡；
- `raw_sum_us - union_us`（如图 4 中的 86.0 μs）则精确量化了多流并发真实隐藏掉的通信与 KV 搬运重叠收益。

### 3.3 V1 双微批重叠 DBO 拐点与 DCP 全局 LSE 精确合并

在超大规模 MoE 与超长上下文部署中，vLLM V1 依赖两项关键并发机制压榨硬件极限：

1. **DBO（Dual-Batch Overlap，双微批重叠）**：把单步批拆成两份微批交替穿过注意力与 DeepEP 专家 All-to-All 通信，把跨节点通信藏进计算。但与 SGLang 的 TBO 完全同源，DBO 在 Decode 端存在陡峭的 **64 到 128 tok/GPU 批量拐点**：如图 5 所示，每卡仅 32 token 时硬拆双微批，单微批仅剩 16 token，张量核严重吃不饱且核启动次数翻倍，吞吐反跌 **24.5%**；跨过 128 tok/GPU 后收益转正，到 256 tok/GPU 时跃升至 **+24.8%**。因此低并发在线解码必须关闭 DBO，高并发大批次才开启。

![V1 DBO 双微批重叠在 Decode 端存在 64–128 tok/GPU 批量拐点](assets/30-determinism-alignment-plugins/fig-05.svg)

2. **DCP（Decode Context Parallel）全局 `logsumexp` 精确合并**：面对 128K 以上超长上下文，DCP 将单条请求的 KV 块沿序列维打散到 `dcp_size` 张卡上并行读显存带宽。每张卡独立对本地分片算出局部输出 $`o_i`$ 与对数归一项 $`L_i = \log \sum_j e^{s_{ij}}`$，随后跨卡聚合并用全局 $`L_{\text{global}} = \log \sum_i e^{L_i}`$ 执行无损重缩放：

$$
O = \sum_{i=0}^{\text{dcp}-1} \exp(L_i - L_{\text{global}}) \, o_i
$$

该合并在数学上与单卡全量注意力完全等价（第 5 章模拟验证最大绝对误差 `7.980e-17`），在保持精度零损的同时把超长解码的 HBM 带宽墙直接扩宽 `dcp_size` 倍。

---

## 第 4 章 零 Fork 扩展架构：四组插件入口与 OOT 算子编译红线

企业部署 vLLM 时最常见的一条弯路，是直接把主干 Fork 下来在里面硬塞私有模型、定制量化核函数或国产加速卡适配代码——三个月后上游合入两千个提交，自家分支彻底合并僵死。vLLM 的插件系统正是为了彻底消灭「靠 Fork 维持定制」而生。

![vLLM 零 Fork 扩展靠四组 entry_points 与 FakeTensor 编译安全守卫](assets/30-determinism-alignment-plugins/fig-06.svg)

### 4.1 四组 `entry_points` 与延迟白名单门控

外部独立仓库只需在 `pyproject.toml` 里声明标准 `[project.entry-points."<group>"]`，并用 `pip install -e .`（或安装 wheel）生成 `.dist-info/entry_points.txt` 元数据即可被 vLLM 自动发现（**仅加 `PYTHONPATH` 无效**，因为 `importlib.metadata` 只读安装元数据）：

1. **`vllm.platform_plugins`**：接入新硬件平台（NPU、XPU、定制加速器等）。启动时 vLLM 对全部候选平台插件运行轻量探测并按优先级挑出唯一激活的 `Platform` 子类，未命中的硬件插件绝不导入其重型驱动包，防止初始化无关设备上下文；
2. **`vllm.general_plugins`**：在进程启动早期回调注册自定义模型结构（`ModelRegistry.register_model`）、自定义量化方法或自定义注意力后端；
3. **`vllm.io_processor_plugins`**：扩展多模态输入预处理与特殊任务输出后处理，与 EngineCore 调度主循环完全解耦；
4. **`vllm.stat_logger_plugins`**：零侵入挂载企业内部监控上报、计费埋点与自定义指标聚合器。

生产多插件共存时，务必用环境变量 `VLLM_PLUGINS="plugin_a,plugin_b"` 显式白名单门控，确保未列在白名单里的实验性插件全程零 `import`，把启动失败面和显存提前占用压到最低。

### 4.2 Out-of-Tree `CustomOp` 的两条编译与图回放红线

想在外部插件里替换 vLLM 内部的热点算子（例如自定义 RMSNorm、融合 MoE 或特定硬件 Attention），标准入口是 `CustomOp.register_oot()`（结合 `torch.library` 或 TVM FFI 稳定 C ABI）。但要把自定义算子安全跑进 vLLM V1 默认开启的 **`FULL_AND_PIECEWISE`（`torch.compile` 加 CUDA Graph）** 路径，必须死守两条红线：

1. **必须注册 `FakeTensor` 形状推导（`@torch.library.register_fake`）**：`torch.compile` 在 Dynamo 追踪与 Inductor 编译期只传元数据假张量不跑真实内核；缺了 `register_fake()`，编译期要么直接崩溃，要么被迫切出大量 graph break 把分段编译优化彻底打废。入口同时应用符号维度断言校验 dtype、连续性与设备一致，把非法参数拦在进入 GPU 之前；
2. **严禁硬编码默认流 `stream 0`，必须透传当前活跃 CUDA Stream**：在 PyTorch C++ 扩展中通过 `at::cuda::getCurrentCUDAStream()`、或在 TVM FFI 核函数中通过 `TVMFFIEnvGetStream` 获取调用方当前流。一旦核函数把任务私自塞进默认流，不仅会在多流并发时制造隐蔽竞态，更会在 CUDA Graph 捕获阶段直接抛出流非法操作异常。

下面是一个最小可维护的外部插件声明与 FakeTensor 安全注册骨架，展示了外部包如何在零修改 vLLM 主干的前提下挂入定制平台与编译安全算子：

```toml
# pyproject.toml（外部独立插件包，安装必须执行 pip install -e .）
[project.entry-points."vllm.platform_plugins"]
custom_npu = "npu_vllm.platform:register_platform"

[project.entry-points."vllm.general_plugins"]
custom_model = "my_pkg.models:register_all"
```

```python
import torch
from vllm.model_executor.custom_op import CustomOp

@torch.library.custom_op("oot::fast_rmsnorm", mutates_args=())
def fast_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # 底层扩展从当前 PyTorch 活跃流取 stream，严禁写死默认流 0
    return _native_ext.fast_rmsnorm(x, weight, eps)

@fast_rmsnorm.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # 供 torch.compile Dynamo 追踪阶段推导输出元数据，彻底消除 graph break
    return torch.empty_like(x)

@CustomOp.register_oot(name="rms_norm")
class FastRMSNorm(CustomOp):
    def forward_oot(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return fast_rmsnorm(x, weight, eps)
```

把这套插件接入 CI 时，推荐固定两条自动化验收用例：第一，在纯 CPU 或无目标硬件容器内运行 `python -c "import vllm"`，断言目标重型插件包未出现在 `sys.modules` 中，证明延迟探测与白名单门控完全生效；第二，开启 `FULL_AND_PIECEWISE` 编译模式跑通一次完整 Prefill 加 Decode 捕获回放，并与 `--enforce-eager` 对拍 logits 误差，验证 `register_fake` 与流透传双双达标。

---

## 第 5 章 模拟器实测输出与不变量验证

运行配套纯标准库 CPU 模拟器与 9 个单元测试：

```bash
cd 30-determinism-alignment-plugins
python3 test_vllm30.py -v
python3 sim_vllm_align_plugin.py
```

以下为真实运行输出：

```text
=== 1. Split-KV Drift, Layer Localization & Quantization Error Split ===
Split-KV (1 vs 16 splits): single=0.089233252257322, split=0.089233252257323, drift=9.714e-17, bit_eq=False
36-layer Eager(-O0) vs Piecewise localization: first_bad_layer=23, probes=5 (linear=36)
Quantization split -> scheme rel_l2=0.0036 (KL=0.00057) | impl rel_l2=0.0270 (KL=0.03788)

=== 2. Pareto Frontier, Goodput & Multi-Stream Trace Interval-Union ===
Pareto concurrencies: [8, 16, 32, 64] | dropped: [48]
3-Stream Trace (compute + comm + KV DMA): window=140.0 us | raw_sum=223.0 us (159.3% OVERCOUNT) | union=137.0 us (97.9%)

=== 3. DBO Decode Inflection & DCP Global LSE Exact Merge ===
  DBO Decode  32 tok/GPU -> delta: -24.5%
  DBO Decode  64 tok/GPU -> delta: -3.5%
  DBO Decode 128 tok/GPU -> delta: +12.0%
  DBO Decode 256 tok/GPU -> delta: +24.8%
DCP=4 global LSE merge max abs err vs full attn: 7.980e-17

=== 4. vLLM Plugin Discovery & OOT CustomOp Compile Safety ===
Loaded platform=cuda, general=['model:ok'] | imported=['vllm.platforms.cuda:CudaPlatform', 'my_pkg.models:register']
Compile check bad_op -> 2 issues
Compile check good_op -> 0 issues
```

四组实测结果精确印证了全章不变量：
- **归约漂移与定位**：单趟与 16 路 Split-KV 在双精度下已不逐比特相等；36 层定位仅用 5 步锁死第 23 层；量化总误差中实现误差（KL 0.03788）是方案损失（KL 0.00057）的 66 倍；
- **Pareto 剪枝与三流守恒**：并发 48 被自动剔除；三流并发窗口 140.0 μs 内，闭区间并集 137.0 μs（97.9%）把 223.0 μs（159.3%）的跨流重复计费彻底纠正；
- **DBO 拐点与 DCP 无损性**：32 tok/GPU 倒退 24.5% 而 256 tok/GPU 提速 24.8%；DCP=4 全局 LSE 合并误差 `7.980e-17`；
- **插件隔离与编译守卫**：无 NPU 硬件环境下 `npu_vllm.platform` 与白名单外的 `heavy.gpu` 全程未出现在 `imported` 列表中；缺 `register_fake` 和流透传的 OOT 算子被校验器直接拦出 2 项阻断缺陷。

---

## 第 6 章 生产命令模板、排障表与上线核对清单

### 6.1 确定性对拍、Trace 抓取与插件启动命令

```bash
# 1. 强确定性基线对拍（关闭编译，锁定批不变与 cuBLAS 算法）
VLLM_BATCH_INVARIANT=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
vllm serve Qwen/Qwen3-32B \
  --enforce-eager \
  --compilation-config '{"level": 0}' \
  --port 8000

# 2. 生产高性能起服 + 开启多流 Profiler 目录 + 插件白名单门控
VLLM_TORCH_PROFILER_DIR=/tmp/vllm_prof \
VLLM_PLUGINS="custom_model" \
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --output=vllm_v1_trace \
  vllm serve Qwen/Qwen3-32B \
    --kv-cache-dtype fp8 \
    --enable-chunked-prefill \
    --max-num-batched-tokens 4096 \
    --port 8000

# 3. 稳态压测期间远程触发 Profiler
curl -s -X POST http://127.0.0.1:8000/start_profile
# ... 跑固定稳态窗口后停止 ...
curl -s -X POST http://127.0.0.1:8000/stop_profile
```

### 6.2 高频故障现象与根因排障表

| 线上现象 | 高概率根因 | 排查与修复动作 |
|---|---|---|
| `temperature=0` 下多轮压测偶发分叉 | 动态批大小改变 Split-KV 与 GEMM 归约树，撞上窄余量位置 | 对拍 Top-1、Top-2 余量；RL 或审计场景开启 `VLLM_BATCH_INVARIANT=1` |
| 开启 `FULL_AND_PIECEWISE` 后输出精度突变 | 自定义算子原地篡改输入、或融合 pass 改写累加精度 | 先退 `--enforce-eager` 建基线，再按第 2 章二分定位首发漂移层 |
| 开启 DBO 后在线解码延迟不降反升 | 单卡稳态并发落在 64 tok/GPU 拐点左侧，拆微批饿死张量核 | 查实际每步每卡 token 数，低并发关闭 DBO，高并发大批次再开启 |
| 外部 OOT 算子插件一开编译就报错或图回放崩 | 漏写 `@torch.library.register_fake` 或核函数硬编码 `stream 0` | 补齐 FakeTensor 推导并改为透传当前活跃 CUDA Stream |
| `pip` 之外放进 `PYTHONPATH` 的插件完全未加载 | 缺少 `.dist-info/entry_points.txt` 或被 `VLLM_PLUGINS` 过滤 | 执行 `pip install -e .`，用 `importlib.metadata.entry_points()` 自检 |

### 6.3 上线前核对清单

- **基线与档位确认**：明确线上需要「批不变强确定性」还是「统计稳定高吞吐」，避免常规流量误开批不变模式白丢三成算力。
- **Eager 到编译递进全绿**：新模型、新量化或新后端上线前，依次完成 Eager (`-O0`)、目标注意力后端、`FULL_AND_PIECEWISE` 与长上下文（32K+）四步 Teacher Forcing 对拍。
- **可审计容量报表**：保留逐请求日志与显式过滤条件，输出剔除被支配点后的 Pareto 前沿，同时报出 Goodput（req/s）与 `good_request_fraction`。
- **三流 Trace 区间守恒**：所有并发流剖析一律用闭区间并集计算 GPU 真实忙碌占比，杜绝拿跨流原始总和误判优化空间。
- **零 Fork 插件体检**：所有定制模型、平台与 OOT 算子全部经 `entry_points` 打包安装，通过无目标硬件节点零误导入检查，以及 `register_fake` 与流透传双项编译验收。

### 6.4 自测题（带参考答案）

1. **为什么在 vLLM V1 里把 `temperature` 设为 0 且固定请求 `seed`，高并发下仍可能出现输出分叉？**
   答：`SamplingMetadata` 只隔离了采样层随机源，连续批处理下同一请求随并发混入不同大小的批，导致注意力 Split-KV 分块数与 GEMM 归约树拓扑变化。IEEE-754 浮点不满足结合律，末位尾数产生微小漂移，一旦撞上 Top-1 与 Top-2 差值低于 0.001 的窄余量位置就会翻转贪心选词，并经自回归逐 token 放大为整段分叉。
2. **排查 `FULL_AND_PIECEWISE` 编译后的精度回退时，为什么必须先跑 `--enforce-eager` 参照并用 Teacher Forcing 二分定位？**
   答：先用 `--enforce-eager`（`-O0`）可把模型权重与定义问题彻底剥离出编译器融合问题；关闭自由生成改用固定 `input_ids` 做 Teacher Forcing，避免首步分叉污染后续全部输入；二分查找能在 5 到 6 步内从 36 层中锁定首个放大误差的层，省去全层导出与人工猜错。
3. **同样是 FP8 上线后精度掉点，两段拆解怎么判断该调量化算法还是修核函数代码？**
   答：在 BF16 参照与线上服务核之间插入离线反量化的量化参照。若 BF16 对量化参照的 KL 散度极小（如 0.00057），而量化参照对线上服务核的 KL 飙升数十倍（如 0.03788），则问题出在服务侧核函数打包顺序、缩放因子缺失或累加精度缺陷，而不是位宽本身不够。
4. **三流并发（计算、NCCL 与 KV DMA）窗口里，直接把所有 kernel 耗时相加为什么一定会误导性能分析？**
   答：三条 CUDA Stream 在同一微秒并发执行，简单求和会把重叠时段重复计费两到三次，轻松算出超过 100%（例如 159.3%）的虚假 GPU 忙碌度。只有按闭区间并集归并才能守恒地得到真实忙碌占比（97.9%）以及多流并发真正隐藏掉的重叠时长（86.0 μs）。
5. **外部插件通过 `CustomOp.register_oot()` 覆写热点算子时，漏掉 `register_fake()` 或硬编码默认流会造成什么后果？**
   答：缺少 `register_fake()` 会让 `torch.compile` 在 Dynamo 追踪期无法推导输出元数据，直接崩溃或产生大量 graph break 打废分段图优化；硬编码 `stream 0` 则会在多流并发时破坏同步顺序，并在 CUDA Graph 捕获阶段立即触发非法流操作失败。

### 6.5 诚实清单与参考文献

- **仿真与真机边界声明**：第 5 章实测数据来自 `30-determinism-alignment-plugins/sim_vllm_align_plugin.py` 的纯 CPU 离线仿真，用于严格验证 Split-KV 非结合性、二分探针次数、量化两段拆解、Pareto 剪枝、三流区间并集、DBO 拐点形态与 DCP 全局 LSE 机器精度守恒。真实集群上的绝对吞吐拐点与编译开销取决于具体卡型、PyTorch、FlashInfer 与 NCCL 版本，上线前须在目标集群实测标定。
- **跨仓分工提示**：通用的三层非确定性数学基础与 SGLang 侧 `PrefillAdder`、NanoFlow、TVM FFI 细节见姐妹仓 `zero-to-sglang` 的 SGL-29 与 SGL-30，本篇只聚焦 vLLM V1 专属编译栈、DBO、DCP 与四组插件体系。

## 参考文献

[1] vLLM Blog. Bitwise-Consistent Train-Inference Alignment & Batch Invariance in vLLM (2025-11-10) <https://vllm.ai/blog/2025-11-10-bitwise-consistent-train-inference>

[2] vLLM Docs. vLLM Plugin System & Out-of-Tree Extensions <https://docs.vllm.ai/en/latest/design/plugin_system/>

[3] vLLM Blog. Introduction to torch.compile and FULL_AND_PIECEWISE CUDA Graphs in vLLM (2025-08-20) <https://vllm.ai/blog/2025-08-20-torch-compile>

[4] vLLM Blog. Decode Context Parallelism (DCP) for Ultra-Long Context Serving (2026-08-07) <https://vllm.ai/blog/2026-08-07-decode-context-parallelism>

[5] vLLM Docs. Profiling vLLM V1 with PyTorch Profiler and Nsight Systems <https://docs.vllm.ai/en/latest/contributing/profiling/>

[6] vLLM Docs. Benchmarking CLI (`vllm bench serve`) & Optimization Guide <https://docs.vllm.ai/en/latest/benchmarking/cli/>

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-vllm/blob/main/colab/30-determinism-alignment-plugins.ipynb) · 上一章：[VLLM-29｜专题｜Agentic Serving 与前缀感知集群路由：多轮 KV 保活、工具暂停与 llm-d 调度](./29-agentic-serving-router.md) · [目录](./README.md)
