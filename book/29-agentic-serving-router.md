# VLLM-29｜专题｜Agentic Serving 与前缀感知集群路由：多轮 KV 保活、工具暂停与 llm-d 调度

> **主张（一句话结论）**：多轮 Agentic 工作负载在输入输出比、工具调用静默停顿、前缀滚雪球增长与子 Agent 突发扇出四个维度上彻底改写了推理集群的调度目标；单纯依赖轮询或最少连接会把 60% 以上的算力浪费在重复预填充上，而只看前缀亲和的激进路由会在共享系统提示与扇出风暴下打穿单机；生产集群必须同时建立 Tool Pause KV 保活三段盈亏账、基于 Gateway API Inference Extension 与 llm-d EPP 的三因子加权路由（前缀命中加队列深度加显存利用率，叠加过载溢流上限），以及 PD 分离加防饥饿多级 SLO 调度，才能把长轨迹多轮会话的前缀命中率稳在 77% 以上同时守住 TTFT P99。
>
> **阅读地图**：导读先摆出 5 条可复现量化结论；第 1 章剖析 Agentic 流量与普通对话的四个结构性差异；第 2 章推导 Tool Pause 期间「留显存、卸主机内存、丢弃重算」三段策略的精确盈亏平衡公式与拐点；第 3 章拆解前缀感知集群路由与 llm-d EPP 架构（`prefix-cache-score`、`queue-depth-score`、`kv-cache-utilization-score`）、全局 KV 索引同步、热点击穿防护以及与 SGLang Router 的工程对照；第 4 章讲清长轨迹与多分支 Agent 在 PD 分离下的增量 prefill 联动、共享前缀批处理与分级 SLO 防饥饿调度；第 5 章贴出 `sim_agent_router.py` 在 8 实例集群、60 会话与 24 路扇出风暴下的真实 stdout 实算结果；第 6 章给出调参手册、排障清单与上线核对清单。
>
> **配套代码**：[29-agentic-serving-router](../29-agentic-serving-router)（`sim_agent_router.py` 四场景离线集群路由与保活账本模拟器、`test_agent_router.py` 共 16 个单元测试）；[Colab Notebook](../colab/29-agentic-serving-router.ipynb)

## 导读：先给结论

1. **Agentic 流量的输入输出比常在 15:1 以上（本模拟 6 轮轨迹实测 57.6:1），核心成本是重复 Prefill 而不是 Decode。** 每轮工具回传把几千 token 的代码片段、网页摘要或数据库查询结果追加进历史轨迹，而模型只需输出百余个 token 的下一步工具调用 JSON。如果不做跨轮 KV 复用，集群超过六成的算力都在反复计算完全相同的前文。
2. **工具调用静默期（Tool Pause）存在两条清晰的盈亏拐点：超 2.19 秒宜卸载主机内存，无卸载条件时超 10.6 秒宜丢弃重算。** 以 Qwen3-32B（BF16 KV 256 KiB 每 token，40 GiB KV 池，PCIe 有效带宽 24 GiB/s）精确推导：留显存与卸主机内存的拐点与上下文长度无关，恒定为 **2.19 秒**（取决于 KV 池总容量与 PCIe 带宽之比）；留显存与丢弃重算的拐点受二次注意力项推高，从 4k 上下文的 **10.33 秒**爬升到 64k 上下文的 **11.64 秒**。
3. **无状态轮询浪费缓存，纯前缀路由会打穿单机，复合 EPP 路由把 8 实例集群 TTFT P99 压低 59%。** 在 8 实例、60 条 6 轮 Agent 会话（360 请求）的模拟中，Round-Robin 命中率仅 38.2%、发生 37,184 次 KV 驱逐、TTFT P99 达 **1,810.8 ms**；Prefix-Only 因共享系统提示把大量会话钉死在少数节点上，负载极值比飙到 **5.33 倍**、驱逐 62,672 次、P99 崩塌至 **87,306.9 ms**；采用三因子加权加队列上限（`cap=2`）的 Composite-EPP 把命中率抬到 **77.0%**、实现 **0 次**驱逐，TTFT P50 降到 **127.7 ms**，P99 压到 **746.3 ms**。
4. **子 Agent 并发扇出风暴是纯前缀路由的致命弱点，必须配队列上限与显存阈值主动溢流。** 当 1 条 16k 上下文父请求在 1.5 秒后并发扇出 24 条共享同前缀的子分支时，Prefix-Only 会把全部 24 条分支塞进同 1 台实例（负载比 **8.00 倍**），TTFT P99 飙到 **6,569.1 ms**、吞吐跌至 2.33 req/s；Composite-EPP 通过队列上限主动溢流把负载比收敛到 **1.60 倍**，P99 骤降 **77.9%** 至 **1,454.6 ms**，吞吐回升到 4.45 req/s。
5. **交互首轮、后台规划与批量评测混跑时，FIFO 会被低优先级批量任务拖垮交互 SLO，分级优先叠加老化机制可兼顾时延与公平。** 在 120 条混合请求模拟中，FIFO 的交互首轮 SLO（≤ 500 ms）达标率只有 **25.0%**、P99 达 **2,252.4 ms**；切换为三档优先配 900 ms 老化提权后，交互首轮达标率跃升至 **83.3%**、P99 降至 **867.6 ms**，同时批量评测最大等待时间被严格封顶在 **2,683.4 ms**，彻底杜绝低优请求饥饿。

---

## 第 1 章 问题域：Agentic 流量与普通对话的四个结构性差异

![Agentic 流量在读写比、停顿与扇出上异于普通问答](assets/29-agentic-serving-router/fig-01.svg)

过去两年围绕单轮聊天机器人建起来的推理集群架构，普遍默认三个前提：每条请求彼此独立、输入和输出长度大致同量级、客户端通过标准四层或七层负载均衡（Round-Robin 或 Least-Connections）就能把负载打散。一旦线上业务从「单轮问答」全面转向编码助手、深度检索、自动化运维与多工具编排类 Agent，这三条前提会同时失效。

把生产环境里的 Agentic 请求轨迹拆开看，它与普通对话在四个结构维度上存在根本区别：

1. **极高的输入输出比（普遍大于 15:1，长轨迹可达 50:1 以上）**。普通对话里用户问 200 字、模型答 400 字，算力消耗集中在自回归 Decode 阶段。Agent 每走一步都要把系统提示、数十个工具的 JSON Schema 定义、完整历史对话以及刚刚执行完的工具返回值（如终端报错堆栈、代码文件全文、API 响应表）一并送回模型，输入长度动辄 8k 到 64k token；而模型本轮只需吐出 80 到 200 token 的思考短语与下一步函数调用参数。在 `sim_agent_router.py` 构建的 6 轮编码 Agent 轨迹中，平均输入输出比达到 **57.6:1**。系统瓶颈瞬间从 Decode 显存带宽墙翻转回 Prefill 算力墙与 KV 复用率。
2. **工具调用期间 1 到 30 秒的静默间隙（Tool Pause）**。模型吐出 `tool_call` 并结束本轮 HTTP 响应后，Agent 编排器要在外部执行代码编译、单元测试、数据库查询、网页抓取或人工审批。这段时间里，推理引擎表面上看起来「请求已经结束」，但几秒之后编排器就会带着几乎完全相同的前缀加上几十行工具输出再次杀回来。这段 1 到 30 秒的真空期带来了一个经典资源两难：把这份几 GiB 的 KV 一直留在显存里，高并发时会迅速把 GPU KV 池占满并引发抢占；如果请求一结束就丢弃，几秒后又得花上千毫秒全量重算 Prefill。
3. **长轨迹多轮前缀呈单调滚雪球增长**。一条复杂任务的 Agent 会话往往持续 6 到 30 轮，第 $`t`$ 轮的输入严格包含第 $`t-1`$ 轮的完整输入与输出，再追加本轮 1k 到 2k token 的增量观测。理论上，只要第 $`t`$ 轮能够命中第 $`t-1`$ 轮留下的 KV Cache，引擎只需对新增的那 1k 到 2k token 做增量 Prefill，把 TTFT 压缩 70% 到 90%。但这个红利有一个强前提：**第 $`t`$ 轮必须被路由回手里握着第 $`t-1`$ 轮 KV 块的那一台（或已共享外部 KV 池的）推理实例**。只要集群前端还在跑盲目轮询，8 实例集群里连续两轮撞回同一台机器的概率只有 12.5%，87.5% 的跨轮前缀全部白白失效。
4. **并发子 Agent 扇出（Sub-Agent Fan-Out）与同前缀突发风暴**。现代 Agent 框架（如并行代码审查、多路网页并行调研、Tree-of-Thoughts 多分支探索）经常在一个父任务读完 16k token 的仓库上下文后，瞬间并发拉起 8 到 32 个子 Agent 分支，每个分支共享完全相同的 16k 前缀，只换了一段 500 到 1,024 token 的子任务指令。这种突发流量对路由器极不友好：如果路由器不懂前缀，24 个分支分散到 8 台机器上重复算 24 遍 16k 上下文；如果路由器死板地追求「前缀最长优先」，24 个分支会在 200 ms 内同时砸向手里存着父请求 KV 的那 1 台实例，直接把单机队列打爆并触发连锁驱逐。

这四个特征叠在一起，说明 Agentic Serving 已经不再是单机引擎内部能独自解决的问题，而是**单机 KV 生命周期管理（保活与卸载）**、**集群级前缀感知与防热点路由**以及**多级 SLO 调度**三层协同的系统工程。

---

## 第 2 章 多轮 KV 保活账本：Tool Pause 期间三段策略盈亏推导

当一条持有 $`L`$ 个 token 历史上下文的 Agent 会话进入工具调用静默期，预期等待时长为 $`t_{\text{tool}}`$（秒）时，推理系统面前有三种处理选择：

- **策略 A：保留在 GPU HBM（`keep_hbm`）**。借助 vLLM 的 Automatic Prefix Caching，请求结束后 KV 块不被释放而是留在空闲 LRU 队列里。只要在 $`t_{\text{tool}}`$ 期间没被新请求挤出，下一轮回来直接零拷贝命中，重算与恢复时延均为 0；代价是在这 $`t_{\text{tool}}`$ 秒内，这块显存无法服务其他并发请求。
- **策略 B：异步卸载到主机内存（`offload_host`）**。通过 vLLM 的 `OffloadingConnector`、LMCache 或 Mooncake Store（见 [VLLM-14｜规模｜KV 卸载与连接器：CPU 卸载、LMCache 与 Mooncake](./14-kv-offload.md)），把热 KV 块经 PCIe 异步转存到廉价的主机 DRAM 或分布式内存池，释放昂贵的 GPU HBM；工具返回后再经 PCIe 拉回 GPU，只需付出传输时间 $`t_{\text{reload}}(L)`$。
- **策略 C：直接丢弃，回传后重算（`recompute`）**。在静默期间占用 0 显存与 0 主机内存，工具返回后重新跑一遍完整的前向 Prefill，付出计算时间 $`t_{\text{recompute}}(L)`$。

### 2.1 统一折算为「GPU 等效秒」的机会成本模型

要把空间占用（GiB × 秒）和时间开销（秒）放进同一张天平，最严谨的工程口径是统一折算为**GPU 等效占用时间（GPU-seconds）**。设单张卡可用 KV 池总容量为 $`M_{\text{pool}}`$（GiB），该会话 $`L`$ 个 token 占用的 KV 字节数为 $`M_{\text{kv}}(L) = L \cdot c_{\text{kv}}`$（GiB），则它占用的显存池份额为 $`f(L) = M_{\text{kv}}(L) / M_{\text{pool}}`$。

三种策略的 GPU 等效总成本分别为：

1. **留显存成本**：在 $`t_{\text{tool}}`$ 秒内锁住了占总池 $`f(L)`$ 比例的并发能力：
$$C_{\text{keep}}(L, t_{\text{tool}}) = f(L) \cdot t_{\text{tool}} = \frac{M_{\text{kv}}(L)}{M_{\text{pool}}} \cdot t_{\text{tool}}$$
2. **丢弃重算成本**：不占等待期显存，但在恢复瞬间独占 Prefill 算力 $`t_{\text{recompute}}(L)`$（含线性投影与二次注意力项）：
$$C_{\text{recompute}}(L) = t_{\text{recompute}}(L) = \frac{L}{R_{\text{prefill}}} + \alpha_{\text{quad}} \left(\frac{L}{16384}\right)^2$$
3. **主机卸载成本**：释放 HBM 后仅付极低比例的主机内存折价 $`\gamma_{\text{host}} \cdot f(L) \cdot t_{\text{tool}}`$（按主机 DRAM 单价约为 HBM 的 1/20，取 $`\gamma_{\text{host}} = 0.05`$），加上拉回显存的关键路径耗时 $`t_{\text{reload}}(L) = M_{\text{kv}}(L) / B_{\text{PCIe}}`$ 以及后台写回时的少量重叠干扰系数（记总固定传输折算为 $`1.25 \cdot t_{\text{reload}}(L)`$）：
$$C_{\text{offload}}(L, t_{\text{tool}}) = 1.25 \cdot \frac{M_{\text{kv}}(L)}{B_{\text{PCIe}}} + \gamma_{\text{host}} \cdot \frac{M_{\text{kv}}(L)}{M_{\text{pool}}} \cdot t_{\text{tool}}$$

### 2.2 两条核心盈亏平衡拐点推导

令 $`C_{\text{keep}} = C_{\text{recompute}}`$ 与 $`C_{\text{keep}} = C_{\text{offload}}`$，立刻解出两条极具指导意义的物理拐点：

$$t^*_{\text{keep vs recompute}}(L) = t_{\text{recompute}}(L) \cdot \frac{M_{\text{pool}}}{M_{\text{kv}}(L)}, \qquad t^*_{\text{keep vs offload}} = \frac{1.25 \cdot M_{\text{pool}}}{(1 - \gamma_{\text{host}}) \cdot B_{\text{PCIe}}}$$

![工具暂停超 2.2 秒宜卸载主机，超 10.6 秒宜丢弃重算](assets/29-agentic-serving-router/fig-02.svg)

观察这两个解析式，可以读出三条往往凭直觉猜不到的硬结论：

1. **「留显存 vs 卸主机」的拐点与上下文长度 $`L`$ 无关**。分子与分母里的 $`M_{\text{kv}}(L)`$ 精确约去，拐点只取决于单卡 KV 池总容量 $`M_{\text{pool}}`$ 除以 PCIe 有效回传带宽 $`B_{\text{PCIe}}`$！在 40 GiB KV 池、24 GiB/s PCIe Gen4/5 有效吞吐下，无论上下文是 4k 还是 64k，只要工具调用停顿预计超过 **2.19 秒**，卸到主机内存就比继续霸占 GPU HBM 更划算。如果换用 PCIe Gen5 x16 满速（约 48 GiB/s），这个拐点会进一步提前到 **1.10 秒**。
2. **「卸主机 vs 丢弃重算」的胜负取决于 PCIe 传输速率与 Prefill 重算速率之比**。只要 $`M_{\text{kv}}(L) / B_{\text{PCIe}} < t_{\text{recompute}}(L)`$（等价于 $`B_{\text{PCIe}} > c_{\text{kv}} \cdot R_{\text{prefill}}`$），从主机拉回 KV 就始终快于在 GPU 上重算。对于 Qwen3-32B（BF16 KV 256 KiB 每 token，Prefill 16k tok/s），等效 KV 生成速率仅 4.0 GiB/s，远低于 24 GiB/s 的 PCIe 带宽，因此 16k 上下文 PCIe 拉回仅需 **166.7 ms**，比重算 **1,059.0 ms** 快 6.4 倍。但对于小模型或极窄带宽（如跨机千兆以太网加载），一旦传输比算一遍还慢，卸载就会倒挂，必须切回直接重算。
3. **无主机卸载条件时，「留显存 vs 丢弃重算」的拐点随上下文变长而缓慢上扬**。由于长序列注意力的 $`O(L^2)`$ 项使重算时间超线性增长，4k 上下文的保活上限为 **10.33 秒**，而 64k 上下文抬升到 **11.64 秒**。这也解释了为什么在默认 LRU 驱逐下，对 32k 到 64k 超长轨迹优先给予略长的 TTL 保护能显著压低集群重算率。

---

## 第 3 章 前缀感知集群路由与 llm-d 调度架构

单机保活账算清之后，真正决定 8 卡到上百卡集群 TTFT 与吞吐上限的，是入口层的路由决策器。

### 3.1 从无状态负载均衡升级到 KV-Cache-Aware Routing

传统的 K8s Service、Nginx 或基础 Envoy 只支持 Round-Robin 与 Least-Connections。它们面对 Agentic 流量时有两个致命盲区：第一，完全看不到哪台 vLLM 实例的显存里已经缓存了该会话前几轮的 KV 块；第二，把「正在跑 1 条 32k 长上下文预填充的实例」与「正在跑 1 条 128 token 短请求的实例」等同看待。

Kubernetes 社区主导的 **Gateway API Inference Extension** 以及围绕 vLLM 构建的分布式推理架构 **llm-d**，在 Envoy 网关旁引入了可插拔的 **Endpoint Picker（EPP）** 服务。每条请求到达网关时，Envoy 先通过 External Processing（ext_proc）把请求头、模型名与 prompt 前缀哈希交给 EPP，EPP 在亚毫秒级内为所有候选 vLLM Pod 打分，再把胜出 Pod 的 IP 回传给 Envoy 执行真实转发。

![llm-d EPP 融合前缀命中、队列与显存三项打分路由](assets/29-agentic-serving-router/fig-03.svg)

### 3.2 EPP 三因子 Scorer 权重与热点击穿防护

EPP 的核心是一组可组合的 Scorer 插件，生产环境面向 Agentic 负载通常同时启用三个核心打分器，并配合显式过载惩罚项：

$$S(i) = w_{\text{prefix}} \cdot \text{Score}_{\text{prefix}}(i) - w_{\text{queue}} \cdot \text{Score}_{\text{queue}}(i) - w_{\text{kv}} \cdot \text{Score}_{\text{kv}}(i) - P_{\text{overload}}(i)$$

1. **`prefix-cache-score`（前缀命中分，建议基准权重 $`w_{\text{prefix}} = 0.50`$）**：将请求 prompt 按 `block_size=16` 切成链式块哈希序列，在全局 KV 索引里查出每个实例 $`i`$ 的最长连续命中块数 $`h_i`$，归一化为 $`\text{Score}_{\text{prefix}}(i) = h_i / N_{\text{blocks}} \in [0, 1]`$。注意必须是**连续前缀匹配**——只要中间某块失配，后续即使有相同哈希块也不能计入（与 vLLM 链式哈希语义严格一致）。
2. **`queue-depth-score`（排队深度分，建议基准权重 $`w_{\text{queue}} = 0.35`$）**：读取各实例实时暴露的 `vllm:num_requests_waiting`（处于预填充排队的请求数 $`q_i`$）。这里有一个极易踩坑的归一化细节：**分母绝不能直接取当前集群最大排队数 `max(q)`**。设想全集群都很空闲，只有温热实例 $`k`$ 有 1 条排队（$`q_k = 1`$）、其余实例为 0；若直接用 $`q_i / \max(q)`$，实例 $`k`$ 会瞬间吃到满额 −0.35 惩罚，被迫放弃 60% 的前缀缓存命中而把会话踢到冷机上！正确的写法是加设排队归一化下限 $`Q_{\text{floor}}`$（例如 8），记为 $`\text{Score}_{\text{queue}}(i) = q_i / \max(\max_j q_j, Q_{\text{floor}})`$，使轻载的 1 条排队只扣微小的 0.044 分，稳稳保住前缀亲和。
3. **`kv-cache-utilization-score`（显存利用率分，建议基准权重 $`w_{\text{kv}} = 0.15`$）**：读取 `vllm:kv_cache_usage_perc`（即 $`u_i \in [0, 1]`$），避免把新会话继续灌进已经接近触发抢占与驱逐的节点。
4. **热点击穿防护（Overload Penalty $`P_{\text{overload}}`$）**：仅靠线性权重不足以挡住 24 路子 Agent 瞬间扇出风暴——因为 90% 的前缀命中率会带来 +0.45 的巨大高分，足以抵消线性队列扣分。因此在 EPP 里必须叠加两道非线性过载惩罚：
   - 当实例预填充等待队列 $`q_i \ge Q_{\text{cap}}`$（面向交互 SLO 建议设 $`Q_{\text{cap}} = 2`$）时，叠加惩罚 $`0.45 \cdot (q_i - Q_{\text{cap}} + 1)`$，强制把溢出的扇出分支分流到温热或空闲实例；
   - 当显存利用率 $`u_i > 0.88`$ 时，按线性斜率叠加惩罚 $`0.30 \cdot (u_i - 0.88) / 0.12`$，防止高水位节点发生大规模 LRU 块驱逐抖动。

### 3.3 全局 KV 索引同步与两种元数据架构

EPP 怎么知道每台 vLLM 实例里存着哪些前缀块？工程上有两种实现路径：

- **精确事件订阅模式（vLLM KV Events / ZMQ Pub-Sub）**：vLLM V1 引擎在块池写入新前缀块或 LRU 驱逐旧块时，通过低开销的异步事件通道（ZMQ 或 NATS）向外发布 `(instance_id, block_hash, action=STORED|EVICTED)`。llm-d 的 KV-Cache-Manager 订阅事件流并维护一棵集群级前缀索引表。优点是命中预估精确，即使某台实例因显存压力提前淘汰了旧会话块，路由器也能在几十毫秒内感知并停止盲目粘滞；代价是超大规模集群需要控制事件扇出带宽并做周期性快照纠偏。
- **近似前缀树估算模式（无侵入式预测）**：路由器不连引擎内部事件流，仅根据自己过去转发的历史请求记录，在网关内存里为每个后端维护一棵近似 LRU 前缀树，估算各实例可能缓存的块分布。优点是零引擎侵入、兼容任意 OpenAI 后端；缺点是在多网关副本无共享状态或单机发生抢占驱逐时，估算表会与真实显存状态漂移。
- **多副本 EPP 一致性与滚动升级**：线上网关通常会部署 2 到 4 个 EPP 副本防单点。如果使用事件订阅模式，所有 EPP 副本同时订阅同一条 vLLM KV Events 广播流，各自在本地内存维护一份等价的全局前缀索引，省去了每次请求查询 Redis 或外部数据库的 RTT 开销。当某台推理 Pod 需要滚动升级或缩容排空（Drain）时，控制面先把该 Pod 从 EPP 候选列表摘除，允许在途的多轮会话自然结束或平滑切往同池其他节点重算增量，避免强制中断正在进行中的长轨迹工具调用。

### 3.4 与 SGLang Router 的设计取舍对照

把 llm-d（Gateway API Inference Extension + EPP）和 SGLang Router（Rust 编写的高性能缓存感知路由器）放在同一张表里比较，两者的工程哲学非常清晰：

| 对比维度 | vLLM + llm-d（Gateway API EPP） | SGLang Router（Cache-Aware Router） | 工程取舍与选型建议 |
|---|---|---|---|
| 控制面形态 | 云原生 K8s 标准（Envoy Gateway + InferencePool + EPP CRD） | 独立轻量级 Rust 代理进程，内嵌近似 RadixTree 路由表 | 已有 K8s 网关治理与多租户鉴权的平台选 llm-d；追求极低代理时延与单二进制快启选 SGLang Router |
| KV 状态同步 | 支持主动订阅 vLLM KV Events 精确跟踪块写入与驱逐 | 默认在路由器内用近似树估算，支持结合指标同步与 PD 拆分协调 | 长轨迹高驱逐压力下，llm-d 的精确事件同步更能防「假命中」漂移 |
| 打分与防热点 | 可插拔多 Scorer 加权（前缀、队列、KV 利用率）加过载阈值 | 基于 `balance_abs_threshold` 与 `balance_rel_threshold` 在缓存亲和与负载均衡间切换 | 两者殊途同归：都在队列失衡超过阈值时果断放弃前缀亲和、保护尾延迟 |
| PD 分离联动 | 原生支持 P 池与 D 池分别打分，先选热 P 节点再按显存选 D 节点 | 支持 Prefill 与 Decode 池双端路由及 Bootstrap 握手转发 | 规模化 Agentic 集群均需在路由层拆开 P 池前缀亲和与 D 池显存均衡 |

---

## 第 4 章 长轨迹与多分支 Agent 的 PD 分离联动与分级 SLO 调度

当集群规模跨过 8 到 16 卡、同时承载长轨迹多轮会话与多优先级业务时，单纯把所有机器做成同构混部池会遇到新天花板：几十条 32k 上下文的增量 Prefill 随时会打断正在输出的交互式 Decode。把 PD 分离（见 [VLLM-15｜规模｜PD 分离：NIXL、KV 传输与 P/D 感知路由](./15-pd-disagg.md)）与 Agentic 路由结合起来，调度逻辑需要做三处专门适配。

### 4.1 工具回传后的增量 Prefill 与共享前缀批处理

在 PD 分离的 Agentic 集群里，一次工具调用返回后的生命周期变为三步：

1. **P 池命中与增量计算**：EPP 按前缀索引把工具回传请求优先派往手里已经存有第 $`t-1`$ 轮 KV 块（或通过 LMCache / Mooncake 共享池快速拉取）的 P 实例。P 实例只需计算本轮新增的 1,280 到 1,792 token 的增量 Prefill，算完后通过 NIXL（RDMA）把完整 KV 块或增量块推送给目标 D 实例。
2. **D 池按显存与并发均匀挑选**：D 实例不吃前缀命中率（它只做自回归 Decode），但要扛住多轮长上下文的显存占用。因此对 D 池打分时，权重应反过来偏向 `kv-cache-utilization-score` 与当前活跃序列数，避免长序列挤爆单个 D 节点的 KV 块池。
3. **子 Agent 扇出时的共享前缀批处理**：当编排器明确知道自己要同时发起 16 个共享 16k 仓库上下文的子 Agent 分支时，最糟糕的做法是并发把 16 个请求在 0 ms 同时扔进网关（此时父请求还没算完，没有任何实例有缓存，16 个请求全打冷机，16k 上下文被重复算 16 遍！）。最佳实践是在编排器或网关侧做**首请求预热或短窗合并（Prefix Coalescing）**：先让第 1 条分支或父请求完成 16k 前缀的 Prefill 并广播 KV 就绪事件，或者在 20 到 50 ms 窗口内把同前缀请求成批派给 2 到 3 台 P 节点，既把 16k 前缀的重复计算从 16 次降到 2 到 3 次，又把单机并发压力均匀摊开。

### 4.2 三级 SLO 优先级与反饥饿老化策略

真实生产集群往往不会只跑一种 Agent 流量，通常同时混跑三类时延容忍度截然不同的请求：

- **一级（交互首轮与用户直连 Agent）**：用户在终端或编辑器里盯着光标等首字，TTFT SLO 通常严卡在 **500 ms** 以内。
- **二级（后台自主规划与多步工具循环）**：异步执行的编码修复或调研任务，单步工具本身就要跑 3 到 10 秒，模型 TTFT 容忍度在 **1,500 到 2,000 ms**。
- **三级（批量离线评测与回归测试）**：一次性提交几百条轨迹跑 SWE-bench 或效果评估，吞吐优先，但也不能因为一直插队导致无限期超时失败。

如果直接用默认先来先服务（FIFO），一旦批量评测突然灌进几十条长请求，交互首轮用户的请求就会排在几秒长队后面，SLO 瞬间崩盘；反之，如果做成死板的静态严格优先级（Strict Priority），在高峰期持续涌入的交互与规划请求会把批量评测饿死，触发客户端大量 HTTP 504 超时重试，反而制造更大雪崩。

工业界最稳妥的解法是**优先级加线性老化提权（Priority with Aging）**，给每条在队列里等待的请求定义动态有效优先级（数值越小越先调度）：

$$P_{\text{eff}}(r, t) = P_{\text{base}}(\text{tier}_r) - \frac{t - t_{\text{arrive},r}}{T_{\text{aging}}}$$

其中基础优先级取 $`P_{\text{base}} \in \{0, 1, 2\}`$ 分别对应交互、规划与批量评测，老化步长 $`T_{\text{aging}}`$ 取 **900 ms**。一条批量评测请求刚进队时优先级是 2，让路给交互（0）与规划（1）；每等待 900 ms，它的有效优先级就提升 1 档，等待满 1,800 ms 时有效优先级追平新到达的交互请求，从而被稳定放行，既守住高优 SLO，又用数学上界彻底消除饥饿。

![分级优先配老化把交互 SLO 达标率从 25% 提到 83%](assets/29-agentic-serving-router/fig-06.svg)

---

## 第 5 章 离线 CPU 模拟器实算：四种路由策略与风暴压测全量对账

下面贴出在 CPU 上执行 `python3 29-agentic-serving-router/sim_agent_router.py --scenario all` 得到的完整真实输出，随后对四组结果逐项展开分析。

```text
=== Scenario 1: Tool Pause KV Retention Breakeven (Qwen3-32B BF16 KV, 40 GiB Pool) ===
 CtxTok  KV(MiB)   Recomp   PCIeRd  Keep=Rec  Keep=Off @1.5s      @5s           @15s(NoOff)
--------------------------------------------------------------------------------------------
   4096   1024.0  258.2ms   41.7ms   10.33s    2.19s keep_hbm   offload_host  recompute  
   8192   2048.0  520.8ms   83.3ms   10.42s    2.19s keep_hbm   offload_host  recompute  
  16384   4096.0 1059.0ms  166.7ms   10.59s    2.19s keep_hbm   offload_host  recompute  
  32768   8192.0 2188.0ms  333.3ms   10.94s    2.19s keep_hbm   offload_host  recompute  
  65536  16384.0 4656.0ms  666.7ms   11.64s    2.19s keep_hbm   offload_host  recompute  

=== Scenario 2: 8-Instance Cluster Routing (60 Agent Sessions x 6 Turns = 360 Reqs) ===
Policy            I/O    Hit%  Recomp%  P50(ms)  P99(ms)  Max/Avg     CV   Evict  Req/s
---------------------------------------------------------------------------------------
round_robin     57.6x   38.2%    61.8%    368.4   1810.8    1.00x   0.00   37184   9.55
least_loaded    57.6x   38.8%    61.2%    332.0   1224.4    1.13x   0.07   36224   9.68
prefix_only     57.6x   52.5%    47.5%  14358.9  87306.9    5.33x   1.86   62672   2.91
composite_epp   57.6x   77.0%    23.0%    127.7    746.3    1.38x   0.32       0   9.68

=== Scenario 3: Sub-Agent Fan-Out Hotspot Storm (1 Parent + 24 Branches, 16k Prefix) ===
Policy             Hit%   P50(ms)   P99(ms)  Max/Avg  LoadCV   Req/s
--------------------------------------------------------------------
round_robin       64.2%    1172.3    1244.6    1.28x    0.11    4.65
least_loaded      64.2%    1100.0    1184.6    1.92x    0.37    4.70
prefix_only       90.6%    3181.4    6569.1    8.00x    2.65    2.33
composite_epp     64.2%    1244.6    1454.6    1.60x    0.25    4.45

=== Scenario 4: Agent Multi-Tier SLO Scheduling (FIFO vs Priority+Aging) ===
Scheduler         Inter-P99  SLO<=500ms   Plan-P99  BatchMaxW  Batch-P99
------------------------------------------------------------------------
FIFO               2252.4ms       25.0%   2305.4ms   2340.5ms   2470.5ms
Priority+Aging      867.6ms       83.3%   1785.4ms   2683.4ms   2813.4ms
```

![复合 EPP 路由把 8 实例集群 TTFT P99 压到 746 毫秒](assets/29-agentic-serving-router/fig-04.svg)

![子 Agent 扇出风暴下纯前缀路由会打穿单实例](assets/29-agentic-serving-router/fig-05.svg)

四组数据把线上最容易犯的三个架构误区照得一清二楚：

1. **为什么 Scenario 2 里 `prefix_only` 不仅延迟崩塌，连缓存命中率（52.5%）都远不如 `composite_epp`（77.0%）？** 这是一个极其经典的反直觉现象。60 条会话共享 3 套 2,048 token 的系统提示和工具定义（Persona 0、1、2）。第 1 批会话热身完毕后，只有前 3 台实例手里存着这 3 套系统提示。此后所有新进来的会话在第 1 轮做前缀匹配时，都只命中这 3 台实例，于是 `prefix_only` 把全部 60 条会话死死钉在这 3 台机器上，另外 5 台机器完全闲置！结果这 3 台机器负载飙到全集群均值的 **5.33 倍**，单机 131k KV 池瞬间被挤爆，疯狂触发 **62,672 次** LRU 块驱逐，刚算完的历史对话转身就被挤出显存，最终命中率反倒跌到 52.5%，TTFT P99 暴涨到 **87.3 秒**，吞吐惨跌到 2.91 req/s。而 `composite_epp` 在第 1 轮看到热机排队或显存升高，会把新会话均匀分散到全部 8 台实例上；从第 2 轮到第 6 轮，各会话又稳稳粘回自己专属的那台实例，总工作集优雅落在 8 台实例总计 1.05M KV 池内部，实现 **0 次驱逐**、**77.0% 命中率**，TTFT P50 压缩到 **127.7 ms**，P99 压缩到 **746.3 ms**（比轮询快 2.4 倍，比最少负载快 1.6 倍）。
2. **为什么 Scenario 3（单波 24 路冷扇出风暴）里 `least_loaded`（P99 1,184.6 ms）反而比 `composite_epp`（1,454.6 ms）略快一点？** 请诚实面对这一边界：在这场极端单波风暴中，1.5 秒前只有实例 0 缓存了 16k 仓库前缀，另外 7 台实例完全是冷的。`composite_epp` 为了吃前缀红利，先让实例 0 接下前 `cap=2` 条并发排队分支后才把剩余分支溢流给冷机，因此实例 0 上总计跑了略多几条请求（Max/Avg 1.60 倍 vs 轮询 1.28 倍），拉高了约 210 ms 的 P99；但它已经把 `prefix_only` 的 **6,569.1 ms** 灾难性尾延迟压低了 **77.9%**！更重要的是，一旦这 24 条分支进入第 2 轮工具调用，刚才被溢流预热起来的 8 台实例都会变成热机，`composite_epp` 的长尾优势会立刻重新拉开。
3. **Scenario 4 的 SLO 收益边界**：引入 900 ms 老化步长后，交互首轮达标率从 25.0% 猛增至 **83.3%**、P99 压降 61.5% 到 867.6 ms，后台规划 P99 也顺带降了 22.6% 到 1,785.4 ms；付出的唯一可控代价是批量评测的 P99 从 2,470.5 ms 微增至 2,813.4 ms（+13.9%），且最大等待被老化机制牢牢锁在 2.68 秒以内，没有出现任何一条超时饿死任务。

---

## 第 6 章 调参手册、排障清单与上线核对清单

### 6.1 引擎侧与路由侧核心参数对照

要把多轮 Agentic 集群稳稳跑在低重算、低尾延迟的工作点上，必须同时调好单机 vLLM 参数与集群路由参数：

| 所属层面 | 参数名或配置项 | 推荐起步值 | 调优逻辑与注意事项 |
|---|---|---|---|
| 单机 vLLM | `--enable-prefix-caching` | 开启（V1 默认开启） | Agentic 服务绝对不可关闭；同时用 `--kv-cache-dtype fp8` 或 NVFP4 尽量把单卡 KV 池做大，减少 LRU 驱逐 |
| 单机 vLLM | `--kv-transfer-config`（卸载连接器） | 按工具停顿分布决定：P50 > 2.5 s 开启主机内存卸载（LMCache / OffloadingConnector） | 停顿多在 1 秒内的超短工具调用优先靠更大 GPU KV 池保活；3 到 30 秒慢工具（CI 构建、网页抓取）开主机卸载收益最大 |
| 单机 vLLM | `--scheduling-policy` | 混跑多级业务时启用 `priority`（配合客户端 `priority` 字段） | 必须在网关或编排层实现老化提权，防止纯静态优先级饿死低优批量评测 |
| 路由 EPP | `prefix-cache-score` 权重 | 0.50（范围 0.45 到 0.65） | 权重过低会导致多轮会话频繁漂移重算；权重过高且无队列上限会诱发共享系统提示热点 |
| 路由 EPP | `queue-depth-score` 权重与 `queue_norm_floor` | 权重 0.35，归一化下限 8 | 分母必设下限（如 8），避免空闲集群里 1 条在途请求扣满额惩罚而破坏亲和性 |
| 路由 EPP | `hotspot_queue_cap` 与 `kv_util` 溢流阈值 | `cap=2`（紧 TTFT SLO）或 `cap=4`（吞吐优先），`kv_util > 0.88` 惩罚 | 压测时专门注入 16 到 32 路同前缀并发扇出，验证最大负载比 ≤ 2.0 倍 |

一份面向 Agentic 多轮集群的单机 vLLM 参考起服配置（搭配 llm-d EPP 与主机 KV 卸载连接器）：

```bash
vllm serve Qwen/Qwen3-32B \
  --tensor-parallel-size 2 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --scheduling-policy priority \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.92 \
  --kv-events-config '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5557"}'
```

### 6.2 五类高频 Agentic 集群故障排查表

| 线上现象 | 根因定位 | 排查指标与修复手段 |
|---|---|---|
| 前缀缓存已开，但跨轮命中率长期停在 10% 到 20% | 前端仍在使用无状态轮询，或客户端每轮在系统提示最前面注入了动态时间戳与随机 `request_id` | 抓连续两轮的 `prompt_token_ids` 逐块比对，把时间戳等动态字段移到 prompt 末尾；网关切换为 EPP 前缀感知路由 |
| 集群整体 GPU 利用率不到 40%，但少数 2 到 3 台实例 TTFT 飙到数十秒且疯狂抢占 | 路由只开了前缀亲和（或 `hotspot_queue_cap` 过大），所有共享同一系统提示的新会话全部粘死在首批预热节点上 | 对比各实例请求分布的 `Max/Avg` 与 `vllm:num_requests_waiting`；启用 `queue-depth-score` 加 `cap=2` 过载惩罚并设好 `queue_norm_floor` |
| 主机卸载已开启，但工具恢复后的 TTFT 反而比不卸载慢 | PCIe 通道被多卡通信或同机数据加载占满，或经慢速网络拉取远端 KV 导致 $`t_{\text{reload}} > t_{\text{recompute}}`$ | 用 `sim_agent_router.py --scenario pause` 核对真实有效带宽与重算时间；短于 2 秒的停顿留在 HBM，带宽不足时缩小卸载范围或直接重算 |
| 子 Agent 扇出任务每次第一波都出现 16 次完全重复的 Prefill | 编排器在父上下文尚未写入任何实例 KV 前，0 ms 并发把所有分支一起发给网关 | 在编排器先完成父请求或首分支预热（或在网关加 30 ms 同前缀合并窗口），再释放后续并发分支 |
| 高峰期离线评测任务大面积 504 超时 | 开了严格静态优先级且无老化机制，低优队列长期得不到调度槽位 | 引入线性老化步长（如每 900 ms 提升一档有效优先级），并在监控里单独告警低优队列 `max_wait_ms` |

### 6.3 上线前八条核对清单

1. **Prompt 前缀稳定性审查**：确认系统提示、工具 JSON Schema 与多轮历史拼接严格保持字节级一致，动态时间戳、trace ID 与随机种子全部挪到 prompt 尾部，不破坏前序满块哈希。
2. **Tool Pause 分布画像**：采集业务真实工具调用耗时 P50 与 P95，对照 `sim_agent_router.py --scenario pause` 的两条拐点（约 2.2 秒与 10.6 秒），明确哪些会话留在 HBM、哪些走主机卸载、哪些直接重算。
3. **EPP 三因子权重与防归一化坑校验**：确认已启用 `prefix-cache-score`、`queue-depth-score` 与 `kv-cache-utilization-score`，且队列分母已设归一化下限，不会因 1 条在途请求破坏亲和。
4. **KV Events 同步与驱逐观测**：开启 `--kv-events-config` 并监控事件延迟与各实例 `vllm:prefix_cache_hits` 指标，确认无「路由以为命中、引擎早已驱逐」的假命中漂移。
5. **共享系统提示防热点压测**：模拟 60 条以上共享相同系统提示的多轮会话持续打压，验收集群各实例请求数 Max/Avg ≤ 1.5 倍、驱逐速率保持低位。
6. **扇出风暴专项演练**：注入 1 父加 24 并发子分支的同前缀突发流量，确认 `hotspot_queue_cap` 正常触发溢流，单机未出现队列雪崩。
7. **PD 分离双池打分隔离**：若已部署 PD 分离，确认 P 池按前缀亲和打分、D 池按显存余量与并发度均衡打分，未把同一套前缀权重错配到 D 池。
8. **多级 SLO 与反饥饿验收**：同时压测交互首轮与批量评测两类流量，确认交互 P99 守住目标 SLO 且批量评测最大等待时间收敛在超时红线之内。

---

## 诚实清单（边界与未实测项）

- **离线 CPU 仿真边界**：`sim_agent_router.py` 在 CPU 上以离散事件与确定性随机种子复现 8 实例块级 LRU、连续前缀哈希匹配与三因子 EPP 打分，其中 Prefill 吞吐（16,000 tok/s）、Decode 速度（65 tok/s）与 PCIe 带宽（24 GiB/s）为典型单卡参考参数；真实多节点集群还存在 NIXL 网络抖动、KV Events 订阅几十毫秒同步延迟以及连续批处理步长波动，上线前须在目标集群用真实轨迹回放校准权重与 `hotspot_queue_cap`。
- **Tool Pause 成本模型近似**：主机内存折价系数 $`\gamma_{\text{host}} = 0.05`$ 与异步写回额外干扰系数 0.25 属于工程经验折算，若宿主机内存带宽或 CPU 内存容量本身成为瓶颈，留显存与卸主机之间的 2.19 秒拐点会相应右移。
- **单波扇出风暴的权衡**：Scenario 3 已如实展示，在 100% 冷集群的纯单波突发扇出下，允许少量排队以换取前缀命中的 `composite_epp`（P99 1,454.6 ms）略慢于完全不管前缀的 `least_loaded`（1,184.6 ms）；只有当请求存在多轮后续交互或前置预热时，前缀感知路由才会全面胜出。

## 参考文献

[1] llm-d Project. llm-d: Kubernetes-native Distributed Inference & KV-Cache-Aware Routing. GitHub <https://github.com/llm-d/llm-d>

[2] Kubernetes SIG Network. Gateway API Inference Extension (Endpoint Picker / EPP Scorer Specification). GitHub <https://gateway-api-inference-extension.sigs.k8s.io/>

[3] vLLM Team. vLLM x AgentX: Optimizing for Real-World Agentic Serving. vLLM Blog (2026-09-08) <https://vllm.ai/blog/2026-09-08-vllm-agentx>

[4] vLLM Team. Serving Agentic Workloads at Scale with vLLM x Mooncake. vLLM Blog (2026-05-06) <https://vllm.ai/blog/2026-05-06-mooncake-store>

[5] vLLM Team. Tiered KV Cache Offloading in vLLM. vLLM Blog (2026-09-10) <https://vllm.ai/blog/2026-09-10-tiered-kv-offloading>

[6] Liu Y, et al. LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference. arXiv (2025) <https://arxiv.org/abs/2510.09665>

[7] vLLM Team. vLLM Router: A High-Performance and Prefill/Decode Aware Load Balancer for Large-scale Serving. vLLM Blog (2025-12-13) <https://vllm.ai/blog/2025-12-13-vllm-router-release>

[8] sgl-project. SGLang Router (Cache-Aware Load Balancing). GitHub <https://github.com/sgl-project/sglang>

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-vllm/blob/main/colab/29-agentic-serving-router.ipynb) · 上一章：[VLLM-28｜专题｜多模态 VLM 推理：ViT 编码流水线、图像前缀哈希与显存账本](./28-multimodal-vlm.md) · [目录](./README.md) · 下一章：[VLLM-30｜前沿｜V1 确定性、精度对齐与插件扩展：批不变算子、多流 Trace 归因与多平台入口](./30-determinism-alignment-plugins.md)
