# VLLM-29 Agentic Serving 与前缀感知集群路由：多轮 KV 保活、工具暂停与 llm-d 调度

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-vllm/blob/main/colab/29-agentic-serving-router.ipynb)　CPU 模拟器与单元测试可以直接在 Colab 里跑。

对应文档：[book/29-agentic-serving-router.md](../book/29-agentic-serving-router.md)（VLLM-29｜专题｜Agentic Serving 与前缀感知集群路由：多轮 KV 保活、工具暂停与 llm-d 调度）。

本目录所有代码只依赖 Python 3.11+ 标准库，不需要 GPU 或集群环境。

| 文件 | 运行环境 | 内容 |
|---|---|---|
| `sim_agent_router.py` | CPU | Tool Pause KV 保活/卸载/重算盈亏平衡计算器、8 实例集群 4 种路由策略对比（60 会话 × 6 轮）、子 Agent 扇出热点风暴与多级 SLO 防饥饿调度模拟器 |
| `test_agent_router.py` | CPU | 16 个单元测试，覆盖 Tool Pause 拐点、链式块哈希前缀命中、LRU 驱逐、EPP 复合打分、热点风暴防护与防饥饿老化调度 |

## 运行

```bash
cd zero-to-vllm/29-agentic-serving-router
python3 -m unittest test_agent_router -v
python3 sim_agent_router.py --scenario all
python3 sim_agent_router.py --scenario pause
python3 sim_agent_router.py --scenario route
python3 sim_agent_router.py --scenario hotspot
python3 sim_agent_router.py --scenario slo
```
