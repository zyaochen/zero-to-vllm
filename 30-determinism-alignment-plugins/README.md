# VLLM-30 配套代码：V1 确定性、精度对齐、多流归因与插件扩展

纯 Python 3.11+ 标准库模拟器，无需 GPU 即可在 CPU 复现 VLLM-30 正文全部账本与检查器：

- `sim_vllm_align_plugin.py`：
  1. Split-KV 归约序漂移、Eager (`-O0`) 与 Piecewise 编译 36 层二分定位、量化「方案损失 vs 实现误差」两段拆解；
  2. `vllm bench serve` Pareto 非支配前沿提取、双口径 Goodput 与三流并发（Compute + NCCL + KV Connector DMA）区间并集归因；
  3. V1 DBO（Dual-Batch Overlap）Decode 批量拐点与 DCP（Decode Context Parallel）全局 `logsumexp` 精确无损合并；
  4. vLLM `entry_points` 平台优先级、环境变量白名单延迟加载，以及 Out-of-Tree `CustomOp` 的 `register_fake` 与流透传编译安全校验。
- `test_vllm30.py`：9 个单元测试。

## 运行命令

```bash
python3 test_vllm30.py -v
python3 sim_vllm_align_plugin.py
```
