# VLLM-28 多模态 VLM 推理：ViT 编码流水线、图像前缀哈希与显存账本

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-vllm/blob/main/colab/28-multimodal-vlm.ipynb)　CPU 模拟器与单元测试可以直接在 Colab 里跑。

对应文档：[book/28-multimodal-vlm.md](../book/28-multimodal-vlm.md)（VLLM-28｜专题｜多模态 VLM 推理：ViT 编码流水线、图像前缀哈希与显存账本）。

本目录所有代码只依赖 Python 3.11+ 标准库，不需要 GPU 或外部模型文件。

| 文件 | 运行环境 | 内容 |
|---|---|---|
| `sim_vlm_budget.py` | CPU | 动态分辨率 token 计算器、三项显存账本（ViT 激活 / mm_cache / LLM KV）、内容哈希 LRU 编码缓存与 Chunked Prefill 流水线模拟器 |
| `test_vlm_budget.py` | CPU | 18 个单元测试，覆盖 smart resize、视频时序合并、内容哈希、LRU 驱逐、TP 切分模式与 EC 分离收益 |

## 运行

```bash
cd zero-to-vllm/28-multimodal-vlm
python3 -m unittest test_vlm_budget -v
python3 sim_vlm_budget.py --scenario all
python3 sim_vlm_budget.py --scenario tokens
python3 sim_vlm_budget.py --scenario mem
python3 sim_vlm_budget.py --scenario pipeline
python3 sim_vlm_budget.py --scenario compare
```
