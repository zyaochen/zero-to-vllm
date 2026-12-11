# VLLM-27 Qwen4-35B-A3B 部署实战

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-vllm/blob/main/colab/27-qwen4-35b-a3b-deploy.ipynb)　CPU 规划器和单元测试可以直接在 Colab 里跑。

对应文档：[book/27-qwen4-35b-a3b-deploy.md](../book/27-qwen4-35b-a3b-deploy.md)（VLLM-27｜实战｜Qwen4-35B-A3B 部署：原生 NVFP4 KV 与 n-gram 主机卸载）。

验证基线：vLLM 主干 `6f7845a963`（2026-12-11），发行版 `v0.35.0`；运行 Qwen4-35B-A3B 需 `v0.36.0` nightly 或官方镜像 `vllm/vllm-openai:qwen4`。规划器只用 Python 标准库，不联网、不需要 GPU。

| 文件 | 运行环境 | 内容 |
|---|---|---|
| `deploy_planner.py` | CPU | 10 个场景：`ckpt / state / kv / host / mem / fit / rank / mtp / decode / all` |
| `commands.py` | CPU | 生成各档位 vLLM / SGLang 启动与压测命令（只打印，不启动） |
| `bench_checks.py` | CPU | 校验冒烟响应与 `/metrics` 前后快照的 MTP 接受率差值 |
| `test_deploy_planner.py` | CPU | 单元测试，钉死 `config.json`、HF safetensors 字节、`nvfp4_kv_cache_full_dim` 与 `results/sim.txt` |
| `results/sim.txt` | CPU | `python3 deploy_planner.py --scenario all` 的基准输出 |
| `serve.sh` / `bench.sh` | GPU | 各卡型启动脚本与冒烟/压测/长上下文/MTP 快照脚本 |

## 运行

```bash
cd zero-to-vllm/27-qwen4-35b-a3b-deploy
python3 deploy_planner.py --scenario all
python3 deploy_planner.py --scenario mem --gpu h100 --fmt fp8 --kv-dtype nvfp4
python3 deploy_planner.py --scenario rank
python3 commands.py --profile h200-fp8 --mtp 3
python3 -m unittest test_deploy_planner -v
```
