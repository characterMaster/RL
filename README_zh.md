# RLVR 筛选与多样性审计

本项目研究：按正确回答数量筛选题目，是否改变观察到的训练期解法多样性趋势；复用筛选回答进行评估，是否带来额外影响。

项目保留原有有限合成实验，并提供真实 Countdown 数据准备、精确判题、解空间枚举、checkpoint 采样、配对 bootstrap 分析和图表输出。

- **实验记录与结果汇总（2026-10-29）**：[RESULTS_REPORT.md](docs/RESULTS_REPORT.md)
- **完整中文项目文档**：[PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md)
- **本地验证记录**：[VALIDATION.md](docs/VALIDATION.md)
- **Colab notebook**：[02_colab_real_audit.ipynb](notebooks/02_colab_real_audit.ipynb)
- **真实实验配置**：[audit.json](configs/audit.json)
- **无需 GPU 的演示配置**：[smoke.json](configs/smoke.json)

## 本地快速开始

Python 3.10+；本次本地验证使用 Python 3.12。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_audit.py demo --out results/demo-001
```

`demo` 使用人工题目和模拟回答，不下载模型，不需要 GPU。演示图表与摘要均明确标记为模拟数据。

## 真实实验的四个阶段

以下命令在项目根目录执行。真实模型采样需要 CUDA GPU；请使用 Colab notebook。

```bash
python -m pip install -r requirements-model.txt

# 如果已使用随包提供的 data/countdown-v1，可跳过 prepare。
python run_audit.py prepare --config configs/audit.json --out data/countdown-v1
python run_audit.py sample --config configs/audit.json --problems data/countdown-v1/problems.jsonl --out results/real-001/raw
python run_audit.py score --run results/real-001/raw --out results/real-001/scored
python run_audit.py analyze --scored results/real-001/scored --out results/real-001/analysis
```

`prepare`、`score`、`analyze` 要求新的输出目录；`sample` 支持用相同命令断点续跑。原始回答不齐时，`score` 会拒绝继续，防止改变评估分母。

## 当前验证边界

本地已验证 CPU 数据准备、判题、完整结构枚举、模拟回答断点续跑、统计分析与绘图。完整 3B checkpoint 的 CUDA 推理尚需在 Colab 上做小规模试跑。不要把演示结果或人工测试中的正确率当作模型表现。
