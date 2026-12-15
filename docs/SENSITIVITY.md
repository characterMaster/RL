# 补充实验：覆盖预算和筛选稳定性

两项实验均使用 120 道正式评估题和原主规则，各 checkpoint 在筛选池的 64 条回答中至少有 16 条正确。主轨迹是 150、200、400，原定轨迹是 25、200、400。Γ 等于保留题平均覆盖变化减去全体题平均覆盖变化，变化均取末端减起点。

## 实验 1：采样预算

[sensitivity-step150/budget_sensitivity.csv](../results/eval-001/sensitivity-step150/budget_sensitivity.csv) 报告独立 B128 下的两组变化、Γ 和逐点 95% 区间。[曲线图](../results/eval-001/sensitivity-step150/budget_sensitivity.png) 展示相同的 Γ。按原协议对题目配对 bootstrap 2,000 次，所有预算共用题目索引，保留集合固定。

| K | AC Γ [95% CI] | Signed Γ [95% CI] |
|---:|---:|---:|
| 8 | −0.014 [−0.164, 0.126] | −0.017 [−0.055, 0.015] |
| 16 | −0.173 [−0.399, 0.039] | −0.039 [−0.088, 0.001] |
| 32 | −0.409 [−0.753, −0.098] | −0.055 [−0.121, −0.003] |
| 64 | −0.711 [−1.200, −0.268] | −0.067 [−0.149, −0.005] |

点估计随 K 增大而更负，AC 规则下变化尤其明显。K=8 时，两组 AC 覆盖都略有上升。原定轨迹的固定保留集合为空，[对应结果](../results/eval-001/sensitivity-step25/budget_sensitivity.csv) 只给出全体题变化。

## 实验 2：重划回答池

在每道题、每个 checkpoint 内无放回抽取 64 条筛选，所有 checkpoint 均达标才入选。重划 2,000 次，随机种子 20261212。输出每次保留题数、与原集合的 Jaccard（交集题数除以并集题数）、逐题入选频率。有可用结构数据时输出 K=32 的 Γ。空保留组的 Γ 和空并集的 Jaccard 均留空。下列范围取重划分布的 2.5% 和 97.5% 分位数，条件于已有回答。

- **全池重划（pooled）** 从原 A64+B128 合计 192 条中抽 64 条。已有正确数足以按超几何分布直接模拟每次筛选。主轨迹保留数中位数 32，中央 95% 范围 30–34；对原 33 题的 Jaccard 中位数 0.914，范围 0.857–0.970。正式逐条结构记录位于集群，本次运行的 pooled Γ 留空。
- **固定独立评估池（fixed_eval）** 预留原 B 的前 64 条评估，从原 A 和 B 后半合计 128 条中抽 64 条筛选。评估回答与筛选池始终无交集。AC Γ 中位数 −0.270，中央 95% 范围 [−0.346, −0.175]；signed 为 −0.067 [−0.068, −0.066]。这项对照量化筛选随机性，评估池本身的采样波动未计入。
- **原定轨迹** 全池重划中 1,957/2,000 次保留集合为空。固定评估池对照中只有 47/2,000 次能估计 Γ，不足以给出稳定的保留组结论。

[主轨迹汇总](../results/eval-001/sensitivity-step150/summary.json) 和 [原定轨迹汇总](../results/eval-001/sensitivity-step25/summary.json) 记录种子、运行标识、非缺失次数、分位数及是否读取逐条评分。各目录下的 splits.csv 和 membership.csv 分别保留每次重划与每道题的结果。

## 复现

在项目根目录执行，依赖沿用 requirements.txt。每次指定一个新的输出目录。

```bash
python run_sensitivity.py --out results/eval-001/sensitivity-step150
python run_sensitivity.py --early step25 --out results/eval-001/sensitivity-step25
```

若有正式评分目录（含 manifest.json 和 responses.jsonl），可用下列命令计算每次随机重划后剩余 B128 的完整 Γ。程序核对逐条数据哈希和 run_id，AC 与 signed 采用完全相同的划分。这里的独立性指预先分开的筛选与评估回答，重复重划并不生成新的模型回答。

```bash
python run_sensitivity.py --scored results/eval-001/scored --out results/eval-001/sensitivity-step150-scored
```
