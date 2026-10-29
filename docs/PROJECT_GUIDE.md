# RLVR 多样性评估审计：项目文档

版本：2026-10-20。项目截止日期：2026-10-30。

本项目使用保存的 GRPO checkpoint，研究两个问题：按正确回答数筛选题目是否改变解法覆盖度的训练期趋势，以及复用筛选回答进行评估是否产生额外差异。代码不训练模型。

## 1. 交付内容与当前状态

已实现：

- 保留原有有限合成实验，提供独立的真实实验命令入口。
- 从公开 Countdown 题库准备数据，排除候选训练池及语义重复题。
- 精确分数判题、四数字解空间穷举、加法/乘法 AC 规范化。
- 三个 checkpoint 的推理适配器，预先分配独立 A/B 池，按批原子保存并断点续跑。
- 正确率、固定预算结构覆盖度、归一化覆盖度、条件多样性。
- 全体/保留/排除题比较、等样本量复用对照、配对 bootstrap、同规模随机子集参考与解空间分层。
- CSV 表、四张图、自动摘要、Colab notebook 和无需 GPU 的离线演示。

本地已跑通 CPU 基础测试、真实数据准备及离线端到端演示。3B checkpoint 的完整 CUDA 推理尚未在本机执行，需要先在 Colab GPU 上运行开发题试验。具体测试记录见 [VALIDATION.md](VALIDATION.md)。

## 2. 数据到底在哪里

有三类数据，不要混淆：

| 数据 | 来源 | 当前状态 |
|---|---|---|
| 题目：nums、target | [公开 Countdown 题库](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4) | 已下载并准备 150 道固定题 |
| 每题全部合法表达式结构 | 本项目穷举求解器 | 已计算，共 1,827 个结构 |
| 模型原始回答 | 三个 checkpoint 的随机生成 | 正式模型回答尚待在 GPU 上生成 |

已经准备好的文件：

- `data/countdown-v1/problems.jsonl`：30 道开发题、120 道评估题，每题含合法结构及代表表达式。
- `data/countdown-v1/manifest.json`：数据版本、种子、排除统计、50,000 个候选训练行号、文件内容摘要及软件版本。

数据源 revision：`408f70d177020686d34a56bba5952feb45aaaee4`。

本次准备的统计：

| 阶段 | 数量 |
|---|---:|
| 原始题目 | 490,364 |
| 四数字题目 | 249,732 |
| 删除与候选训练池语义重叠的四数字行 | 25,645 |
| 删除剩余语义重复行 | 460 |
| 剩余唯一候选题 | 223,627 |
| 开发 / 评估题 | 30 / 120 |
| 入选题解空间大小范围 | 1–50 |
| 120 道评估题中的单解结构题 | 19 |

这里只对随机顺序下需要检查的候选题运行求解器；本次检查的前 150 道均有解。不能由此推断剩余 223,627 道题全都有解。

### 排除训练重叠的规则

在原始三/四数字混合题库上执行 `shuffle(seed=42).select(range(50000))`，取得候选训练池，再做四数字筛选。不能先筛选四数字题再重建训练池。

语义键为 `(tuple(sorted(nums)), target)`，例如 `[1,2,3,4] -> 24` 与 `[4,3,2,1] -> 24` 属于同一道题。开发集与评估集的语义键不相交。进入模型 prompt 时，输入数字使用固定排序。

原作者 [训练脚本](https://github.com/philschmid/deep-learning-pytorch-huggingface/blob/main/training/scripts/run_r1_grpo.py) 公开了这一候选池构造方式。排除候选池是一种保守控制，但不能单凭当前公开代码证明历史 checkpoint 的完整训练来源。因此 manifest 中 `held_out_claim` 固定为 false；报告默认写作“评估审计”，不要直接宣称已证明 held-out 泛化。

## 3. 代码结构

```text
run_audit.py                    # 真实实验 CLI：prepare/sample/status/score/analyze/demo
run_finite.py                   # 原有有限概率模型实验
configs/audit.json              # 正式实验协议
configs/smoke.json              # 小规模模拟演示协议
src/expressions.py              # 受限表达式解析、Fraction 判题、AC 结构 ID
src/solver.py                   # 子集动态规划，穷举全部合法结构
src/dataset.py                  # 训练候选池排除、去重、可解性、固定划分
src/sampling.py                 # mock / Transformers 后端，原子写入、续跑和进度
src/scoring.py                  # 完整回答池验证，失败原因和吞吐量统计
src/analysis.py                 # 指标、筛选、复用、bootstrap、随机子集、图表
src/protocol.py                 # 实验配置检查
src/io_utils.py                 # JSON/JSONL/CSV、内容哈希、环境记录
src/coverage.py                 # 原有覆盖度计算，继续复用
tests/                         # 无需网络、GPU、模型权重的自动化测试
notebooks/02_colab_real_audit.ipynb
tools/package_project.py        # 打包代码、文档、固定题集；不包含模型和虚拟环境
```

核心代码的注释说明了统计或实现选择的原因，例如为什么不能按计算值合并表达式、为什么错误回答必须保留在分母、为什么 bootstrap 必须在同一批题目索引上计算差异。

## 4. 本地安装与第一次运行

在项目根目录执行。建议 Python 3.12；最低 Python 3.10。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_audit.py demo --out results/demo-001
```

`demo` 只使用 `tests/fixtures/problems.jsonl` 中的人工题目及 mock 回答。每次使用新的输出目录。它应生成：

```text
results/demo-001/
  data/       # 人工演示题及枚举解
  raw/        # 模拟回答及冻结的采样清单
  scored/     # 判题结果、失败原因、演示吞吐量
  analysis/   # CSV、图和 summary.md
```

演示中的吞吐量是 CPU 模拟器速度，不是 GPU 推理速度；图表及摘要会显示 `SYNTHETIC DEMO` / “模拟演示数据”。

原来的合成实验仍可独立运行：

```bash
python run_finite.py --config configs/finite.json --out results/finite-001
```

它直接抽取结构类别计数，并与已知概率下的理论期望比较。原有 Monte Carlo 标准误仅衡量模拟误差，不是正式模型实验的置信区间。

## 5. 正式协议与数据流

默认配置见 `configs/audit.json`：

| 项目 | 默认值 |
|---|---|
| 模型 | philschmid/qwen-2.5-3b-r1-countdown |
| checkpoint 顺序 | step25、step200、step400 |
| 模型 revision | 8da99c421d1fc90f2d6d28dce8ac55cd59b05982 |
| 温度 / top-p / top-k | 0.7 / 0.9 / 0（关闭 top-k 截断） |
| 最大新 token | 1,024 |
| 精度 / 每批回答数 | float16 / 4 |
| 每题每 checkpoint 的 A / B | 64 / 128 |
| 复用比较样本数 | A64 对 B 的前 64 条 |
| 筛选 n | 16、32、64 |
| 最少正确数 m | 1、4、8、16 |
| 主规则 | n=64、m=16 |
| 主覆盖预算 K | 32；补充 8、16、64 |
| 条件正确回答预算 | 8、16 |
| bootstrap / 随机子集重复 | 2,000 / 1,000 |

每个 checkpoint 独立采样。所有回答在生成前已有 `(problem_id, checkpoint, pool, sample_index)`，同一道题不同池和批次使用不同的随机种子。A/B 中可以自然出现相同文本；不能为了“独立”而删除重复文本。独立指抽样过程独立。

每道题在三个 checkpoint 上都至少得到 m 个正确 A 回答时才保留。主评估完全使用 B128。阈值扫描共享同一个 A64 的预先固定前缀，不另行挑选最有利的回答。

复用实验的题集仍由 A 决定，比较 A64 与预先固定的 B64。筛选 n=16 时也可以计算 K=32，因为实际用于复用评估的两个 bank 各有 64 条；这与原合成程序的 K<=n 限制不同。

模型 prompt 由 `prompt_messages()` 固定，并保存内容哈希。它与 checkpoint 的 GRPO 训练 prompt 逐字一致（来源：philschmid/deep-learning-pytorch-huggingface 的 `training/scripts/run_r1_grpo.py` 中 `generate_r1_prompt()`，model card 中也有同样内容），包括 assistant prefill。仅在开发集上检查或调整 prompt；调整后重新开始一个 run，不混合旧回答。

## 6. 判题和“同一解法”的精确定义

`countdown-ac-v1` 规则：

1. 回答必须只有一个完整的 `<answer>...</answer>`。
2. 接受单个表达式，或 `表达式 = 整数目标值`；等号右侧必须与题目目标一致。
3. 输入叶子是正十进制整数字面量，每个给定数字按其出现次数使用一次。
4. 只允许二元 `+ - * /` 与括号。接受 `× ÷ −` 的字形替换。拒绝小数、幂、整除、变量、函数调用、隐式乘法、数字拼接和一元负号。
5. 中间结果允许负数和分数。使用 `Fraction` 精确比较，不设浮点容差。
6. 长度上限导致的截断回答一律计为失败，即使其中已有一个答案标签。
7. 加法和乘法节点分别展平、排序，合并结合律/交换律；减法与除法保持左右顺序和树结构。
8. 不使用分配律、消去律或任意代数化简，也不把树替换成计算值。

示例：

| 表达式 A | 表达式 B | 处理 |
|---|---|---|
| `(1+3)*(2+4)` | `(3+1)*(4+2)` | 同一结构 |
| `((1*2)*3)*4` | `(4*3)*(2*1)` | 同一结构 |
| `(1+3)*(2+4)` | `(1*2)*(3*4)` | 不同结构，虽然都等于 24 |
| `(8-3)-1` | `8-(3+1)` | 不同结构；本规则不转换减法 |
| `8/(3-8/3)` | 输入 `[3,3,8,8]`，目标 24 | 合法，依赖精确分数运算 |

求解器与模型判题共用规范化规则。求解器的状态同时保留“数值”和“结构”，不会因数值相同而丢掉其他解法。若模型产生一个合法但不在枚举集合中的结构，评分立即报错，要求检查求解器。

敏感性规则 `countdown-signed-v1`（`analyze --equivalence signed`）：在上述 AC 结构之上，把相邻的加减合并为一个带正负号的和，把相邻的乘除合并为一个分子/分母积；不同运算族之间的分组（如分配律）仍算不同结构。它把 `8+5-3` 与 `8-3+5`、`8*6/4` 与 `8/4*6`、`8-(5-3)` 与 `8-5+3` 视为同一解法。判题结果不变，只改变结构标签与解空间大小 |S|；主分析仍使用 `countdown-ac-v1`。每次分析都会输出 `equivalence_examples.csv`，并在 `summary.md` 中列出两种规则对固定示例的判定。

结构只是推理策略的代理指标；报告不能把这些 ID 直接等同于认知意义上的推理策略。

## 7. 从本地交付包转到 Colab

1. 在 Colab 上传并打开 `notebooks/02_colab_real_audit.ipynb`。
2. notebook 的上传单元格选择 `dist/rlvr-audit-colab.zip`。它包含代码、中文文档和已准备的 150 道题。
3. 选择 GPU runtime，安装 `requirements-model.txt`，先运行基础测试。
4. 挂载自己的 Google Drive。代码与模型缓存放临时运行盘，原始回答与协议放持久化目录。
5. 运行少量开发题的 pilot，查看 GPU 型号、截断率、回答格式和 `status` 输出的速度。
6. 确认吞吐量后再启动正式评估。notebook 的长任务开关默认关闭，按单元格说明开启。

Colab 的 GPU 类型、会话时长和额度可能变化，[官方 FAQ](https://research.google.com/colaboratory/faq.html) 不保证固定资源。每个原子批次文件保存后便可续跑；中断后重连、重新上传同一版本代码、恢复相同软件版本并运行相同采样命令即可。一个输出目录只由一个进程写入。

只下载选定 checkpoint 的推理文件，不克隆包含大量优化器状态的整个模型仓库。代码使用 `from_pretrained(..., subfolder=...)`。三个 checkpoint 的必需文件已核对，记录在 `checkpoint_inventory.json`。

### 开发集小规模试跑

```bash
python -m pip install -r requirements-model.txt
python run_audit.py sample --config configs/audit.json --problems data/countdown-v1/problems.jsonl --split dev --problem-limit 6 --checkpoint step25 --max-batches 4 --out results/pilot-001/raw
python run_audit.py status --run results/pilot-001/raw
```

这条命令最多新增 4 批，每批 4 条，只用于初步测速。可将 checkpoint 改成 step200、step400，在同一 pilot 目录测试各阶段。`--max-batches` 每次限制的是“新生成”的批数。

完整的 6 道开发题试验需要 6×3×192=3,456 条回答。移除 checkpoint 和批数限制，续跑完成：

```bash
python run_audit.py sample --config configs/audit.json --problems data/countdown-v1/problems.jsonl --split dev --problem-limit 6 --out results/pilot-001/raw
python run_audit.py score --run results/pilot-001/raw --out results/pilot-001/scored
python run_audit.py analyze --scored results/pilot-001/scored --out results/pilot-001/analysis
```

小 pilot 的筛选题数只用于发现流程和协议问题，不用来报告正式统计结论。

### 正式生成

```bash
python run_audit.py sample --config configs/audit.json --problems data/countdown-v1/problems.jsonl --split eval --checkpoint step25 --out results/main-001/raw
python run_audit.py sample --config configs/audit.json --problems data/countdown-v1/problems.jsonl --split eval --checkpoint step200 --out results/main-001/raw
python run_audit.py sample --config configs/audit.json --problems data/countdown-v1/problems.jsonl --split eval --checkpoint step400 --out results/main-001/raw
python run_audit.py status --run results/main-001/raw
```

不指定 `--checkpoint` 则依次运行全部三个，一次只加载一个模型。续跑会核对已完成批次并跳过；每个批次缺失、重复、编号错误或协议变更都会被发现。题集、解码参数、批大小、prompt 或采样代码变更需要新的 run 目录。随机种子可复现采样安排，但跨 GPU/驱动并不保证浮点结果逐 token 相同。

如果 GPU 显存不足，先在开发试验前调小 `batch_size`，然后使用新 run 目录；不要在一个正式 run 中途改精度或量化方式。

正式预算 69,120 条。用各 checkpoint 的实测条/秒估算耗时，再加上下载、加载和写盘时间。若必须缩减为 60 道评估题，要在正式生成前修改 `data.eval_size`，准备新的数据目录并在报告注明变化。代码不会根据结果自动挑题，也不允许对 eval 使用 `--problem-limit`。

## 8. 正式评分、分析与结果文件

```bash
python run_audit.py score --run results/main-001/raw --out results/main-001/scored
python run_audit.py analyze --scored results/main-001/scored --out results/main-001/analysis
```

`score` 要求每道题、每个 checkpoint 的 A/B 全部齐全。缺失生成不是错误回答，不能悄悄作为零分，也不能减少分母；应先续跑补齐。已生成但数学错误、格式错误或截断的回答则保留在分母中。

| 文件 | 内容 / 用途 |
|---|---|
| raw/manifest.json | 冻结配置、题集、数据来源、模型 revision、prompt/代码哈希、软件环境 |
| raw/batches/.../*.json | 原始文本、池、样本编号、种子、token 数、停止原因、每批耗时 |
| scored/responses.jsonl | 原始回答与判题/结构 ID |
| scored/diagnostics.csv | 各 checkpoint、池的正确/错误/截断原因计数 |
| scored/throughput.csv | 生成吞吐量；不含模型加载和文件 I/O |
| analysis/thresholds.csv | 每个阈值的题数、比例、覆盖变化、Gamma、复用变化、95% CI |
| analysis/group_metrics.csv | 每个阈值下，全体/保留/排除题的各 checkpoint 指标和可估计题数 |
| analysis/reuse.csv | 同一保留题集上 A64 与 B64 的各 checkpoint 对照 |
| analysis/conditional_changes.csv | 固定正确样本数、早晚都可估计的同一批题上的多样性变化 |
| analysis/strata.csv | 单解/多解，以及 2–5、6–20、>20 结构的分层结果 |
| analysis/membership.csv | 各阈值每题是否保留及三个 checkpoint 的 A 正确计数 |
| analysis/per_problem_metrics.csv | 题目级原始指标，便于追踪异常 |
| analysis/summary.md | 自动生成主结果摘要；不能替代人工论文讨论 |
| analysis/*.png | 主规则轨迹、阈值热图、复用效果、正确率与覆盖变化散点图 |

CSV 空单元格表示不可估计，不是零。

## 9. 指标和统计解释

对某题的 N 条回答，结构 s 出现 c_s 次，正确回答总数为 C：

\[
\widehat U_K=\sum_s\left[1-\frac{\binom{N-c_s}{K}}{\binom{N}{K}}\right],\quad
\widehat{pass@K}=1-\frac{\binom{N-C}{K}}{\binom{N}{K}}.
\]

不可行的组合数按零处理。没有观察到的结构对 U_K 贡献为零；计算绝对 U_K 不要求模型发现全部结构，归一化 U_K/|S_x| 则使用求解器的完整集合大小。

- `pass@1` 是 C/N。
- `observed_distinct` 是整个当前 bank 里实际看到的合法结构种数，样本预算必须注明。
- `coverage@32` 是固定 32 次尝试预计发现的结构数，同时反映正确率和正确结构分布。
- `conditional@j` 把分母换成 C，衡量固定 j 条正确回答中的结构覆盖；C<j 时为缺失。

对每题先计算晚期减早期的 U_32，再在题目之间等权平均。主要效应为：

\[
\Gamma(n,m)=\Delta_{I_{n,m}}-\Delta_{\Omega}.
\]

复用效应为同一 I 上 `(A64 的晚期-早期) - (B64 的晚期-早期)`，并额外报告每个 checkpoint 的 A64-B64，避免两个阶段的偏差相互抵消后被忽略。

Bootstrap 每次从完整题集有放回抽取相同数量题目，把该题所有 checkpoint、A/B 及保留标记一起带入。每次重新计算选中平均与完整平均的差异，保留二者相关性。空选中集合的重复不用于分位数，文件明确报告非空重复数。

这些区间条件于已经观察到的回答池，不能完整量化重新生成 A/B 的不确定性；不等同于证明总体模型分布中的效应。少于 20 道保留题按小样本解释。

同规模随机子集用于回答“这种差异是否只是随便选同样多题也常见”，输出的是当前题集上的描述性参考分布，不标为置信区间或自动显著性结论。主规则提前固定，其余阈值为探索性分析，当前不做多重比较校正。

## 10. 老师反馈对应的报告材料

| 反馈 | 对应产物 |
|---|---|
| 保留筛选和复用两个实验 | thresholds.csv + reuse.csv |
| 每个阈值报告保留题数和比例 | retained_count / retained_fraction |
| 比较正确率与多样性 | group_metrics.csv 的 pass@1、coverage、observed_distinct |
| 说明哪些结论只针对筛选题集 | full / retained / excluded 标签及 membership.csv |
| 复用与独立样本数量一致 | reuse.csv 的 responses_per_bank，默认均为 64 |
| 明确相同解法的定义并验例 | 本文第 6 节及表达式/穷举测试 |
| 更多正确答案可能带来更多结构 | pass@1 与覆盖并报，补充 conditional_changes.csv |

报告可以依次写：研究问题与筛选机制、协议和规范化定义、合成机制验证、真实模型主结果、复用实验、阈值与分层分析、局限。

如果 Gamma 接近零且区间足够窄，可以表述为“在本次题集和所测规则下，趋势对筛选较稳定”。区间很宽则应写证据不足，不把不显著直接当作没有影响。不要为了获得趋势翻转而选择阈值。

## 11. 常见问题

- **目录已存在**：只有 sample 支持续跑；其他阶段换一个新输出目录。
- **Incomplete response bank**：使用原采样命令补齐，先用 status 查看进度。
- **Config/problems/protocol changed**：恢复原文件和参数，或明确新建 run；不要手动修改 manifest 绕过检查。
- **数据配置与 manifest 不一致**：修改题数等数据设置后要重新 prepare。
- **GPU 内存不足**：在新的开发 run 中调小 batch_size；先保持同样的精度。
- **正确率异常低**：查看原始文本和 diagnostics，区分数学错误、标签解析与截断问题；仅在开发集上修正规则。
- **n=16,m=16 没有保留题**：这是有效结果，报告 NA；程序不自动放宽阈值。
- **模型和图表都没有生成**：确认运行的是 run_audit.py；run_finite.py 仅生成类别计数的合成实验。

## 12. 建议进度

| 日期 | 任务 |
|---|---|
| 10/20–21 | 阅读本文件、跑本地演示、检查判题例子 |
| 10/22 | Colab 三个 checkpoint 小批测速、检查开发回答 |
| 10/23 | 完成开发流程，冻结规模和配置 |
| 10/24–26 | 正式采样、按批保存并检查进度 |
| 10/27 | 评分、统计、图表和异常复核 |
| 10/28–29 | 完成报告并复核题集范围和结论 |
| 10/30 | 最终复现检查与提交 |

## 13. 外部实现参考

- [数据集](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)
- [模型与 checkpoints](https://huggingface.co/philschmid/qwen-2.5-3b-r1-countdown/tree/main)
- [原作者训练脚本](https://github.com/philschmid/deep-learning-pytorch-huggingface/blob/main/training/scripts/run_r1_grpo.py)
- [Datasets 加载文档](https://huggingface.co/docs/datasets/loading)
- [Transformers 生成参数](https://huggingface.co/docs/transformers/main_classes/text_generation)
- [Colab 资源说明](https://research.google.com/colaboratory/faq.html)
