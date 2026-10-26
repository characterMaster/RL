# 本地验证记录

验证日期：2026-10-20。当前结论：基础代码与 CPU 工作流已验证；完整 3B checkpoint CUDA 推理尚待在 Colab 上试跑。

## 自动化测试

执行：

```bash
python -m unittest discover -s tests -v
```

结果：**43 个测试全部通过**。原始日志保存在 [test-results.txt](test-results.txt)，软件版本保存在 [environment-local.json](environment-local.json)。

测试覆盖：

- 原有覆盖度无偏性枚举、边界情况、随机分母及全体/子集恒等式。
- 加法/乘法交换与结合、相同数值但不同结构、减除顺序、精确分数和重复数字。
- 错误用数、多个/缺失 answer 标签、截断、换行、不支持的语法、除零。
- 用独立的“四叶排列 × 五种括号结构 × 三个运算符”穷举器，与动态规划求解器的完整解集对照，包含重复数字。
- 语义重叠排除、去重、开发/评估不相交及固定种子可复现划分。
- 等量复用池、n<K 的合法主评估配置、无效阈值拒绝。
- 可手算的正确率、覆盖度、条件覆盖度、筛选差异及复用差异。
- 全保留时 Gamma 和区间恰为零；空保留集合为缺失；配对条件指标使用同一批可估计题。
- 重复或缺失回答拒绝进入统计。
- 中断续跑与一次完成得到完全相同的 mock 回答；完成后再次执行不会加载后端。
- checkpoint 分开执行、配置变更保护、批次和评分文件完整性检查。
- 开发题限制、部分运行进度、不同池/批次的随机种子隔离。
- Transformers 适配器的 EOS、padding、长度截断和解码参数传递，使用本地替身，不加载权重。

## 真实公开数据准备

成功下载原始公开题库，固定 revision 为 `408f70d177020686d34a56bba5952feb45aaaee4`。

已重建并排除 50,000 行候选训练池的语义键，生成 30 道开发题和 120 道评估题。150 道题的所有 1,827 个已保存代表表达式均重新通过精确判题，并与其规范化结构 ID 一致。

详细计数和排除记录保存在 `data/countdown-v1/manifest.json`；该文件和 `problems.jsonl` 的内容哈希已经核对。

这项检查不证明历史模型训练来源完全重建，数据清单仍将 held-out 声明标为 false。

## 离线端到端演示

执行：

```bash
python run_audit.py demo --out results/demo-local
```

实际完成：

- 8 道人工题，其中 2 道开发题、6 道演示评估题。
- 3 个虚拟 checkpoint，每题 A8+B16，共 **432 条模拟回答**、108 个原子批次。
- 完整评分、失败原因统计、6 组阈值分析、配对 bootstrap、条件多样性、解空间分层和随机子集参考。
- 生成七张 CSV 表、自动摘要及四张 PNG 图。
- 主规则 n=8,m=2 保留 4/6 题；Gamma 约 0.1984。**此数值只验证演示流程，不是任何语言模型的实证结果。**

完整原始演示在本地 `results/demo-local/`，压缩包中附带其 analysis 子目录。图表已经检查，标题明确标注 SYNTHETIC DEMO。

原有 `run_finite.py` 也已完整运行，输出在本地 `results/finite-verified/`，包括此前缺少依赖而未能生成的 PNG 图。

## 模型仓库和 notebook

- 已查询模型仓库元数据，确认 checkpoint-25、checkpoint-200、checkpoint-400 各自存在配置、tokenizer、权重索引与两个 safetensors 分片。
- 文件清单和模型 revision 保存于 [checkpoint_inventory.json](checkpoint_inventory.json)。未下载这三个 checkpoint 的模型权重。
- Colab notebook 的 9 个代码单元格均通过 Python 编译检查。其安装、Drive 挂载及 GPU 单元格需在用户的 Colab runtime 执行；本地没有伪称运行过这些步骤。

## 后续 GPU 验收

1. 三个 checkpoint 各运行少量开发回答，核对输出标签、截断率、显存和实际速度。
2. 补齐少量开发题 A/B 池，执行 score 和 analyze。
3. 冻结 prompt、精度、batch_size、软件版本、题集和指标后，再执行正式 120 道题采样。
4. 根据实际 GPU 时长决定是否采用预先声明的缩小题集方案。

在完成以上步骤前，不把本地通过测试等同于已经完成正式模型实验。
