"""Paired problem-level audit; selection and evaluation remain separate.

All uncertainty intervals resample the ORIGINAL problem population with the same
indices for every checkpoint, pool, and subgroup. This retains dependence between
the selected mean and the full mean. The intervals condition on the observed
response banks; they do not repeat model generation or simulate a new A bank.
"""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .coverage import coverage, hit_probability
from .expressions import RULE_VERSION, SIGNED_RULE_VERSION, equivalence_examples, signed_structure_id
from .io_utils import environment, write_csv, write_json
from .scoring import load_scored


def bank_metrics(records, solution_count, ks, correct_ks):
    n = len(records)
    if n < 1 or solution_count < 1:
        raise ValueError("Metrics require a nonempty response bank and a solvable problem.")
    counts = list(Counter(r["structure"] for r in records if r["correct"]).values())
    correct = sum(counts)
    result = {"pass@1": correct / n, "observed_distinct": len(counts)}
    for k in ks:
        if k > n:
            continue
        u = float(coverage(counts, n, k))
        result.update({f"coverage@{k}": u, f"normalized_coverage@{k}": u / solution_count,
                       f"pass@{k}": float(hit_probability(correct, n, k))})
    for k in correct_ks:
        # N is the number of CORRECT responses only for this conditional metric.
        result[f"conditional@{k}"] = float(coverage(counts, correct, k)) if correct >= k else None
    return result


def mean_or_none(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else None


def bootstrap_means(values, mask, indices):
    """Selected denominators vary with each bootstrap draw; empty ones stay NaN."""
    values, mask = np.asarray(values, float), np.asarray(mask, bool)
    valid = mask & np.isfinite(values)
    sampled_valid = valid[indices]
    denominator = sampled_valid.sum(axis=1)
    numerator = np.where(sampled_valid, np.nan_to_num(values[indices]), 0.).sum(axis=1)
    return np.divide(numerator, denominator, out=np.full(len(indices), np.nan), where=denominator > 0)


def interval(values):
    valid = np.asarray(values)[np.isfinite(values)]
    if not len(valid):
        return None, None, 0
    low, high = np.quantile(valid, [.025, .975])
    return float(low), float(high), len(valid)


def build_banks(config, problems, records):
    banks = defaultdict(list)
    known = {p["problem_id"]: {s["structure"] for s in p["solutions"]} for p in problems}
    names = {c["name"] for c in config["checkpoints"]}
    for record in records:
        key = record["problem_id"], record["checkpoint"], record["pool"]
        if key[0] not in known or key[1] not in names or key[2] not in ("A", "B"):
            raise ValueError("Unexpected problem/checkpoint/pool in scored records.")
        if type(record["correct"]) is not bool or (record["correct"] and record["structure"] not in known[key[0]]):
            raise ValueError("Invalid scored structure.")
        banks[key].append(record)
    for problem in problems:
        for name in names:
            for pool, size in (("A", config["selection_pool_size"]), ("B", config["evaluation_pool_size"])):
                key = problem["problem_id"], name, pool
                bank = sorted(banks[key], key=lambda r: r["sample_index"])
                if [r["sample_index"] for r in bank] != list(range(size)):
                    raise ValueError(f"Missing or duplicate responses in {key}; expected {size}.")
                banks[key] = bank
    return banks


def analyze_records(config, problems, records):
    """Pure numerical core, shared by the CLI and offline end-to-end tests."""
    banks = build_banks(config, problems, records)
    names = [c["name"] for c in config["checkpoints"]]
    count, times = len(problems), len(names)
    k = config["primary_k"]
    reuse_n = config["reuse_pool_size"]
    metric_names = list(bank_metrics(banks[problems[0]["problem_id"], names[0], "B"],
                                   len(problems[0]["solutions"]), config["coverage_ks"],
                                   config["conditional_correct_ks"]))
    values = {name: np.full((count, times), np.nan) for name in metric_names}
    reuse_a, reuse_b = np.empty((count, times)), np.empty((count, times))
    a_success = np.zeros((count, times, config["selection_pool_size"]), dtype=int)
    per_problem = []
    for i, problem in enumerate(problems):
        solution_count = len(problem["solutions"])
        for t, name in enumerate(names):
            a = banks[problem["problem_id"], name, "A"]
            b = banks[problem["problem_id"], name, "B"]
            a_success[i, t] = [r["correct"] for r in a]
            for label, bank in (("A", a), ("B", b), ("B_reuse", b[:reuse_n])):
                metrics = bank_metrics(bank, solution_count, config["coverage_ks"], config["conditional_correct_ks"])
                # Use a fixed column set even when a secondary K does not fit A.
                row = {"problem_id": problem["problem_id"], "checkpoint": name, "bank": label,
                       "response_count": len(bank), "correct_count": sum(r["correct"] for r in bank),
                       "solution_count": solution_count, **{m: metrics.get(m) for m in metric_names}}
                per_problem.append(row)
                if label == "B":
                    for metric, value in metrics.items():
                        values[metric][i, t] = np.nan if value is None else value
                elif label == "A":
                    reuse_a[i, t] = metrics[f"coverage@{k}"]
                else:
                    reuse_b[i, t] = metrics[f"coverage@{k}"]
    coverage_b = values[f"coverage@{k}"]
    delta = coverage_b[:, -1] - coverage_b[:, 0]
    delta_pass = values["pass@1"][:, -1] - values["pass@1"][:, 0]
    reuse_by_checkpoint = reuse_a - reuse_b
    reuse_delta = reuse_by_checkpoint[:, -1] - reuse_by_checkpoint[:, 0]
    rng = np.random.default_rng(config["seed"])
    indices = rng.integers(0, count, size=(config["bootstrap_repetitions"], count))
    full_mask = np.ones(count, dtype=bool)
    full_bootstrap = bootstrap_means(delta, full_mask, indices)
    summaries, thresholds, reuse_rows, conditional_rows, stratum_rows, membership = [], [], [], [], [], []
    masks = {}
    sizes = np.array([len(p["solutions"]) for p in problems])
    strata = {"single": sizes == 1, "multiple": sizes > 1,
              "size_2_to_5": (sizes >= 2) & (sizes <= 5),
              "size_6_to_20": (sizes >= 6) & (sizes <= 20), "size_over_20": sizes > 20}
    for n in config["selection_ns"]:
        correct_a = a_success[:, :, :n].sum(axis=2)
        for m in config["minimum_corrects"]:
            keep = (correct_a >= m).all(axis=1)
            masks[n, m] = keep
            retained = int(keep.sum())
            gamma = float(delta[keep].mean() - delta.mean()) if retained else None
            selected_bootstrap = bootstrap_means(delta, keep, indices)
            gamma_low, gamma_high, nonempty = interval(selected_bootstrap - full_bootstrap)
            reuse_low, reuse_high, reuse_nonempty = interval(bootstrap_means(reuse_delta, keep, indices))
            if retained:
                random_gaps = [delta[rng.choice(count, retained, replace=False)].mean() - delta.mean()
                               for _ in range(config["random_subset_repetitions"])]
                random_low, random_high = [float(v) for v in np.quantile(random_gaps, [.025, .975])]
            else:
                random_low = random_high = None
            thresholds.append({"selection_n": n, "minimum_correct": m,
                "primary": [n, m] == config["primary_rule"], "retained_count": retained,
                "excluded_count": count - retained, "retained_fraction": retained / count,
                "small_sample": retained < 20, "delta_full": float(delta.mean()),
                "delta_retained": mean_or_none(delta[keep]), "delta_excluded": mean_or_none(delta[~keep]),
                "gamma": gamma, "gamma_ci_low": gamma_low, "gamma_ci_high": gamma_high,
                "bootstrap_nonempty": nonempty, "reuse_delta": mean_or_none(reuse_delta[keep]),
                "reuse_ci_low": reuse_low, "reuse_ci_high": reuse_high,
                "reuse_bootstrap_nonempty": reuse_nonempty,
                "pass1_delta_full": float(delta_pass.mean()), "pass1_delta_retained": mean_or_none(delta_pass[keep]),
                "pass1_delta_excluded": mean_or_none(delta_pass[~keep]),
                "random_subset_reference_low": random_low, "random_subset_reference_high": random_high})
            for i, problem in enumerate(problems):
                membership.append({"selection_n": n, "minimum_correct": m, "problem_id": problem["problem_id"],
                                   "retained": bool(keep[i]),
                                   **{f"correct_A_{name}": int(correct_a[i, t]) for t, name in enumerate(names)}})
            for group, mask in (("full", full_mask), ("retained", keep), ("excluded", ~keep)):
                for t, name in enumerate(names):
                    for metric, matrix in values.items():
                        subset = matrix[mask, t]
                        summaries.append({"selection_n": n, "minimum_correct": m, "group": group,
                            "checkpoint": name, "metric": metric, "mean": mean_or_none(subset),
                            "n_problems": int(mask.sum()), "n_eligible": int(np.isfinite(subset).sum()),
                            "retained_fraction": retained / count})
                # Conditional changes require the SAME eligible problems at both endpoints.
                for j in config["conditional_correct_ks"]:
                    matrix = values[f"conditional@{j}"]
                    eligible = mask & np.isfinite(matrix[:, 0]) & np.isfinite(matrix[:, -1])
                    conditional_rows.append({"selection_n": n, "minimum_correct": m, "group": group,
                        "correct_sample_budget": j, "n_problems": int(mask.sum()),
                        "paired_eligible": int(eligible.sum()),
                        "early_mean_paired": mean_or_none(matrix[eligible, 0]),
                        "late_mean_paired": mean_or_none(matrix[eligible, -1]),
                        "delta_paired": mean_or_none(matrix[eligible, -1] - matrix[eligible, 0])})
            for t, name in enumerate(names):
                lo, hi, reps = interval(bootstrap_means(reuse_by_checkpoint[:, t], keep, indices))
                reuse_rows.append({"selection_n": n, "minimum_correct": m, "checkpoint": name,
                    "retained_count": retained, "responses_per_bank": reuse_n, "coverage_k": k,
                    "A_mean": mean_or_none(reuse_a[keep, t]), "B_independent_mean": mean_or_none(reuse_b[keep, t]),
                    "A_minus_B": mean_or_none(reuse_by_checkpoint[keep, t]),
                    "ci_low": lo, "ci_high": hi, "bootstrap_nonempty": reps})
            for label, stratum in strata.items():
                selected = stratum & keep
                full_delta, selected_delta = mean_or_none(delta[stratum]), mean_or_none(delta[selected])
                stratum_rows.append({"selection_n": n, "minimum_correct": m, "stratum": label,
                    "full_count": int(stratum.sum()), "retained_count": int(selected.sum()),
                    "delta_full_stratum": full_delta, "delta_retained_stratum": selected_delta,
                    "gamma_within_stratum": selected_delta - full_delta if selected_delta is not None else None})
    return {"thresholds": thresholds, "group_metrics": summaries, "reuse": reuse_rows,
            "conditional_changes": conditional_rows, "strata": stratum_rows,
            "membership": membership, "per_problem_metrics": per_problem,
            "masks": masks, "coverage_b": coverage_b, "delta": delta, "delta_pass": delta_pass}


def save_plots(output, config, result, origin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(output)
    names = [cp["name"] for cp in config["checkpoints"]]
    primary = tuple(config["primary_rule"])
    keep = result["masks"][primary]
    k = config["primary_k"]
    prefix = "SYNTHETIC DEMO\n" if origin == "synthetic_mock" else ""
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, mask in (("Full", np.ones(len(keep), bool)), ("Retained", keep), ("Excluded", ~keep)):
        if mask.any():
            ax.plot(names, result["coverage_b"][mask].mean(0), marker="o", label=f"{label} (n={mask.sum()})")
    ax.set(ylabel=f"Mean correct-structure coverage at K={k}", xlabel="Checkpoint",
           title=f"{prefix}Independent B pool; selection {primary}")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "coverage_trajectories.png", dpi=160); plt.close(fig)
    ns, ms = config["selection_ns"], config["minimum_corrects"]
    matrix = np.full((len(ns), len(ms)), np.nan)
    annotations = {}
    for row in result["thresholds"]:
        i, j = ns.index(row["selection_n"]), ms.index(row["minimum_correct"])
        matrix[i, j] = np.nan if row["gamma"] is None else row["gamma"]
        annotations[i, j] = f"n={row['retained_count']}\n" + (f"{row['gamma']:.3f}" if row["gamma"] is not None else "NA")
    fig, ax = plt.subplots(figsize=(7, 4))
    finite = matrix[np.isfinite(matrix)]
    limit = max(float(np.abs(finite).max()), .01) if len(finite) else 1.
    shown = ax.imshow(np.ma.masked_invalid(matrix), cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), label in annotations.items():
        ax.text(j, i, label, ha="center", va="center", fontsize=9)
    ax.set(xticks=range(len(ms)), xticklabels=ms, yticks=range(len(ns)), yticklabels=ns,
           xlabel="Minimum correct m", ylabel="Selection count n", title=prefix + "Selected-minus-full coverage change")
    fig.colorbar(shown, ax=ax, label="Gamma"); fig.tight_layout()
    fig.savefig(out / "threshold_sweep.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for t, name in enumerate(names):
        row = next(r for r in result["reuse"] if (r["selection_n"], r["minimum_correct"]) == primary and r["checkpoint"] == name)
        if row["A_minus_B"] is not None:
            ax.plot(t, row["A_minus_B"], "o", color="#287b9c")
            ax.vlines(t, row["ci_low"], row["ci_high"], color="#287b9c")
    if not keep.any():
        ax.text(.5, .5, "No retained problems: not estimable", transform=ax.transAxes, ha="center")
    ax.axhline(0, color="gray", linewidth=.8)
    ax.set(xticks=range(len(names)), xticklabels=names, ylabel=f"Coverage@{k}: reused A minus independent B",
           title=f"{prefix}Equal banks: {config['reuse_pool_size']} responses; 95% bootstrap intervals")
    fig.tight_layout(); fig.savefig(out / "reuse_effect.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, mask in (("Retained", keep), ("Excluded", ~keep)):
        if mask.any():
            ax.scatter(result["delta_pass"][mask], result["delta"][mask], label=label, alpha=.75)
    ax.axhline(0, color="gray", linewidth=.8); ax.axvline(0, color="gray", linewidth=.8)
    ax.set(xlabel="Late minus early pass@1", ylabel=f"Late minus early coverage@{k}",
           title=prefix + "Success and coverage changes by problem")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "success_vs_coverage.png", dpi=160); plt.close(fig)


def select_checkpoints(config, records, names):
    """Restrict a run to a sampled subset of checkpoints, keeping early-to-late order."""
    known = [c["name"] for c in config["checkpoints"]]
    if len(names) < 2 or len(set(names)) != len(names) or not set(names) <= set(known):
        raise ValueError(f"Choose at least two distinct sampled checkpoints from {known}.")
    chosen = [c for c in config["checkpoints"] if c["name"] in names]
    if [c["name"] for c in chosen] != list(names):
        raise ValueError(f"List checkpoints early to late, as sampled: {known}.")
    return dict(config, checkpoints=chosen), [r for r in records if r["checkpoint"] in names]


def apply_signed_rule(problems, records):
    """Relabel solutions and responses with the coarser signed rule (sensitivity analysis)."""
    relabeled = []
    for problem in problems:
        solutions = {}
        for solution in problem["solutions"]:
            solutions.setdefault(signed_structure_id(solution["structure"]), solution["expression"])
        relabeled.append(dict(problem, solutions=[{"structure": s, "expression": e}
                                                  for s, e in sorted(solutions.items())]))
    return relabeled, [dict(r, structure=signed_structure_id(r["structure"])) if r["correct"] else r
                       for r in records]


def threshold_table(result, names, k, total):
    """Per-rule retained count with success and diversity for full vs retained problems."""
    means = {(r["selection_n"], r["minimum_correct"], r["group"], r["checkpoint"], r["metric"]): r["mean"]
             for r in result["group_metrics"]}
    def fmt(value):
        return "NA" if value is None else f"{value:.3f}"
    lines = [f"| n | m | 保留题数 | pass@1 全体 | pass@1 保留 | Û{k} 全体 | Û{k} 保留 | Γ [95% CI] |",
             "|---:|---:|---:|---|---|---|---|---|"]
    for row in result["thresholds"]:
        n, m = row["selection_n"], row["minimum_correct"]
        def trend(group, metric):
            return f"{fmt(means[n, m, group, names[0], metric])} → {fmt(means[n, m, group, names[-1], metric])}"
        star = " ★" if row["primary"] else ""
        lines.append(f"| {n} | {m}{star} | {row['retained_count']}/{total} | {trend('full', 'pass@1')} | "
                     f"{trend('retained', 'pass@1')} | {trend('full', f'coverage@{k}')} | "
                     f"{trend('retained', f'coverage@{k}')} | {fmt(row['gamma'])} "
                     f"[{fmt(row['gamma_ci_low'])}, {fmt(row['gamma_ci_high'])}] |")
    return lines


def primary_group_table(result, primary, names, k, correct_ks):
    """Success next to diversity, per checkpoint and group, under the primary rule."""
    rows = {(r["group"], r["checkpoint"], r["metric"]): r for r in result["group_metrics"]
            if [r["selection_n"], r["minimum_correct"]] == primary}
    def cell(group, name, metric, eligible=False):
        row = rows[group, name, metric]
        value = "NA" if row["mean"] is None else f"{row['mean']:.3f}"
        return f"{value} ({row['n_eligible']}/{row['n_problems']})" if eligible else value
    j = max(correct_ks)
    lines = [f"| 组 | checkpoint | pass@1 | pass@{k} | Û{k} | Û{k}/\\|S\\| | 固定 {j} 个正确回答时的结构数（可估计题数） |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for group, label in (("full", "全体"), ("retained", "保留"), ("excluded", "排除")):
        for name in names:
            lines.append(f"| {label} | {name} | {cell(group, name, 'pass@1')} | {cell(group, name, f'pass@{k}')} | "
                         f"{cell(group, name, f'coverage@{k}')} | {cell(group, name, f'normalized_coverage@{k}')} | "
                         f"{cell(group, name, f'conditional@{j}', True)} |")
    return lines


def analyze(scored_directory, output, plots=True, checkpoints=None, equivalence="ac"):
    out = Path(output)
    if out.exists():
        raise FileExistsError(f"Use a new analysis directory: {out}")
    manifest, records = load_scored(scored_directory)
    manifest = dict(manifest)
    if checkpoints:
        manifest["config"], records = select_checkpoints(manifest["config"], records, checkpoints)
    if equivalence == "signed":
        manifest["problems"], records = apply_signed_rule(manifest["problems"], records)
    elif equivalence != "ac":
        raise ValueError("equivalence must be 'ac' or 'signed'.")
    rule = SIGNED_RULE_VERSION if equivalence == "signed" else RULE_VERSION
    result = analyze_records(manifest["config"], manifest["problems"], records)
    out.mkdir(parents=True)
    for name in ("thresholds", "group_metrics", "reuse", "conditional_changes", "strata", "membership", "per_problem_metrics"):
        write_csv(out / f"{name}.csv", result[name])
    examples = equivalence_examples()
    write_csv(out / "equivalence_examples.csv", examples)
    write_json(out / "analysis_manifest.json", {"run_id": manifest["run_id"], "data_origin": manifest["data_origin"],
        "config": manifest["config"], "equivalence_rule": rule, "environment": environment(),
        "uncertainty": "Paired problem bootstrap, conditional on observed A/B banks; percentile 95% intervals.",
        "random_subsets": "Same-size reference distribution on this fixed dataset; not a confidence interval.",
        "empty_sets": "Missing estimates, never zero. Bootstrap nonempty counts are reported."})
    primary = next(row for row in result["thresholds"] if row["primary"])
    def fmt(value):
        return "NA" if value is None else f"{value:.4f}"
    banner = "**模拟演示数据：不能作为真实模型的实验结论。**" if manifest["data_origin"] == "synthetic_mock" else "真实模型采样结果；结论限于本次题集、checkpoint 和采样协议。"
    lines = ["# 自动生成的实验摘要", "", banner, "",
             "Checkpoint（早到晚）：" + " → ".join(c["name"] for c in manifest["config"]["checkpoints"]), "",
             f"主规则：n={primary['selection_n']}，m={primary['minimum_correct']}；保留 {primary['retained_count']}/{len(manifest['problems'])} 道题。", "",
             "| 指标 | 数值 |", "|---|---:|",
             f"| 全体题集覆盖度早晚变化 | {fmt(primary['delta_full'])} |",
             f"| 保留题集覆盖度早晚变化 | {fmt(primary['delta_retained'])} |",
             f"| Gamma：保留减全体 | {fmt(primary['gamma'])} |",
             f"| Gamma 95% CI | [{fmt(primary['gamma_ci_low'])}, {fmt(primary['gamma_ci_high'])}] |",
             f"| 复用导致的早晚变化差异 | {fmt(primary['reuse_delta'])} |", "",
             "少于 20 道保留题时按小样本分析解释；空集合为 NA。", "",
             "请同时阅读 group_metrics.csv 中的 pass@1 和 coverage 指标；conditional_changes.csv 只在早晚都可估计的同一批题上比较。", "",
             "Bootstrap 以题目为单位，保留跨 checkpoint 和 A/B 的配对；区间不包含重新生成回答池的额外随机性。", "",
             "同规模随机子集区间是描述性参考分布。次要阈值扫描为探索性分析，未做多重比较校正。", ""]
    names = [c["name"] for c in manifest["config"]["checkpoints"]]
    k = manifest["config"]["primary_k"]
    lines += ["## 适用范围", "",
              "“全体”指固定的评估题集 Ω；“保留”只描述通过该筛选规则的题，“排除”是其余的题。"
              "保留集上的数字和趋势只适用于保留下来的题，不能推广为全部评估题的结论；"
              "两者之差 Γ 才是筛选对趋势的影响。", "",
              f"## 每个筛选规则：保留题数、正确率与结构覆盖度（{names[0]} → {names[-1]}，B 池）", "",
              *threshold_table(result, names, k, len(manifest["problems"])), "",
              "★ 为主规则。pass@1 是正确率；Û 是固定 K 次抽样中预期得到的不同正确结构数，答错的回答也留在分母里，"
              "所以 Û 同时反映正确率和多样性。", "",
              "## 主规则下：正确率与多样性并列", "",
              *primary_group_table(result, manifest["config"]["primary_rule"], names, k,
                                   manifest["config"]["conditional_correct_ks"]), "",
              "最后一列只在正确回答足够多的题上可估计，括号内为可估计题数/该组题数。它固定了正确回答的数量，"
              "因此能把“更多结构”和“答对次数更多”分开；Û 和 pass@k 的增长则可能部分来自正确率提高。", "",
              f"## “同一解法”的判定规则：{rule}", "",
              ("只合并加法、乘法的交换律和结合律；减法、除法保持顺序和分组；不把表达式化简为数值。"
               if rule == RULE_VERSION else
               "敏感性规则：在 AC 规则基础上，把相邻的加减合并为带正负号的和、相邻的乘除合并为分子/分母；"
               "不同运算族之间的分组（例如分配律）仍视为不同结构。"), "",
              f"| 表达式 1 | 表达式 2 | 变化 | {RULE_VERSION} | {SIGNED_RULE_VERSION} |", "|---|---|---|---|---|",
              *[f"| `{e['expression_1']}` | `{e['expression_2']}` | {e['what_changes']} | "
                f"{e[RULE_VERSION]} | {e[SIGNED_RULE_VERSION]} |" for e in examples], ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    if plots:
        save_plots(out, manifest["config"], result, manifest["data_origin"])
    print(f"Analysis saved to {out}; retained={primary['retained_count']}, Gamma={primary['gamma']}")
    return result
