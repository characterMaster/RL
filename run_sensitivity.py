"""Coverage-budget sensitivity and response-bank repartitioning for an audit run."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.analysis import apply_signed_rule, bootstrap_means, build_banks, interval, select_checkpoints
from src.coverage import hit_probability
from src.io_utils import read_json, write_csv, write_json
from src.scoring import load_scored


def rows(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def load_tables(folder):
    manifest = read_json(folder / "analysis_manifest.json")
    cfg = manifest["config"]
    names = [cp["name"] for cp in cfg["checkpoints"]]
    n, m = cfg["primary_rule"]
    members = [r for r in rows(folder / "membership.csv")
               if (int(r["selection_n"]), int(r["minimum_correct"])) == (n, m)]
    ids = [r["problem_id"] for r in members]
    keep = np.array([r["retained"] == "True" for r in members])
    metrics = rows(folder / "per_problem_metrics.csv")
    index = {(r["problem_id"], r["checkpoint"], r["bank"]): r for r in metrics}
    if len(set(ids)) != len(ids) or len(index) != len(metrics) or not ids:
        raise ValueError("Duplicate rows or missing membership")
    def matrix(bank, field, dtype=float):
        return np.array([[index[p, cp, bank][field] for cp in names] for p in ids], dtype=dtype)
    for bank, size in [("A", cfg["selection_pool_size"]), ("B", cfg["evaluation_pool_size"]),
                       ("B_reuse", cfg["reuse_pool_size"])]:
        if not np.all(matrix(bank, "response_count", int) == size):
            raise ValueError(f"Unexpected bank size in {bank}")
    if n != cfg["selection_pool_size"] or not np.array_equal(keep, (matrix("A", "correct_count", int) >= m).all(1)):
        raise ValueError("This analysis requires the primary rule to use all of A")
    return manifest, ids, keep, matrix


def budget_results(cfg, rule, matrix, keep):
    count = len(keep)
    indices = np.random.default_rng(cfg["seed"]).integers(count, size=(cfg["bootstrap_repetitions"], count))
    results = []
    for k in cfg["coverage_ks"]:
        values = matrix("B", f"coverage@{k}")
        delta = values[:, -1] - values[:, 0]
        selected = delta[keep].mean() if keep.any() else None
        samples = bootstrap_means(delta, keep, indices) - delta[indices].mean(1)
        lo, hi, valid = interval(samples)
        results.append(dict(rule=rule, K=k, full_n=count, retained_n=int(keep.sum()),
                            delta_full=delta.mean(), delta_retained=selected,
                            gamma=selected-delta.mean() if selected is not None else None,
                            ci_low=lo, ci_high=hi, nonempty_bootstrap=valid))
    return results


def sample_membership(correct, pool_size, n, m, repeats, seed):
    # Success counts are sufficient for selection under uniform sampling without replacement.
    rng = np.random.default_rng(seed)
    return (rng.hypergeometric(correct, pool_size-correct, n,
                               size=(repeats, *correct.shape)) >= m).all(axis=2)


def scored_repartitions(scored, manifest, ids, rule, repeats, seed):
    cfg = manifest["config"]
    source, records = scored
    if source["run_id"] != manifest["run_id"]:
        raise ValueError("Scored records and metric tables come from different runs")
    checkpoints = [cp["name"] for cp in cfg["checkpoints"]]
    _, records = select_checkpoints(source["config"], records, checkpoints)
    problems = source["problems"]
    if rule == "signed":
        problems, records = apply_signed_rule(problems, records)
    banks = build_banks(cfg, problems, records)
    n, m = cfg["primary_rule"]
    b_size = cfg["evaluation_pool_size"]
    lookup = hit_probability(np.arange(b_size + 1), b_size, cfg["primary_k"])
    keep = np.ones((repeats, len(ids)), dtype=bool)
    delta = np.zeros_like(keep, dtype=float)
    rng = np.random.default_rng(seed)
    for i, pid in enumerate(ids):
        for t, cp in enumerate(checkpoints):
            records = banks[pid, cp, "A"] + banks[pid, cp, "B"]
            # Permute row indices so AC and signed always use the very same split.
            order = rng.permuted(np.broadcast_to(np.arange(len(records)), (repeats, len(records))), axis=1)
            structures = sorted({r["structure"] for r in records if r["correct"]})
            codes = {s: j+1 for j,s in enumerate(structures)}
            labels = np.array([codes[r["structure"]] if r["correct"] else 0 for r in records])
            keep[:, i] &= (labels[order[:, :n]] != 0).sum(1) >= m
            if t in (0, len(checkpoints)-1):
                width = len(codes)+1
                evaluation = labels[order[:, n:]] + width*np.arange(repeats)[:, None]
                counts = np.bincount(evaluation.ravel(), minlength=repeats*width).reshape(repeats, width)
                u = lookup[counts[:, 1:]].sum(1)
                delta[:, i] += u if t else -u
    return keep, delta


def summarize_splits(out, label, ids, original, keep, delta):
    retained = keep.sum(1)
    union = (keep | original).sum(1)
    similarity = np.divide((keep & original).sum(1), union, where=union>0,
                           out=np.full(len(keep), np.nan))
    gamma = np.full(len(keep), np.nan)
    if delta is not None:
        selected_mean = np.divide((keep*delta).sum(1), retained, where=retained>0,
                                  out=np.full(len(keep), np.nan))
        gamma = selected_mean - delta.mean(axis=-1)
    def finite(value):
        return float(value) if np.isfinite(value) else None
    write_csv(out / f"{label}_splits.csv", [
        dict(split=i+1, retained=int(retained[i]), jaccard=finite(similarity[i]), gamma=finite(gamma[i]))
        for i in range(len(keep))])
    write_csv(out / f"{label}_membership.csv", [
        dict(problem_id=p, originally_retained=bool(original[i]), selection_frequency=keep[:, i].mean())
        for i,p in enumerate(ids)])
    report = {}
    for field, values in [("retained", retained), ("jaccard", similarity), ("gamma", gamma)]:
        valid = values[np.isfinite(values)]
        report[field] = dict(valid=len(valid), **(dict(zip(("p025","median","p975"),
                                        np.quantile(valid,[.025,.5,.975]).tolist())) if len(valid) else {}))
    return report


def plot_budget(out, budgets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7,4.4))
    for rule, color in [("ac", "#195783"), ("signed", "#a0441e")]:
        data = [r for r in budgets if r["rule"] == rule and r["gamma"] is not None]
        if not data:
            continue
        x = [r["K"] for r in data]
        ax.plot(x, [r["gamma"] for r in data], "o-", label=rule.upper(), color=color)
        ax.fill_between(x, [r["ci_low"] for r in data], [r["ci_high"] for r in data], color=color, alpha=.15)
    ax.axhline(0, color="0.4", linewidth=.8)
    ax.set(xticks=sorted({r["K"] for r in budgets}), xlabel="Responses per problem (K)",
           ylabel="Retained trend minus full trend (Γ)", title="Coverage gap by evaluation budget")
    if any(r["gamma"] is not None for r in budgets):
        ax.legend(title="Pointwise 95% intervals")
    else:
        ax.text(.5, .65, "No retained problems under the primary filter",
                ha="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(out / "budget_sensitivity.png", dpi=180)
    plt.close(fig)


def run(root, early, out, repeats, seed, scored_path):
    if repeats < 1 or out.exists():
        raise ValueError("Choose positive repetitions and a new output directory")
    scored = load_scored(scored_path) if scored_path else None
    budgets, metadata = [], {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "results"
        dest.mkdir()
        for rule in ("ac","signed"):
            folder = root / f"analysis-{early}-{rule}"
            manifest, ids, original, matrix = load_tables(folder)
            cfg = manifest["config"]
            n,m = cfg["primary_rule"]
            budgets.extend(budget_results(cfg, rule, matrix, original))
            a = matrix("A", "correct_count", int)
            b = matrix("B", "correct_count", int)
            prefix = matrix("B_reuse", "correct_count", int)
            size = n + cfg["evaluation_pool_size"]
            fixed_size = cfg["reuse_pool_size"]
            if cfg["primary_k"] > fixed_size or np.any(prefix > b):
                raise ValueError("Invalid evaluation prefix")
            if scored is None:
                keep = sample_membership(a+b, size, n, m, repeats, seed)
                delta = None
            else:
                keep, delta = scored_repartitions(scored, manifest, ids, rule, repeats, seed)
            report = summarize_splits(dest, f"{rule}_pooled", ids, original, keep, delta)
            fixed = matrix("B_reuse", f"coverage@{cfg['primary_k']}")
            holdout_keep = sample_membership(a+b-prefix, size-fixed_size, n, m, repeats, seed)
            holdout = summarize_splits(dest, f"{rule}_fixed_eval", ids, original, holdout_keep,
                                       fixed[:, -1]-fixed[:, 0])
            metadata[rule] = dict(source=folder.name, run_id=manifest["run_id"],
                                  checkpoints=[cp["name"] for cp in cfg["checkpoints"]],
                                  pooled=report, fixed_eval=holdout, primary_rule=[n,m],
                                  evaluation_size=size-n, fixed_evaluation_size=fixed_size,
                                  bootstrap_seed=cfg["seed"], bootstrap_reps=cfg["bootstrap_repetitions"])
        write_csv(dest / "budget_sensitivity.csv", budgets)
        write_json(dest / "summary.json", dict(seed=seed, repetitions=repeats, scored=bool(scored), analyses=metadata))
        plot_budget(dest, budgets)
        dest.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("results/eval-001"))
    parser.add_argument("--early", default="step150")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scored", type=Path, help="Scored directory from the same run for pooled Γ")
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    run(args.run, args.early, args.out, args.repetitions, args.seed, args.scored)
