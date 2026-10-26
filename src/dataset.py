"""Prepare immutable, semantically disjoint development/evaluation problems."""
from pathlib import Path
import numpy as np
from .expressions import RULE_VERSION
from .io_utils import (digest, environment, read_jsonl, semantic_key, validate_problems,
                       write_json, write_jsonl)
from .solver import enumerate_solutions


def select_problems(rows, excluded_keys, dev_size, eval_size, seed):
    """Sample unique solvable four-number problems after conservative exclusion.

    We randomize unique candidate keys BEFORE checking solvability, so selecting
    the first requested number of solvable keys does not prefer easy-to-enumerate
    problems. Only selected/scanned candidates need an exhaustive solver call.
    """
    if dev_size < 0 or eval_size < 1:
        raise ValueError("Require dev_size >= 0 and eval_size >= 1.")
    candidates = {}
    counts = {"raw_rows": 0, "four_number_rows": 0, "overlap_rows_removed": 0,
              "duplicate_rows_removed": 0, "solver_scanned": 0, "unsolvable_scanned": 0}
    for index, row in enumerate(rows):
        counts["raw_rows"] += 1
        key = semantic_key(row)
        if len(key[0]) != 4:
            continue
        counts["four_number_rows"] += 1
        if key in excluded_keys:
            counts["overlap_rows_removed"] += 1
            continue
        if key in candidates:
            counts["duplicate_rows_removed"] += 1
            continue
        candidates[key] = index
    keys = list(candidates)
    counts["unique_candidates"] = len(keys)
    order = np.random.default_rng(seed).permutation(len(keys))
    selected = []
    for position in order:
        nums, target = keys[int(position)]
        solutions = enumerate_solutions(list(nums), target)
        counts["solver_scanned"] += 1
        if not solutions:
            counts["unsolvable_scanned"] += 1
            continue
        selected.append({"problem_id": "p_" + digest([nums, target])[:16],
                         "nums": list(nums), "target": target,
                         "source_index": candidates[(nums, target)],
                         "split": "dev" if len(selected) < dev_size else "eval",
                         "rule_version": RULE_VERSION,
                         "solutions": [{"structure": sid, "expression": expr}
                                       for sid, expr in solutions.items()]})
        if len(selected) % 10 == 0:
            print(f"Enumerated {len(selected)}/{dev_size + eval_size} selected problems", flush=True)
        if len(selected) == dev_size + eval_size:
            break
    if len(selected) != dev_size + eval_size:
        raise ValueError(f"Only {len(selected)} solvable unique problems; need {dev_size + eval_size}.")
    validate_problems(selected)
    counts.update(dev_problems=dev_size, eval_problems=eval_size)
    return selected, counts


def prepare(config, output, local_source=None):
    """Download a small public dataset, or use an explicitly labeled local fixture."""
    out = Path(output)
    if out.exists():
        raise FileExistsError(f"Use a new dataset directory: {out}")
    data = config["data"]
    pool_size = data["training_pool_size"]
    if type(pool_size) is not int or pool_size < 0:
        raise ValueError("training_pool_size must be a nonnegative integer.")
    if local_source:
        rows = read_jsonl(local_source)
        order = np.random.default_rng(data["training_shuffle_seed"]).permutation(len(rows))
        candidate_indices = [int(i) for i in order[:pool_size]]
        source = {"kind": "local_fixture", "path": str(Path(local_source).resolve()),
                  "sha256": digest(rows), "held_out_claim": False}
    else:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        # Resolve a mutable 'main' once and record the immutable Hub revision.
        revision = HfApi().dataset_info(data["repo_id"], revision=data["revision"], timeout=30).sha
        rows = load_dataset(data["repo_id"], split="train", revision=revision)
        if "_source_index" in rows.column_names:
            raise ValueError("Unexpected reserved source column.")
        indexed = rows.add_column("_source_index", list(range(len(rows))))
        if pool_size > len(rows):
            raise ValueError("Training candidate pool is larger than the source dataset.")
        # This must happen on the ORIGINAL 3/4-number dataset, before any filtering.
        training = indexed.shuffle(seed=data["training_shuffle_seed"]).select(range(pool_size))
        candidate_indices = list(training["_source_index"])
        source = {"kind": "huggingface", "repo_id": data["repo_id"], "revision": revision,
                  "dataset_fingerprint": rows._fingerprint,
                  "held_out_claim": False,
                  "overlap_status": "published_candidate_pool_excluded; historical_training_not_proven"}
    if pool_size > len(rows):
        raise ValueError("Training candidate pool is larger than the source dataset.")
    excluded = {semantic_key(rows[i]) for i in candidate_indices}
    selected, counts = select_problems(rows, excluded, data["dev_size"], data["eval_size"], data["split_seed"])
    out.mkdir(parents=True)
    write_jsonl(out / "problems.jsonl", selected)
    write_json(out / "manifest.json", {
        "source": source, "settings": data, "counts": counts,
        "candidate_training_indices": candidate_indices,
        "excluded_semantic_key_count": len(excluded),
        "problem_sha256": digest(selected), "rule_version": RULE_VERSION,
        "environment": environment(),
        "note": "Exclusion is conservative; this manifest alone does not prove held-out generalization."})
    print(f"Prepared {len(selected)} problems in {out}")
    return selected
