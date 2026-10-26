"""Validate and freeze the analysis choices before expensive generation."""
from .io_utils import read_json


def load_config(path):
    config = read_json(path) if not isinstance(path, dict) else path
    validate_config(config)
    return config


def validate_config(c):
    def integer(value, minimum=1):
        return type(value) is int and value >= minimum

    for key in ("selection_pool_size", "evaluation_pool_size", "reuse_pool_size",
                "primary_k", "batch_size", "bootstrap_repetitions", "random_subset_repetitions"):
        if not integer(c[key]):
            raise ValueError(f"{key} must be a positive integer.")
    if not integer(c["seed"], 0):
        raise ValueError("seed must be a nonnegative integer.")
    a, b, reuse = c["selection_pool_size"], c["evaluation_pool_size"], c["reuse_pool_size"]
    if reuse != a or reuse > b:
        raise ValueError("Use the complete A pool and an equally sized prefix of B for reuse.")
    if c["primary_k"] > reuse:
        raise ValueError("Primary K must fit both equal-sized reuse banks.")
    for key, limit in (("selection_ns", a), ("coverage_ks", b), ("conditional_correct_ks", b)):
        values = c[key]
        if not values or len(values) != len(set(values)) or any(not integer(x) or x > limit for x in values):
            raise ValueError(f"Invalid {key}.")
    if c["primary_k"] not in c["coverage_ks"]:
        raise ValueError("primary_k must be in coverage_ks.")
    if not c["minimum_corrects"] or any(not integer(m) or m > min(c["selection_ns"]) for m in c["minimum_corrects"]):
        raise ValueError("Every threshold must fit every selection sample size.")
    if len(set(c["minimum_corrects"])) != len(c["minimum_corrects"]):
        raise ValueError("Duplicate thresholds.")
    if c["primary_rule"] not in [[n, m] for n in c["selection_ns"] for m in c["minimum_corrects"]]:
        raise ValueError("Primary rule must belong to the declared sweep.")
    checkpoints = c["checkpoints"]
    names = [p["name"] for p in checkpoints]
    if len(names) < 2 or len(names) != len(set(names)):
        raise ValueError("Need at least two unique checkpoints, ordered early to late.")
    import re
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names):
        raise ValueError("Checkpoint names must be safe path components.")
    if c["backend"] not in ("mock", "transformers"):
        raise ValueError("Unknown generation backend.")
    decoding = c["decoding"]
    if not integer(decoding["max_new_tokens"]) or not 0 < decoding["temperature"] or not 0 < decoding["top_p"] <= 1:
        raise ValueError("Invalid decoding settings.")
    if decoding["dtype"] not in ("float16", "bfloat16", "float32"):
        raise ValueError("Choose an explicit dtype shared by all checkpoints.")
