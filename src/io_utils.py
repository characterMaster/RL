"""Small, explicit on-disk formats used by all experiment stages."""
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Atomic replacement prevents a disconnected session leaving a partial bank."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def environment():
    versions = {}
    for name in ("numpy", "matplotlib", "datasets", "huggingface-hub", "torch", "transformers", "accelerate"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


def semantic_key(row):
    nums, target = row["nums"], row["target"]
    if not 1 <= len(nums) <= 4 or any(type(n) is not int or not 0 < n <= 1000000 for n in nums):
        raise ValueError("Invalid input numbers.")
    if type(target) is not int:
        raise ValueError("Target must be an integer.")
    return tuple(sorted(nums)), target


def validate_problems(rows):
    """Do not allow semantic duplicates to become independent evaluation units."""
    ids, keys = set(), set()
    for row in rows:
        key = semantic_key(row)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", row["problem_id"]):
            raise ValueError("Problem ID must be a safe path component.")
        if row["problem_id"] in ids or key in keys:
            raise ValueError("Duplicate problem ID or semantic key.")
        ids.add(row["problem_id"])
        keys.add(key)
        solutions = row.get("solutions", [])
        if not solutions or len({s["structure"] for s in solutions}) != len(solutions):
            raise ValueError("Each problem needs distinct, nonempty enumerated solutions.")
        if row.get("split") not in ("dev", "eval"):
            raise ValueError("Problem split must be dev or eval.")
    if not rows:
        raise ValueError("Empty problem set.")
    return rows
