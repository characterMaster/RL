"""Verify every response without discarding failures from the denominator."""
from collections import Counter
from pathlib import Path
from .expressions import RULE_VERSION, verify_response
from .io_utils import digest, read_json, read_jsonl, write_csv, write_json, write_jsonl
from .sampling import load_complete_run


def score_run(run_directory, output):
    out = Path(output)
    if out.exists():
        raise FileExistsError(f"Use a new scoring directory: {out}")
    manifest, records, timings = load_complete_run(run_directory)
    if manifest["rule_version"] != RULE_VERSION:
        raise ValueError("Canonicalization rules changed; use the original code or a separate run.")
    problems = {p["problem_id"]: p for p in manifest["problems"]}
    known = {key: {s["structure"] for s in problem["solutions"]} for key, problem in problems.items()}
    scored, diagnostic = [], Counter()
    for record in records:
        problem = problems[record["problem_id"]]
        result = verify_response(record["text"], problem["nums"], problem["target"], record["finish_reason"])
        if result["correct"] and result["structure"] not in known[record["problem_id"]]:
            raise ValueError("A valid response is missing from the enumerated solution space; investigate the solver.")
        scored.append({**record, **result})
        diagnostic[record["checkpoint"], record["pool"], result["reason"]] += 1
    out.mkdir(parents=True)
    write_jsonl(out / "responses.jsonl", scored)
    write_json(out / "manifest.json", {"sampling": manifest, "rule_version": RULE_VERSION,
               "raw_sha256": digest(records), "scored_sha256": digest(scored), "response_count": len(scored)})
    write_csv(out / "diagnostics.csv", [dict(checkpoint=cp, pool=pool, reason=reason, count=count)
               for (cp, pool, reason), count in sorted(diagnostic.items())])
    timing_rows = []
    for cp in manifest["config"]["checkpoints"]:
        items = [t for t in timings if t["checkpoint"] == cp["name"]]
        seconds = sum(t["seconds"] for t in items)
        responses = sum(t["responses"] for t in items)
        tokens = sum(t["tokens"] for t in items)
        timing_rows.append({"checkpoint": cp["name"], "seconds_excluding_model_load": seconds,
                            "responses": responses, "generated_tokens": tokens,
                            "responses_per_second": responses / seconds if seconds else None,
                            "tokens_per_second": tokens / seconds if seconds else None,
                            "data_origin": manifest["data_origin"]})
    write_csv(out / "throughput.csv", timing_rows)
    print(f"Scored {len(scored)} responses into {out}")
    return scored


def load_scored(directory):
    path = Path(directory)
    manifest = read_json(path / "manifest.json")
    rows = read_jsonl(path / "responses.jsonl")
    if digest(rows) != manifest["scored_sha256"] or len(rows) != manifest["response_count"]:
        raise ValueError("Scored data changed or is incomplete. Re-run the scoring stage.")
    if manifest["rule_version"] != RULE_VERSION:
        raise ValueError("Scored data uses a different canonicalization rule.")
    return manifest["sampling"], rows
