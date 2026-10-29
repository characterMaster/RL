"""Resumable generation with separate preassigned selection/evaluation banks.

One atomic JSON file is committed per generation batch. A crash can lose at most
the currently uncommitted batch; completed batches are validated and skipped.
The batch size is part of the frozen protocol because it changes the RNG stream.
"""
from pathlib import Path
import hashlib
import time
import numpy as np
from .expressions import RULE_VERSION
from .io_utils import digest, environment, read_json, validate_problems, write_json
from .protocol import validate_config

PROMPT_VERSION = "philschmid-r1-countdown-v1"
SAMPLER_VERSION = "atomic-banks-v1"


def batch_seed(base_seed, checkpoint, problem_id, pool, start):
    return int(digest([base_seed, checkpoint, problem_id, pool, start])[:15], 16)


def prompt_messages(problem):
    """The checkpoints' GRPO training prompt, verbatim, including the think prefill.

    Source: generate_r1_prompt() in philschmid/deep-learning-pytorch-huggingface
    training/scripts/run_r1_grpo.py, also shown in the model card.
    """
    return [
        {"role": "system", "content": "You are a helpful assistant. You first thinks about the reasoning process in the mind and then provides the user with the answer."},
        {"role": "user", "content": (
            f"Using the numbers {problem['nums']}, create an equation that equals {problem['target']}. "
            "You can use basic arithmetic operations (+, -, *, /) one or multiple times but each number can only be used once. "
            "Show your work in <think> </think> tags. And return the final equation in <answer> </answer> tags, "
            "for example <answer> (1 + 2) / 3 </answer>. Think step by step inside <think> tags.")},
        {"role": "assistant", "content": "Let me solve this step by step.\n<think>"},
    ]


def tasks_for(config, problems, names=None):
    for checkpoint in config["checkpoints"]:
        name = checkpoint["name"]
        if names is not None and name not in names:
            continue
        for problem in problems:
            for pool, size in (("A", config["selection_pool_size"]), ("B", config["evaluation_pool_size"])):
                for start in range(0, size, config["batch_size"]):
                    count = min(config["batch_size"], size - start)
                    relative = Path("batches") / name / problem["problem_id"] / f"{pool}-{start:05d}.json"
                    yield checkpoint, problem, pool, start, count, relative


class MockBackend:
    """Offline plumbing test ONLY. These responses are not language-model data."""
    def __init__(self, checkpoint, config):
        self.index = [x["name"] for x in config["checkpoints"]].index(checkpoint["name"])

    def generate(self, problem, count, seed):
        rng = np.random.default_rng(seed)
        # Different problem profiles make the offline charts exercise selection.
        profile = int(problem["problem_id"][-2:], 16) % 3
        probabilities = ([.70, .75, .80], [.08, .35, .65], [.65, .35, .12])[profile]
        probability = probabilities[min(self.index, 2)]
        solutions = problem["solutions"]
        answers = []
        for _ in range(count):
            if rng.random() < probability:
                position = 0 if self.index > 0 and rng.random() < .7 else int(rng.integers(len(solutions)))
                text = f"</think><answer>{solutions[position]['expression']}</answer>"
                reason = "eos"
            else:
                text, reason = [("</think><answer>1+1</answer>", "eos"),
                                ("I have not found an answer.", "eos"),
                                ("Still calculating...", "length")][int(rng.integers(3))]
            answers.append({"text": text, "generated_tokens": len(text.split()), "finish_reason": reason})
        return answers

    def close(self):
        pass


class TransformersBackend:
    """Load one checkpoint at a time; no training dependencies or optimizer states."""
    def __init__(self, checkpoint, config):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.decoding = torch, config["decoding"]
        if not torch.cuda.is_available():
            raise RuntimeError("Real generation requires a CUDA runtime; use Colab GPU or --backend mock via the smoke config.")
        kwargs = {"revision": checkpoint["revision"], "subfolder": checkpoint["subfolder"],
                  "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint["repo_id"], **kwargs)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint["repo_id"], **kwargs, use_safetensors=True,
            torch_dtype=getattr(torch, self.decoding["dtype"]), device_map="auto")
        self.model.eval()

    def generate(self, problem, count, seed):
        torch, tokenizer = self.torch, self.tokenizer
        prompt = tokenizer.apply_chat_template(prompt_messages(problem), tokenize=False, continue_final_message=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=True, num_beams=1, num_return_sequences=count,
                temperature=self.decoding["temperature"], top_p=self.decoding["top_p"],
                top_k=0, repetition_penalty=1.0, max_new_tokens=self.decoding["max_new_tokens"],
                pad_token_id=tokenizer.pad_token_id, eos_token_id=eos, use_cache=True)
        answers = []
        for sequence in output[:, inputs["input_ids"].shape[1]:].tolist():
            stop = next((i for i, token in enumerate(sequence) if token in eos_ids), None)
            tokens = sequence if stop is None else sequence[:stop + 1]
            answers.append({"text": tokenizer.decode(tokens, skip_special_tokens=True),
                            "generated_tokens": len(tokens),
                            "finish_reason": "length" if stop is None else "eos"})
        return answers

    def close(self):
        del self.model
        self.torch.cuda.empty_cache()


def resolve_checkpoints(config):
    if config["backend"] == "mock":
        return [dict(checkpoint, revision="offline-mock") for checkpoint in config["checkpoints"]]
    from huggingface_hub import HfApi
    api, cache, checkpoints = HfApi(), {}, []
    for checkpoint in config["checkpoints"]:
        key = checkpoint["repo_id"], checkpoint["revision"]
        if key not in cache:
            cache[key] = api.model_info(key[0], revision=key[1], timeout=30).sha
        checkpoints.append(dict(checkpoint, revision=cache[key]))
    return checkpoints


def validate_batch(batch, run_id, checkpoint, problem, pool, start, count, seed):
    if batch.get("run_id") != run_id:
        raise ValueError("Batch belongs to another run.")
    if batch.get("prompt_sha256") != digest(prompt_messages(problem)):
        raise ValueError("Prompt changed since this batch was generated.")
    records = batch.get("records", [])
    if len(records) != count:
        raise ValueError("Incomplete committed batch.")
    for offset, record in enumerate(records):
        expected = {"problem_id": problem["problem_id"], "checkpoint": checkpoint["name"],
                    "pool": pool, "sample_index": start + offset, "seed": seed}
        if any(record.get(k) != v for k, v in expected.items()):
            raise ValueError("Duplicate, shuffled, or mismatched response IDs.")
        if not isinstance(record.get("text"), str) or record.get("finish_reason") not in ("eos", "length"):
            raise ValueError("Invalid raw response.")
        if type(record.get("generated_tokens")) is not int or record["generated_tokens"] < 0:
            raise ValueError("Invalid generated token count.")


def sample(config, problems, output, split="eval", checkpoint_names=None, max_batches=None,
           backend_factory=None, dataset_manifest=None, problem_limit=None):
    validate_config(config)
    validate_problems(problems)
    selected = [p for p in problems if p["split"] == split]
    if problem_limit is not None:
        if split != "dev" or type(problem_limit) is not int or problem_limit < 1:
            raise ValueError("A positive problem limit is only allowed for development pilots.")
        selected = selected[:problem_limit]
    if not selected:
        raise ValueError(f"No problems in split {split}.")
    if checkpoint_names and not set(checkpoint_names) <= {p["name"] for p in config["checkpoints"]}:
        raise ValueError("Unknown checkpoint name.")
    if dataset_manifest is not None and dataset_manifest["problem_sha256"] != digest(problems):
        raise ValueError("Problem file differs from the prepared dataset manifest.")
    if dataset_manifest is not None and dataset_manifest["settings"] != config["data"]:
        raise ValueError("Dataset settings differ from the prepared data. Re-prepare after changing the data protocol.")
    provenance = None if dataset_manifest is None else {
        key: dataset_manifest[key] for key in ("source", "settings", "counts", "problem_sha256")}
    request = {"config": config, "problems": selected, "split": split, "dataset": provenance,
               "prompt_version": PROMPT_VERSION, "rule_version": RULE_VERSION,
               "sampler_version": SAMPLER_VERSION,
               "sampler_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "prompt_hashes": {p["problem_id"]: digest(prompt_messages(p)) for p in selected}}
    request_id = digest(request)
    out = Path(output)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["request_id"] != request_id:
            raise ValueError("Config/problems/protocol changed. Use a new run directory.")
        if config["backend"] == "transformers":
            installed = environment()["packages"]
            for name in ("torch", "transformers", "accelerate"):
                if installed.get(name) != manifest["environment"]["packages"].get(name):
                    raise ValueError(f"{name} version changed during resume; restore the original environment.")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Refusing to use a nonempty directory without a manifest.")
        resolved = resolve_checkpoints(config)
        manifest = {**request, "request_id": request_id,
                    "run_id": digest([request_id, resolved]), "resolved_checkpoints": resolved,
                    "data_origin": "synthetic_mock" if config["backend"] == "mock" else "language_model",
                    "environment": environment()}
        write_json(manifest_path, manifest)
    resolved_by_name = {cp["name"]: cp for cp in manifest["resolved_checkpoints"]}
    factory = backend_factory or (MockBackend if config["backend"] == "mock" else TransformersBackend)
    active_name, backend, generated, skipped = None, None, 0, 0
    try:
        for cp, problem, pool, start, count, relative in tasks_for(config, selected, checkpoint_names):
            path = out / relative
            seed = batch_seed(config["seed"], cp["name"], problem["problem_id"], pool, start)
            if path.exists():
                validate_batch(read_json(path), manifest["run_id"], cp, problem, pool, start, count, seed)
                skipped += 1
                continue
            if max_batches is not None and generated >= max_batches:
                break
            if active_name != cp["name"]:
                if backend is not None:
                    backend.close()
                    backend = None
                backend = factory(resolved_by_name[cp["name"]], config)
                active_name = cp["name"]
            begin = time.perf_counter()
            answers = backend.generate(problem, count, seed)
            elapsed = time.perf_counter() - begin
            records = [{**answer, "problem_id": problem["problem_id"], "checkpoint": cp["name"],
                        "pool": pool, "sample_index": start + offset, "seed": seed}
                       for offset, answer in enumerate(answers)]
            batch = {"run_id": manifest["run_id"], "seconds": elapsed,
                     "prompt_sha256": digest(prompt_messages(problem)), "records": records}
            validate_batch(batch, manifest["run_id"], cp, problem, pool, start, count, seed)
            write_json(path, batch)
            generated += 1
            if generated % 10 == 0 or config["backend"] != "mock":
                print(f"{cp['name']} {problem['problem_id']} {pool}[{start}:{start+count}] "
                      f"{elapsed:.2f}s, committed batches={generated}", flush=True)
    finally:
        if backend is not None:
            backend.close()
    print(f"Generation: {generated} new batches; {skipped} validated existing batches. Origin={manifest['data_origin']}")
    return {"generated_batches": generated, "skipped_batches": skipped}


def load_complete_run(path):
    """Refuse partial banks: missing generations must not silently shrink N."""
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    request_keys = ("config", "problems", "split", "dataset", "prompt_version", "rule_version",
                    "sampler_version", "sampler_source_sha256", "prompt_hashes")
    if digest({key: manifest[key] for key in request_keys}) != manifest["request_id"]:
        raise ValueError("Run manifest was modified.")
    if digest([manifest["request_id"], manifest["resolved_checkpoints"]]) != manifest["run_id"]:
        raise ValueError("Resolved checkpoint revisions were modified.")
    config, problems = manifest["config"], manifest["problems"]
    validate_config(config)
    validate_problems(problems)
    records, expected_files, timings = [], set(), []
    for cp, problem, pool, start, count, relative in tasks_for(config, problems):
        expected_files.add(relative.as_posix())
        batch_path = path / relative
        if not batch_path.exists():
            raise ValueError(f"Incomplete response bank: missing {relative}. Resume sampling first.")
        seed = batch_seed(config["seed"], cp["name"], problem["problem_id"], pool, start)
        batch = read_json(batch_path)
        validate_batch(batch, manifest["run_id"], cp, problem, pool, start, count, seed)
        records.extend(batch["records"])
        timings.append({"checkpoint": cp["name"], "seconds": batch["seconds"],
                        "responses": count, "tokens": sum(r["generated_tokens"] for r in batch["records"])})
    actual_files = {p.relative_to(path).as_posix() for p in (path / "batches").rglob("*.json")}
    if actual_files != expected_files:
        raise ValueError("Unexpected response batches found; do not mix runs.")
    return manifest, records, timings


def run_status(path):
    """Read partial-run progress and throughput without treating missing banks as data."""
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    config = manifest["config"]
    totals = {cp["name"]: {"checkpoint": cp["name"], "expected_responses": 0,
               "completed_responses": 0, "generation_seconds": 0.} for cp in config["checkpoints"]}
    for cp, problem, pool, start, count, relative in tasks_for(config, manifest["problems"]):
        total = totals[cp["name"]]
        total["expected_responses"] += count
        if (path / relative).exists():
            batch = read_json(path / relative)
            seed = batch_seed(config["seed"], cp["name"], problem["problem_id"], pool, start)
            validate_batch(batch, manifest["run_id"], cp, problem, pool, start, count, seed)
            total["completed_responses"] += count
            total["generation_seconds"] += batch["seconds"]
    for total in totals.values():
        seconds = total["generation_seconds"]
        total["responses_per_second"] = total["completed_responses"] / seconds if seconds else None
        total["complete"] = total["completed_responses"] == total["expected_responses"]
    return {"data_origin": manifest["data_origin"], "split": manifest["split"],
            "checkpoints": list(totals.values()),
            "complete": all(t["complete"] for t in totals.values()),
            "note": "Throughput excludes model loading and file I/O. Mock throughput is not a GPU estimate."}
