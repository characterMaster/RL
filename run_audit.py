"""Command-line entry point for preparation, sampling, scoring and analysis."""
import argparse
import json
from pathlib import Path
from src.protocol import load_config
from src.io_utils import read_json, read_jsonl


def main():
    parser = argparse.ArgumentParser(description="Countdown filtering and response-reuse audit")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Download/filter the public dataset and enumerate solutions")
    prepare.add_argument("--config", default="configs/audit.json")
    prepare.add_argument("--out", required=True)
    prepare.add_argument("--local-source", help="Offline fixture JSONL; always labeled as a fixture")
    sample = commands.add_parser("sample", help="Generate/resume preassigned A and B banks")
    sample.add_argument("--config", default="configs/audit.json")
    sample.add_argument("--problems", required=True)
    sample.add_argument("--out", required=True)
    sample.add_argument("--split", choices=("dev", "eval"), default="eval")
    sample.add_argument("--checkpoint", action="append", help="Repeat to run selected checkpoints; others can be resumed later")
    sample.add_argument("--max-batches", type=int, help="Stop after this many NEW batches, for throughput checks")
    sample.add_argument("--problem-limit", type=int, help="Use the first few DEV problems for a pilot (never eval)")
    score = commands.add_parser("score", help="Verify a complete run; incomplete banks are rejected")
    score.add_argument("--run", required=True)
    score.add_argument("--out", required=True)
    status = commands.add_parser("status", help="Inspect partial-run progress and generation throughput")
    status.add_argument("--run", required=True)
    analyze = commands.add_parser("analyze", help="Compute tables, paired bootstrap intervals and plots")
    analyze.add_argument("--scored", required=True)
    analyze.add_argument("--out", required=True)
    analyze.add_argument("--no-plots", action="store_true")
    analyze.add_argument("--checkpoint", action="append",
                         help="Repeat, early to late, to analyze a subset of the sampled checkpoints")
    analyze.add_argument("--equivalence", choices=("ac", "signed"), default="ac",
                         help="Solution-equivalence rule; 'signed' is the coarser sensitivity rule")
    demo = commands.add_parser("demo", help="Run a clearly labeled offline synthetic end-to-end example")
    demo.add_argument("--out", required=True)
    demo.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        from src.dataset import prepare
        prepare(load_config(args.config), args.out, args.local_source)
    elif args.command == "sample":
        from src.sampling import sample
        if args.max_batches is not None and args.max_batches < 1:
            parser.error("--max-batches must be positive")
        source_manifest = Path(args.problems).parent / "manifest.json"
        if not source_manifest.exists():
            parser.error("The prepared problem file needs its adjacent manifest.json; run prepare first.")
        sample(load_config(args.config), read_jsonl(args.problems), args.out, args.split, args.checkpoint,
               args.max_batches, dataset_manifest=read_json(source_manifest), problem_limit=args.problem_limit)
    elif args.command == "status":
        from src.sampling import run_status
        print(json.dumps(run_status(args.run), ensure_ascii=False, indent=2))
    elif args.command == "score":
        from src.scoring import score_run
        score_run(args.run, args.out)
    elif args.command == "analyze":
        from src.analysis import analyze
        analyze(args.scored, args.out, not args.no_plots, args.checkpoint, args.equivalence)
    else:
        from src.dataset import prepare
        from src.sampling import sample
        from src.scoring import score_run
        from src.analysis import analyze
        root = Path(__file__).resolve().parent
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=False)
        config = load_config(root / "configs/smoke.json")
        problems = prepare(config, out / "data", root / "tests/fixtures/problems.jsonl")
        sample(config, problems, out / "raw", dataset_manifest=read_json(out / "data/manifest.json"))
        score_run(out / "raw", out / "scored")
        analyze(out / "scored", out / "analysis", not args.no_plots)


if __name__ == "__main__":
    main()
