"""Command line: evallab models | run | report | baseline | check | serve."""

import argparse
import sys
from pathlib import Path

from .analysis import RunData
from .compare import compare_runs
from .config import DB_PATH, Config, ConfigError, load_config, load_env, load_thresholds
from .data import dataset_names
from .report import build_report, comparison_text
from .store import Store


def show_models(config: Config) -> None:
    print(f"{'NAME':12} {'MODEL ID':32} {'READY':22} {'USD PER 1M IN/OUT':18} RPM")
    for m in config.models.values():
        ready = "demo only" if m.is_mock else "yes" if m.has_key else f"set {m.key_name}"
        if m.provider == "ollama":
            ready = "if Ollama is running"
        price = f"{m.input_price:g} / {m.output_price:g}"
        print(f"{m.name:12} {m.full_id:32} {ready:22} {price:18} {m.rpm:g}")
    print(f"\nDefault models: {', '.join(config.default_models)}. Default judge: {config.default_judge}.")


def start_run(args: argparse.Namespace, config: Config, store: Store) -> int:
    from .providers import LLMClient  # imported here because DeepEval is slow to load
    from .runner import create_run, execute_run
    from .tracking import Tracker

    models = args.models.split(",") if args.models else config.default_models
    judge = args.judge or config.default_judge
    plan = create_run(config, store, args.dataset, args.prompt, models, judge)
    print(f"Run {plan.id}")
    status = execute_run(plan, store, LLMClient(store, fresh=args.fresh), tracker=Tracker())
    print(f"\nRun {plan.id}: {status}. Next: evallab report {plan.id}")
    if status == "incomplete":
        print("Some calls failed. Run the same command later to continue: finished calls are cached.")
    return 0 if status == "done" else 1


def resolve_run(store: Store, run_id: str | None) -> str:
    if run_id:
        return run_id
    runs = store.list_runs()
    if not runs:
        raise ConfigError("There are no runs yet. Start one with: evallab run")
    return runs[0]["id"]


def set_baseline(store: Store, run_id: str) -> str:
    run = RunData(store, run_id).run
    if run["status"] != "done":
        raise ConfigError(f"Run {run_id} is {run['status']}. Only a finished run can be a baseline.")
    store.set_baseline(run["dataset"], run_id)
    return run["dataset"]


def check(store: Store, run_id: str) -> int:
    current = RunData(store, run_id)
    baseline_id = store.get_baseline(current.run["dataset"])
    if baseline_id is None:
        raise ConfigError(f"No baseline for {current.run['dataset']}. Set one with: evallab baseline")
    result = compare_runs(current, RunData(store, baseline_id), load_thresholds())
    print(comparison_text(result))
    return 0 if result["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evallab", description="Benchmark LLMs and catch regressions.")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite file")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="list the configured models")
    run = commands.add_parser("run", help="run a benchmark")
    run.add_argument("--dataset", choices=dataset_names(), default="general_qa")
    run.add_argument("--prompt", default="v1", help="prompt version, for example v2")
    run.add_argument("--models", help="comma-separated names from config/models.yaml")
    run.add_argument("--judge", help="judge model name")
    run.add_argument("--fresh", action="store_true", help="call the models again, skip the cache")
    for name, text in (
        ("report", "print the model selection report"),
        ("baseline", "save a run as the baseline for its dataset"),
        ("check", "compare a run with its baseline; exit code 1 if it got worse"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("run_id", nargs="?", help="default: the latest run")
    serve = commands.add_parser("serve", help="start the API and dashboard on localhost")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 fine, 1 regression or incomplete run, 2 cannot do what was asked."""
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # Windows consoles may default to cp1252. Line buffering shows progress in log files too.
        stream.reconfigure(encoding="utf-8", line_buffering=True)
    load_env()
    try:
        config = load_config()
        if args.command == "models":
            show_models(config)
            return 0
        store = Store(args.db)
        if args.command == "run":
            return start_run(args, config, store)
        if args.command == "serve":
            import uvicorn

            from .api import create_app

            uvicorn.run(create_app(store, config), host="127.0.0.1", port=args.port)
            return 0
        run_id = resolve_run(store, args.run_id)
        if args.command == "report":
            print(build_report(RunData(store, run_id))["markdown"])
        elif args.command == "baseline":
            print(f"Run {run_id} is now the baseline for {set_baseline(store, run_id)}.")
        elif args.command == "check":
            return check(store, run_id)
        return 0
    except ConfigError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped. Finished calls are cached, so the same command continues from here.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
