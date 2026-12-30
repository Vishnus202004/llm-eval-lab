"""Markdown model selection report."""

from typing import Any

from .analysis import RunData, recommend, summarize
from .metrics import METRICS

DEMO_NOTE = "> **Demo data.** This run used mock models. The numbers say nothing about real models."


def number(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def interval(m: dict[str, float] | None) -> str:
    return f"{m['mean']:.2f} ({m['low']:.2f} to {m['high']:.2f}, n={m['n']})" if m else "-"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def build_report(data: RunData) -> dict[str, Any]:
    """Everything the CLI, the API and the dashboard show about a run."""
    summaries = [summarize(data, model) for model in data.models]
    choice = recommend(data, summaries)
    return {"run": data.run, "summaries": summaries, "recommendation": choice,
            "markdown": to_markdown(data.run, summaries, choice)}


def to_markdown(run: dict[str, Any], summaries: list[dict[str, Any]], choice: dict[str, Any]) -> str:
    names = [name for name in METRICS if any(name in s["metrics"] for s in summaries)]
    headers = [
        METRICS[n].label + ("" if METRICS[n].higher_is_better else " (lower is better)") for n in names]
    parts = [
        f"# Model selection report: {run['dataset']}",
        *([DEMO_NOTE] if run["is_demo"] else []),
        f"Run `{run['id']}` ({run['status']}), {run['created_at']}. "
        f"Prompt {run['prompt']} (`{run['prompt_hash']}`), dataset `{run['dataset_hash']}`, "
        f"judge {run['judge_id']}.",
        "## Recommendation",
        f"**{choice['model'] or 'No recommendation'}.** {choice['reason']}",
        *_comparison_lines(choice),
        "## Quality",
        "Mean with a 95% bootstrap interval. n is the number of scored questions.",
        table(["Model", *headers],
              [[s["model"], *(interval(s["metrics"].get(n)) for n in names)] for s in summaries]),
        "## Speed and cost",
        table(
            ["Model", "Model ID", "p50 latency (s)", "p95 latency (s)", "Tokens per second",
             "USD per 1,000 answers"],
            [[s["model"], s["model_id"], number(s["latency_p50_s"]), number(s["latency_p95_s"]),
              number(s["tokens_per_s"], 0), number(s["cost_per_1k_usd"], 3)] for s in summaries]),
        "Latency leaves out rate-limit waiting and retries. Cost is the list price, even on a free tier.",
        "## Errors",
        table(["Model", "Answered", "Failed scores"],
              [[s["model"], f"{s['answered']} of {s['questions']}", str(s["score_errors"])]
               for s in summaries]),
        "Failed calls are left out of the averages. They do not count as zero.",
    ]
    return "\n\n".join(parts) + "\n"


def _comparison_lines(choice: dict[str, Any]) -> list[str]:
    lines = [
        f"- {c['leader']} against {c['other']}: accuracy difference {c['mean']:+.2f} "
        f"({c['low']:+.2f} to {c['high']:+.2f}, n={c['n']}). "
        + ("**Too close to call.**" if c["too_close"] else "A clear difference.")
        for c in choice["comparisons"]
    ]
    lines += [f"- {name} is left out: too few scored answers." for name in choice["excluded"]]
    return ["\n".join(lines)] if lines else []


def comparison_text(result: dict[str, Any]) -> str:
    """Plain text for `evallab check`."""
    lines = [f"Run {result['current']['id']} against baseline {result['baseline']['id']}"]
    if result["current"]["is_demo"]:
        lines.append("Demo data from mock models.")
    for model in result["models"]:
        lines.append(f"\n{model['model']} ({model['baseline_id']} -> {model['current_id']})")
        for row in model["metrics"]:
            unit = " points" if row["kind"] == "absolute" else "%"
            worsening = (row["worsening"] or 0) * 100
            change = "no change" if abs(worsening) < 0.05 else (
                f"{'worse' if worsening > 0 else 'better'} by {abs(worsening):.1f}{unit}")
            lines.append(
                f"  {row['status'].upper():8} {row['metric']:19} {number(row['baseline'], 3)} -> "
                f"{number(row['current'], 3)}  "
                f"({change}, limit {row['limit'] * 100:.0f}{unit}, n={row['n']})")
    lines.append("\nPASSED" if result["passed"] else "\nFAILED: at least one metric got worse or has too few answers")
    return "\n".join(lines)
