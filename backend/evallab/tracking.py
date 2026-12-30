"""Optional Weights & Biases logging and LangSmith tracing.

Each one is off when its key is not set. Any failure prints a warning and the
run carries on, because SQLite is the source of truth.
"""

import os
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from .analysis import RunData, summarize
from .store import Store

PROJECT = "llm-eval-lab"


def _safely(name: str, action: Callable[[], Any]) -> Any:
    try:
        return action()
    except Exception as error:
        print(f"Warning: {name} failed, the run continues: {error}")
        return None


class Tracker:
    def __init__(self) -> None:
        self.use_wandb = bool(os.getenv("WANDB_API_KEY"))
        self.langsmith = None
        if os.getenv("LANGSMITH_API_KEY"):
            self.langsmith = _safely("LangSmith", self._langsmith_client)

    @staticmethod
    def _langsmith_client() -> Any:
        from langsmith import Client

        return Client()

    def trace(self, run_id: str, model_id: str, prompt: str, answer: dict[str, Any]) -> None:
        """Send one model call to LangSmith. The client uploads in the background."""
        if self.langsmith is None:
            return
        end = datetime.now(timezone.utc)
        client = self.langsmith
        _safely("LangSmith", lambda: client.create_run(
            name=answer["model"], run_type="llm", project_name=PROJECT,
            inputs={"prompt": prompt},
            outputs=None if answer["error"] else {"answer": answer["answer"]},
            error=answer["error"],
            start_time=end - timedelta(seconds=answer["latency_s"] or 0), end_time=end,
            extra={"metadata": {
                "run_id": run_id, "question_id": answer["question_id"], "model_id": model_id,
                "cached": bool(answer["cached"]), "input_tokens": answer["input_tokens"],
                "output_tokens": answer["output_tokens"], "cost_usd": answer["cost_usd"],
            }},
        ))

    def finish(self, store: Store, run_id: str) -> None:
        if self.langsmith is not None:
            _safely("LangSmith", lambda: self.langsmith.flush(timeout=10))
        if self.use_wandb:
            _safely("Weights & Biases", lambda: self._log_to_wandb(RunData(store, run_id)))

    @staticmethod
    def _log_to_wandb(data: RunData) -> None:
        import wandb

        tags = [data.run["dataset"], *(["demo-data"] if data.run["is_demo"] else [])]
        with wandb.init(project=PROJECT, name=data.run["id"], config=data.run, tags=tags) as run:
            for model in data.models:
                summary = summarize(data, model)
                values = {name: m["mean"] for name, m in summary["metrics"].items()}
                for name in ("latency_p50_s", "latency_p95_s", "tokens_per_s", "cost_per_1k_usd"):
                    values[name] = summary[name]
                run.log({f"{model}/{name}": v for name, v in values.items() if v is not None})
            columns = ["model", "question_id", "metric", "value", "error"]
            rows = [[score[c] for c in columns] for score in data.scores]
            run.log({"scores": wandb.Table(columns=columns, data=rows)})
