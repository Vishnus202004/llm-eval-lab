"""HTTP API for the dashboard. It has no login, so it listens on localhost only."""

import threading
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.requests import Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .analysis import RunData
from .compare import compare_runs
from .config import ROOT, Config, ConfigError, load_thresholds
from .data import dataset_names, load_questions, prompt_versions
from .providers import LLMClient
from .report import build_report
from .runner import RunPlan, create_run, execute_run
from .store import Store

FRONTEND = ROOT / "frontend" / "dist"


class NewRun(BaseModel):
    dataset: str
    prompt: str
    models: list[str]
    judge: str
    fresh: bool = False


def create_app(store: Store, config: Config) -> FastAPI:
    app = FastAPI(title="LLM Eval Lab")
    # Rejects other host names, so a web page cannot reach this API through DNS tricks.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    busy = threading.Lock()  # one run at a time, because runs share the rate limits

    @app.exception_handler(ConfigError)
    def config_error(request: Request, error: ConfigError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    def load(run_id: str) -> RunData:
        if store.get_run(run_id) is None:
            raise HTTPException(404, f"No run with ID '{run_id}'")
        return RunData(store, run_id)

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return {
            "datasets": [{"name": d, "prompts": prompt_versions(d)} for d in dataset_names()],
            "models": [
                {"name": m.name, "model_id": m.full_id, "ready": m.has_key, "key_name": m.key_name,
                 "is_mock": m.is_mock, "is_judge_only": m.params.get("role") == "judge"}
                for m in config.models.values()
            ],
            "default_models": config.default_models,
            "default_judge": config.default_judge,
        }

    @app.get("/api/runs")
    def get_runs() -> list[dict[str, Any]]:
        return [
            run | {"is_baseline": store.get_baseline(run["dataset"]) == run["id"]}
            for run in store.list_runs()
        ]

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        """The run with every question, answer, retrieved chunk and score."""
        data = load(run_id)
        questions = {q.id: q for q in load_questions(data.run["dataset"])}
        scores: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for score in data.scores:
            scores.setdefault((score["model"], score["question_id"]), []).append(score)
        cases = []
        for answer in data.answers:
            question = questions.get(answer["question_id"])
            cases.append(answer | {
                "question": question.question if question else "(no longer in the dataset)",
                "reference": question.reference if question else "",
                "gold_chunks": question.gold_chunks if question else [],
                "scores": scores.get((answer["model"], answer["question_id"]), []),
            })
        return {"run": data.run, "cases": cases}

    @app.get("/api/runs/{run_id}/report")
    def get_report(run_id: str) -> dict[str, Any]:
        return build_report(load(run_id))

    @app.get("/api/compare")
    def get_compare(run: str, baseline: str) -> dict[str, Any]:
        return compare_runs(load(run), load(baseline), load_thresholds())

    @app.post("/api/runs", status_code=202)
    def start_run(new: NewRun) -> dict[str, str]:
        if not busy.acquire(blocking=False):
            raise HTTPException(409, "A run is already in progress. Wait for it to finish.")
        try:
            plan = create_run(config, store, new.dataset, new.prompt, new.models, new.judge)
            threading.Thread(target=work, args=(plan, new.fresh), daemon=True).start()
        except BaseException:
            busy.release()
            raise
        return {"id": plan.id}

    def work(plan: RunPlan, fresh: bool) -> None:
        try:
            execute_run(plan, store, LLMClient(store, fresh=fresh))
        finally:
            busy.release()

    if FRONTEND.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND, html=True))
    return app
