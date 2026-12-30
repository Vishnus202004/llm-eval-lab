"""Runs a benchmark: every model answers every question, then the answers are scored."""

from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from uuid import uuid4

from . import data
from .config import Config, ConfigError, ModelConfig
from .judge import Judge
from .metrics import Score, regex_accuracy, retrieval_scores
from .providers import LLMClient, ModelUnavailable, ProviderError
from .retrieval import get_retriever
from .store import Store
from .tracking import Tracker

Progress = Callable[[str], None]


@dataclass(frozen=True)
class RunPlan:
    id: str
    dataset: str
    template: str
    models: list[ModelConfig]
    judge: ModelConfig


def create_run(
    config: Config, store: Store, dataset: str, prompt: str, models: list[str], judge: str
) -> RunPlan:
    """Check the inputs and save the run, before any model is called."""
    template, prompt_hash = data.load_prompt(dataset, prompt)
    chosen = [config.model(name) for name in dict.fromkeys(models)]
    judge_model = config.model(judge)
    if not chosen:
        raise ConfigError("Choose at least one model")
    for model in chosen:
        if model.params.get("role") == "judge":
            raise ConfigError(f"'{model.name}' can only be used as a judge")
    if judge_model.is_mock and judge_model.params["role"] != "judge":
        raise ConfigError(f"'{judge}' cannot be used as a judge. Use mock-judge.")
    for model in [*chosen, judge_model]:
        if not model.has_key:
            raise ConfigError(f"'{model.name}' needs {model.key_name} in .env")

    plan = RunPlan(
        f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:4]}", dataset, template, chosen, judge_model
    )
    store.create_run({
        "id": plan.id, "status": "running",
        "is_demo": any(m.is_mock for m in [*chosen, judge_model]),
        "dataset": dataset, "dataset_hash": data.dataset_hash(dataset),
        "prompt": prompt, "prompt_hash": prompt_hash,
        "judge": judge, "judge_id": judge_model.full_id,
        "models": {model.name: model.full_id for model in chosen},
    })
    return plan


def execute_run(
    plan: RunPlan, store: Store, client: LLMClient, progress: Progress = print,
    tracker: Tracker | None = None,
) -> str:
    """Run the plan and return the final status. Each result is saved as soon as it exists."""
    errors = 0
    tracker = tracker or Tracker()
    try:
        judge = Judge(client, plan.judge)
        for model in plan.models:
            errors += _run_model(plan, model, judge, store, client, progress, tracker)
    except BaseException:  # includes Ctrl+C
        store.set_status(plan.id, "failed")
        raise
    status = "incomplete" if errors else "done"
    store.set_status(plan.id, status)
    tracker.finish(store, plan.id)
    return status


def _run_model(
    plan: RunPlan, model: ModelConfig, judge: Judge, store: Store, client: LLMClient,
    progress: Progress, tracker: Tracker,
) -> int:
    """Return the number of failed answers and failed scores."""
    errors = 0
    unavailable: str | None = None
    questions = data.load_questions(plan.dataset)
    for number, question in enumerate(questions, 1):
        chunks = get_retriever().search(question.question) if data.is_rag(plan.dataset) else []
        prompt = data.render_prompt(plan.template, question.question, chunks)
        row = {
            "run_id": plan.id, "model": model.name, "question_id": question.id, "answer": None,
            "contexts": [asdict(chunk) for chunk in chunks], "latency_s": None,
            "input_tokens": None, "output_tokens": None, "cost_usd": None, "cached": 0,
            "error": unavailable,
        }
        if unavailable is None:
            try:
                result = client.generate(model, prompt)
                row |= {
                    "answer": result.text, "latency_s": result.latency_s,
                    "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                    "cost_usd": result.cost_usd, "cached": int(result.cached),
                }
            except ModelUnavailable as error:
                unavailable = row["error"] = str(error)
            except ProviderError as error:
                row["error"] = str(error)
        store.save_answer(row)
        progress(f"{model.name} {number}/{len(questions)} {question.id} {row['error'] or 'ok'}")
        tracker.trace(plan.id, model.full_id, prompt, row)
        if row["error"]:
            errors += 1
            continue
        for score in score_answer(question, row["answer"], chunks, judge):
            store.save_score({
                "run_id": plan.id, "model": model.name, "question_id": question.id, **asdict(score)
            })
            errors += score.error is not None
            if score.error:
                progress(f"  {score.metric}: {score.error}")
    return errors


def score_answer(
    question: data.Question, answer: str, chunks: list[data.Chunk], judge: Judge
) -> Iterator[Score]:
    """Yields one score at a time, so each is saved before the next judge call."""
    text = question.question
    if question.pattern:  # general_qa
        yield regex_accuracy(question, answer)
        yield judge.relevance(text, answer)
        return

    yield judge.accuracy(text, answer, question.reference)
    if not question.answerable:
        # A correct refusal makes no claims, so the other metrics would say nothing.
        return
    truth = [chunk.text for chunk in data.load_chunks() if chunk.id in question.gold_chunks]
    yield from retrieval_scores(question.gold_chunks, [chunk.id for chunk in chunks])
    yield judge.relevance(text, answer)
    yield judge.faithfulness(text, answer, [chunk.text for chunk in chunks])
    yield judge.hallucination_rate(text, answer, truth)
