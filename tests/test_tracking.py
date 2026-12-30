import pytest

from evallab.config import Config
from evallab.providers import LLMClient
from evallab.runner import create_run, execute_run
from evallab.store import Store
from evallab.tracking import Tracker


def test_off_without_keys() -> None:
    tracker = Tracker()
    assert tracker.langsmith is None and not tracker.use_wandb


class FakeLangSmith:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict] = []

    def create_run(self, **kwargs: object) -> None:
        if self.fail:
            raise RuntimeError("LangSmith is down")
        self.calls.append(kwargs)

    def flush(self, timeout: float) -> None:
        if self.fail:
            raise RuntimeError("LangSmith is down")


@pytest.mark.parametrize("fail", [False, True])
def test_tracking_never_loses_a_run(
    fail: bool, config: Config, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged = []

    def fake_wandb(data: object) -> None:
        if fail:
            raise RuntimeError("W&B is down")
        logged.append(data)

    tracker = Tracker()
    tracker.langsmith = FakeLangSmith(fail)
    tracker.use_wandb = True
    monkeypatch.setattr(tracker, "_log_to_wandb", fake_wandb)
    plan = create_run(config, store, "general_qa", "v1", ["mock-good"], "mock-judge")
    status = execute_run(plan, store, LLMClient(store), lambda _: None, tracker)
    assert status == "done" and len(store.get_answers(plan.id)) == 20
    assert len(tracker.langsmith.calls) == (0 if fail else 20)
    assert len(logged) == (0 if fail else 1)


def test_wandb_payload_works_offline(
    config: Config, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs the real logging code against a fake wandb run."""
    import wandb

    logs: list[dict] = []

    class FakeRun:
        def __enter__(self) -> "FakeRun":
            return self

        def __exit__(self, *args: object) -> None: ...

        def log(self, values: dict) -> None:
            logs.append(values)

    monkeypatch.setattr(wandb, "init", lambda **kwargs: FakeRun())
    tracker = Tracker()
    tracker.use_wandb = True
    plan = create_run(config, store, "rag_support", "v1", ["mock-weak"], "mock-judge")
    execute_run(plan, store, LLMClient(store), lambda _: None, tracker)
    assert "mock-weak/hallucination_rate" in logs[0] and "scores" in logs[1]
