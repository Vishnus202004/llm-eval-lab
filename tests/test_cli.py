from pathlib import Path

import pytest

from evallab import cli
from evallab.store import Store


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cli, "load_env", lambda: None)  # never read the real .env in tests
    return lambda *args: cli.main(["--db", str(tmp_path / "cli.db"), *args])


def mock_run(run, prompt: str = "v1", judge: str = "mock-judge", dataset: str = "general_qa") -> int:
    return run("run", "--dataset", dataset, "--prompt", prompt, "--models", "mock-good,mock-weak",
               "--judge", judge)


def test_models_shows_what_is_missing(run, capsys: pytest.CaptureFixture[str]) -> None:
    assert run("models") == 0
    assert "set GEMINI_API_KEY" in capsys.readouterr().out


def test_whole_workflow(run, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert mock_run(run) == 0
    assert run("report") == 0
    output = capsys.readouterr().out
    assert "Demo data" in output and "## Recommendation" in output

    assert run("check") == 2  # no baseline yet
    assert run("baseline") == 0
    assert run("check") == 0  # the same run

    store = Store(tmp_path / "cli.db")
    assert mock_run(run) == 0
    latest = store.list_runs()[0]["id"]
    with store._connect() as db:
        db.execute("UPDATE scores SET value = 0 WHERE run_id = ? AND metric = 'accuracy'", [latest])
    assert run("check", latest) == 1

    assert mock_run(run, dataset="rag_support") == 0
    assert run("check") == 2  # another dataset has no baseline


def test_clear_errors(run, capsys: pytest.CaptureFixture[str]) -> None:
    assert run("report") == 2
    assert run("report", "nope") == 2
    assert run("run", "--models", "gemini") == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err
