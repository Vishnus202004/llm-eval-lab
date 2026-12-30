import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from evallab import api
from evallab.config import Config
from evallab.store import Store

NEW_RUN = {"dataset": "rag_support", "prompt": "v1", "models": ["mock-weak"], "judge": "mock-judge"}


@pytest.fixture
def client(store: Store, config: Config) -> TestClient:
    return TestClient(api.create_app(store, config), base_url="http://localhost")


def finished_run(client: TestClient, **changes: Any) -> str:
    response = client.post("/api/runs", json=NEW_RUN | changes)
    assert response.status_code == 202, response.text
    run_id = response.json()["id"]
    for _ in range(200):
        if client.get(f"/api/runs/{run_id}").json()["run"]["status"] != "running":
            return run_id
        time.sleep(0.05)
    raise AssertionError("the run did not finish")


def test_config_never_contains_a_key(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "very-secret")
    response = client.get("/api/config")
    assert "very-secret" not in response.text
    gemini = next(m for m in response.json()["models"] if m["name"] == "gemini")
    assert gemini["ready"] is True


def test_run_details_report_and_compare(client: TestClient) -> None:
    assert client.get("/api/runs").json() == []
    run_id = finished_run(client)
    details = client.get(f"/api/runs/{run_id}").json()
    assert details["run"]["status"] == "done" and len(details["cases"]) == 20
    first = details["cases"][0]
    assert first["question"] and len(first["contexts"]) == 3 and first["scores"]

    report = client.get(f"/api/runs/{run_id}/report").json()
    assert report["recommendation"]["model"] == "mock-weak"
    assert "Demo data" in report["markdown"]
    same = client.get("/api/compare", params={"run": run_id, "baseline": run_id})
    assert same.json()["passed"] is True


def test_errors(client: TestClient) -> None:
    assert client.get("/api/runs/nope").status_code == 404
    assert client.post("/api/runs", json=NEW_RUN | {"models": ["gemini"]}).status_code == 400
    assert client.post("/api/runs", json=NEW_RUN | {"prompt": "../x"}).status_code == 400
    other = finished_run(client, dataset="general_qa")
    response = client.get("/api/compare", params={"run": finished_run(client), "baseline": other})
    assert response.status_code == 400 and "Different datasets" in response.json()["detail"]


def test_only_one_run_at_a_time(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    release, done = threading.Event(), threading.Event()

    def slow_run(*args: object, **kwargs: object) -> None:
        release.wait(5)
        done.set()

    monkeypatch.setattr(api, "execute_run", slow_run)
    assert client.post("/api/runs", json=NEW_RUN).status_code == 202
    assert client.post("/api/runs", json=NEW_RUN).status_code == 409
    release.set()
    assert done.wait(5)


def test_other_host_names_are_rejected(store: Store, config: Config) -> None:
    outside = TestClient(api.create_app(store, config), base_url="http://evil.example")
    assert outside.get("/api/runs").status_code == 400
