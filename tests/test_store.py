from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evallab.store import Store
from evallab.types import Generation


def test_many_workers_can_open_a_new_database_at_once(tmp_path: Path) -> None:
    """Promptfoo starts several Python workers at the same moment."""

    def work(job: tuple[int, int]) -> None:
        database, worker = job
        store = Store(tmp_path / f"{database}.db")
        for i in range(3):
            store.put_cached(f"{worker}-{i}", Generation("a", 1, 1, 1))
            assert store.get_cached(f"{worker}-{i}")

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(work, [(d, w) for d in range(15) for w in range(12)]))
