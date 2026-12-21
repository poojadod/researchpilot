"""Shared set-up for every test. pytest loads this file automatically.

All tests run offline. Tests that make HTTP requests use respx, which answers each request
with a fake reply and fails the test if a request isn't one it was told to expect, so
nothing can reach the real network.
"""

import importlib
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from servers import arxiv_client, retry, scholar_client
from servers.cache import PaperCache

# Saved arXiv replies live here. arXiv's metadata is CC0, so it can be in the repo.
# There are no Semantic Scholar replies: their abstracts must not be published, so the
# Semantic Scholar tests use small hand-written JSON instead.
FIXTURES = Path(__file__).parent / "fixtures"


class FakeClock:
    """Stands in for the clock in servers/retry.py, so retry waits take no real time.

    sleep() doesn't wait: it moves the clock forward and records the wait, so a test can
    check exactly how long the retry code would have waited, and when it gave up.
    """

    def __init__(self) -> None:
        """Start the clock at 0 s, with no waits recorded."""
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        """Replaces time.monotonic(): the current fake time, in seconds."""
        return self.now

    async def sleep(self, seconds: float) -> None:
        """Replaces asyncio.sleep(): record the wait and move the clock on, at once."""
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    """Make every test instant: no gaps between requests, and a fake clock for retries.

    autouse=True means every test gets this without asking; a test that wants to look at
    the clock names `clock` as a parameter. The clients read these settings when they run,
    so replacing them here is enough. monkeypatch puts the real values back after each test.
    """
    monkeypatch.setattr(arxiv_client, "MIN_SECONDS_BETWEEN_REQUESTS", 0)
    monkeypatch.setattr(scholar_client, "MIN_SECONDS_BETWEEN_REQUESTS", 0)
    fake = FakeClock()
    monkeypatch.setattr(retry, "monotonic", fake.monotonic)
    monkeypatch.setattr(retry, "sleep", fake.sleep)
    return fake


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[PaperCache]:
    """A fresh, empty cache in a temporary folder, so tests never touch the real .cache/."""
    with PaperCache(tmp_path / "papers.sqlite") as paper_cache:
        yield paper_cache


@pytest.fixture
def arxiv_three_papers() -> str:
    """A real arXiv reply with 3 papers: 1706.03762, 1807.00871 (has a journal ref) and 2309.15217."""
    return (FIXTURES / "arxiv_three_papers.xml").read_text()


@pytest.fixture
def arxiv_error() -> str:
    """arXiv's real reply to a malformed id: HTTP 400 with one fake 'Error' entry."""
    return (FIXTURES / "arxiv_error.xml").read_text()


@pytest.fixture
def agent(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import agents/researchpilot/agent.py, which builds every agent as it loads.

    Building an agent needs a model name for its role. Tests never call a model, so a
    made-up name is enough.
    """
    for role in ("PLANNER_MODEL", "SEARCH_MODEL", "WRITER_MODEL", "REVISER_MODEL"):
        monkeypatch.setenv(role, "test-model")
    return importlib.import_module("agents.researchpilot.agent")


@pytest.fixture
def baseline(agent: ModuleType, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import agents/baseline/agent.py, the single-agent baseline, after the pipeline it reuses."""
    monkeypatch.setenv("BASELINE_MODEL", "test-model")
    return importlib.import_module("agents.baseline.agent")
