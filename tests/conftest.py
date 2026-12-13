"""Shared set-up for every test. pytest loads this file automatically.

All tests run offline. Tests that make HTTP requests use respx, which answers each request
with a fake reply and fails the test if a request isn't one it was told to expect, so
nothing can reach the real network.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest

from servers import arxiv_client, scholar_client
from servers.cache import PaperCache

# Saved arXiv replies live here. arXiv's metadata is CC0, so it can be in the repo.
# There are no Semantic Scholar replies: their abstracts must not be published, so the
# Semantic Scholar tests use small hand-written JSON instead.
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every test instant: no gaps between requests and no waits before a retry.

    autouse=True means every test gets this without asking. The clients read these
    settings when they run, so replacing them here is enough. monkeypatch puts the real
    values back after each test.
    """
    monkeypatch.setattr(arxiv_client, "MIN_SECONDS_BETWEEN_REQUESTS", 0)
    monkeypatch.setattr(scholar_client, "MIN_SECONDS_BETWEEN_REQUESTS", 0)
    monkeypatch.setattr(scholar_client, "_retry_delay", lambda response, attempt: 0)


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
