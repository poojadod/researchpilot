"""Tests for servers/cache.py: what's saved, what expires, and how keys are formed."""

import time
from pathlib import Path

from servers.cache import DAY_SECONDS, WEEK_SECONDS, PaperCache
from servers.paper import Paper

PAPER = Paper(
    id="arXiv:1706.03762",
    title="Attention Is All You Need",
    authors=["Ashish Vaswani"],
    year=2017,
    venue=None,
    abstract=None,
    url="https://arxiv.org/abs/1706.03762",
    source="arxiv",
    citation_count=None,
)


def _expires_in(cache: PaperCache, key: str) -> float:
    """How many seconds until an entry expires, read straight from the database."""
    (expires_at,) = cache._db.execute("SELECT expires_at FROM entries WHERE key = ?", (key,)).fetchone()
    return expires_at - time.time()


def test_an_id_never_asked_about_is_not_cached(cache: PaperCache) -> None:
    assert cache.get_lookup("arxiv", "1706.03762") == (False, None)


def test_a_saved_paper_comes_back_and_is_kept_a_week(cache: PaperCache) -> None:
    cache.put_lookup("arxiv", "1706.03762", PAPER)
    assert cache.get_lookup("arxiv", "1706.03762") == (True, PAPER)
    assert abs(_expires_in(cache, "arxiv|paper|1706.03762") - WEEK_SECONDS) < 5


def test_not_found_is_remembered_for_a_day(cache: PaperCache) -> None:
    cache.put_lookup("arxiv", "2401.99999", None)
    assert cache.get_lookup("arxiv", "2401.99999") == (True, None)
    assert abs(_expires_in(cache, "arxiv|paper|2401.99999") - DAY_SECONDS) < 5


def test_the_two_sources_dont_share_entries(cache: PaperCache) -> None:
    cache.put_lookup("arxiv", "1706.03762", PAPER)
    assert cache.get_lookup("semantic_scholar", "1706.03762") == (False, None)


def test_an_expired_entry_counts_as_not_cached(cache: PaperCache) -> None:
    cache._put("arxiv|paper|1706.03762", PAPER.model_dump_json(), ttl_seconds=-1)
    assert cache.get_lookup("arxiv", "1706.03762") == (False, None)


def test_expired_entries_are_deleted_when_the_cache_is_opened(tmp_path: Path) -> None:
    path = tmp_path / "papers.sqlite"
    with PaperCache(path) as cache:
        cache._put("old", "null", ttl_seconds=-1)
        cache._put("fresh", "null", ttl_seconds=60)
    with PaperCache(path) as cache:
        keys = [key for (key,) in cache._db.execute("SELECT key FROM entries")]
    assert keys == ["fresh"]


def test_a_search_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "papers.sqlite"
    with PaperCache(path) as cache:
        cache.put_search("arxiv", "rag evaluation", 5, [PAPER])
    with PaperCache(path) as cache:
        assert cache.get_search("arxiv", "rag evaluation", 5) == [PAPER]


def test_search_keys_tidy_spaces_but_keep_capitals(cache: PaperCache) -> None:
    cache.put_search("arxiv", "ti:rag AND au:smith", 5, [PAPER])
    assert cache.get_search("arxiv", "  ti:rag   AND au:smith ", 5) == [PAPER]  # same after tidying
    assert cache.get_search("arxiv", "ti:rag and au:smith", 5) is None  # 'and' isn't arXiv's AND
    assert cache.get_search("arxiv", "ti:rag AND au:smith", 10) is None  # a different count


def test_paper_cache_moves_the_cache_file(tmp_path: Path) -> None:
    """AgentCore's code folder is read-only, so PAPER_CACHE puts the file somewhere writable."""
    import importlib
    import os
    import subprocess
    import sys

    target = tmp_path / "elsewhere" / "papers.sqlite"
    code = "from servers.cache import DEFAULT_PATH; print(DEFAULT_PATH)"
    moved = subprocess.run([sys.executable, "-c", code], env=os.environ | {"PAPER_CACHE": str(target)},
                           capture_output=True, text=True, check=True).stdout.strip()
    assert moved == str(target)
    importlib.import_module("servers.cache")  # the default still loads in this process


def test_the_scholar_toolset_hands_paper_cache_to_its_server() -> None:
    assert '"PAPER_CACHE"' in Path("agents/researchpilot/tools.py").read_text()

