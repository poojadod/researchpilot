"""A paper cache in one SQLite file, shared by the arXiv and Semantic Scholar clients.

It saves search results and single-paper lookups, so asking again is answered from disk
instead of the API: fewer 429s, faster runs, and benchmarks that see the same results
every time. Every entry expires: after 7 days, or 1 day for "not found".

The file lives in .cache/, which is git-ignored, because it holds Semantic Scholar
abstracts, which must not be published.
"""

import os
import sqlite3
import time
from pathlib import Path
from typing import Self

from pydantic import TypeAdapter

from servers.paper import Paper

# researchpilot/.cache/papers.sqlite, found from this file's own location, so it's the same
# file whichever folder the server is started from. PAPER_CACHE moves it, for places where
# the code's folder is read-only, such as AgentCore Runtime (step 7.2).
DEFAULT_PATH = Path(os.environ.get("PAPER_CACHE") or Path(__file__).resolve().parent.parent / ".cache" / "papers.sqlite")

WEEK_SECONDS = 7 * 24 * 3600  # how long a paper or a search result is kept
DAY_SECONDS = 24 * 3600  # how long "not found" is kept: a new paper may appear soon

# Turns a list of papers into JSON text and back.
_PAPER_LIST = TypeAdapter(list[Paper])


def _search_key(source: str, query: str, max_results: int) -> str:
    """The key for a search: which API, how many results, and the query with spaces tidied.

    Case is kept, because arXiv's AND and OR must be capitals.
    """
    return f"{source}|search|{max_results}|{' '.join(query.split())}"


def _lookup_key(source: str, paper_key: str) -> str:
    """The key for one paper lookup: which API, and the id in the form that API was asked."""
    return f"{source}|paper|{paper_key}"


class PaperCache:
    """Saves search results and paper lookups in SQLite, each with an expiry time.

    Use it with 'with', so the file is closed afterwards:

        with PaperCache() as cache:
            ...

    SQLite calls are ordinary (blocking) calls, but reading a local file takes well under a
    millisecond, unlike waiting seconds for an API, so they don't hold the server up.
    """

    def __init__(self, path: Path = DEFAULT_PATH) -> None:
        """Open (or create) the cache file, make the table if it's new, and drop expired entries."""
        path.parent.mkdir(parents=True, exist_ok=True)
        # timeout: if the other server is writing at that moment, wait up to 5 s for it.
        # isolation_level=None: every statement is saved at once, with no explicit commit.
        self._db = sqlite3.connect(path, timeout=5.0, isolation_level=None)
        # WAL mode lets one process read while another writes, since both servers share this file.
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS entries ("
            " key TEXT PRIMARY KEY,"  # what was asked, e.g. 'arxiv|paper|1706.03762'
            " value TEXT NOT NULL,"  # the answer as JSON; 'null' means not found
            " expires_at REAL NOT NULL)"  # when it stops counting, in seconds since 1970
        )
        # Expiry uses the wall clock (time.time), not time.monotonic, because it must still
        # make sense after the server restarts.
        self._db.execute("DELETE FROM entries WHERE expires_at < ?", (time.time(),))

    def __enter__(self) -> Self:
        """Runs at the start of a 'with' block; the file is already open."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Runs at the end of a 'with' block, even after an error: closes the file."""
        self.close()

    def close(self) -> None:
        """Close the cache file."""
        self._db.close()

    def _get(self, key: str) -> str | None:
        """Return the saved JSON for a key, or None if there's none or it has expired."""
        row = self._db.execute(
            "SELECT value FROM entries WHERE key = ? AND expires_at >= ?", (key, time.time())
        ).fetchone()
        return row[0] if row else None

    def _put(self, key: str, value: str, ttl_seconds: float) -> None:
        """Save JSON under a key for `ttl_seconds`, replacing any older entry."""
        self._db.execute(
            "INSERT OR REPLACE INTO entries (key, value, expires_at) VALUES (?, ?, ?)",
            (key, value, time.time() + ttl_seconds),
        )

    def get_search(self, source: str, query: str, max_results: int) -> list[Paper] | None:
        """Return a saved search result, or None if this search isn't saved (or expired)."""
        saved = self._get(_search_key(source, query, max_results))
        return _PAPER_LIST.validate_json(saved) if saved is not None else None

    def put_search(self, source: str, query: str, max_results: int, papers: list[Paper]) -> None:
        """Save a search result for a week."""
        self._put(
            _search_key(source, query, max_results), _PAPER_LIST.dump_json(papers).decode(), WEEK_SECONDS
        )

    def get_lookup(self, source: str, paper_key: str) -> tuple[bool, Paper | None]:
        """Look one id up in the cache. Returns (found in cache?, the paper).

        (False, None): not cached, so ask the API.
        (True, None):  cached as "not found", so don't ask again yet.
        (True, paper): cached paper.
        """
        saved = self._get(_lookup_key(source, paper_key))
        if saved is None:
            return False, None
        if saved == "null":
            return True, None
        return True, Paper.model_validate_json(saved)

    def put_lookup(self, source: str, paper_key: str, paper: Paper | None) -> None:
        """Save one lookup: a paper for a week, or "not found" (None) for a day."""
        if paper is None:
            self._put(_lookup_key(source, paper_key), "null", DAY_SECONDS)
        else:
            self._put(_lookup_key(source, paper_key), paper.model_dump_json(), WEEK_SECONDS)
