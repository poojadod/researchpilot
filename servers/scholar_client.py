"""A plain async client for the Semantic Scholar API: search for papers, and look many up by id.

There's no MCP here yet; step 1.6 wraps these methods as MCP tools. Semantic Scholar replies
in JSON, so there's no XML to parse. The work here is in the ids, and in surviving
"too many requests" (HTTP 429), which Semantic Scholar sends often, even with a key.

Try it by hand (the key comes from .env):
    uv run --env-file .env python -m servers.scholar_client "retrieval augmented generation"
"""

import asyncio
import logging
import os
import sys
from typing import Any, Self

import httpx

from servers.cache import PaperCache
from servers.paper import Paper, PaperLookup, arxiv_id, make_id
from servers.rate_limit import RateLimiter
from servers.retry import REQUEST_TIMEOUT_SECONDS, send_with_retries

# Messages from this file go through Python's logging, which the MCP server sends to stderr.
log = logging.getLogger(__name__)

API_URL = "https://api.semanticscholar.org/graph/v1"

# Our key allows one request per second, across all endpoints. Semantic Scholar still
# answers 429 ("busy") at times when we are well under that: one search at a time, 1.5,
# 2 and 2.5 s apart, still got 429 on 3 to 5 of every 8. A slower pace doesn't prevent
# it, so the retries in servers/retry.py handle it instead.
MIN_SECONDS_BETWEEN_REQUESTS = 1.0

# The most results one search may ask for (the API allows 100), to keep replies small.
MAX_SEARCH_RESULTS = 50

# The cache's name for most_cited() results, kept apart from plain searches.
MOST_CITED = "semantic_scholar_most_cited"

# How many ids to send in one batch request (the API allows 500).
IDS_PER_REQUEST = 100

# The paper fields to ask for. Semantic Scholar returns only the fields listed.
FIELDS = "title,authors,year,venue,abstract,url,citationCount,externalIds"

# Semantic Scholar's "busy" answers come at random and in short runs (at most 3 in a row
# in our tests), not as long outages. So we retry quickly and often rather than waiting
# longer each time: 1 s, then 2 s between tries, up to 12 tries. They all start within
# START_DEADLINE_SECONDS (servers/retry.py), and each still waits its turn with the rate
# limiter, so we stay at one request per second.
FIRST_RETRY_WAIT_SECONDS = 1.0
LONGEST_RETRY_WAIT_SECONDS = 2.0
MAX_TRIES = 12


def lookup_id(raw: str) -> str:
    """Put an id into the form Semantic Scholar's batch endpoint understands.

    arXiv ids in any form become 'arXiv:<id>', DOIs (also doi.org links) become 'DOI:<doi>',
    and 'corpusid:123' becomes 'CorpusId:123'. Anything else, such as Semantic Scholar's own
    40-character paper ids, is passed on unchanged; if it's junk, the API answers null for it.
    """
    s = raw.strip()
    try:
        return f"arXiv:{arxiv_id(s)}"
    except ValueError:
        pass  # not an arXiv id; try the other kinds
    lower = s.lower()
    if lower.startswith(("doi:", "10.", "https://doi.org/", "http://doi.org/", "https://dx.doi.org/")):
        return make_id(doi=s)
    if lower.startswith("corpusid:"):
        return f"CorpusId:{s.split(':', 1)[1]}"
    return s


def no_valid_ids(response: httpx.Response) -> bool:
    """True for Semantic Scholar's 400 answer to a batch in which no id is known.

    A batch with at least one known id gets a normal answer, with null for each unknown
    id; a batch with none gets this error instead.
    """
    return response.status_code == 400 and "No valid paper ids" in response.text


def _paper_id(external_ids: dict[str, Any]) -> str | None:
    """Give a Semantic Scholar paper our id: arXiv first, then DOI, then CorpusId.

    Returns None only if the paper has none of the three, which shouldn't happen.
    """
    arxiv = external_ids.get("ArXiv")
    doi = external_ids.get("DOI")
    corpus_id = external_ids.get("CorpusId")
    try:
        return make_id(arxiv=arxiv, doi=doi, corpus_id=corpus_id)
    except ValueError:
        # An arXiv value we can't read: fall back to the next ids in the order.
        try:
            return make_id(doi=doi, corpus_id=corpus_id)
        except ValueError:
            return None


def _to_paper(item: dict[str, Any]) -> Paper | None:
    """Turn one paper from Semantic Scholar's JSON into a `Paper`, or None if it has no usable id."""
    paper_id = _paper_id(item.get("externalIds") or {})
    if paper_id is None:
        return None
    return Paper(
        id=paper_id,
        title=item.get("title") or "",
        # Each author is {"authorId": ..., "name": ...}; we keep the names.
        authors=[a["name"] for a in item.get("authors") or [] if a.get("name")],
        year=item.get("year"),
        # Preprints come back as "arXiv.org"; an empty venue becomes None.
        venue=item.get("venue") or None,
        # Often missing: some publishers don't let Semantic Scholar share abstracts.
        abstract=item.get("abstract") or None,
        url=item.get("url") or f"https://www.semanticscholar.org/paper/{item.get('paperId')}",
        source="semantic_scholar",
        citation_count=item.get("citationCount"),
    )


class ScholarClient:
    """Talks to the Semantic Scholar API: one request per second, retrying on 429.

    Use it with 'async with', so its connection is closed afterwards:

        async with ScholarClient() as client:
            papers = await client.search("retrieval augmented generation")
    """

    def __init__(
        self,
        api_key: str | None = None,
        http: httpx.AsyncClient | None = None,
        cache: PaperCache | None = None,
    ) -> None:
        """Set up the key, the HTTP connection, the rate limiter and, if given, the cache.

        The key defaults to the S2_API_KEY environment variable. Without one, requests go to
        the shared pool, which answers 429 even more often. Tests can pass their own httpx
        client. Without a cache, every call goes to Semantic Scholar.
        """
        self._cache = cache
        key = api_key if api_key is not None else os.environ.get("S2_API_KEY", "")
        if not key:
            log.warning("no S2_API_KEY: using the shared pool, which answers 429 often")
        # Sent with every request. The key is never logged.
        self._headers = {"User-Agent": "researchpilot/0.1"}
        if key:
            self._headers["x-api-key"] = key
        self._owns_http = http is None
        # The timeout is how long one try waits for a reply before it counts as "no reply".
        self._http = http or httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS)
        self._limiter = RateLimiter(MIN_SECONDS_BETWEEN_REQUESTS)

    async def __aenter__(self) -> Self:
        """Runs at the start of an 'async with' block; nothing to prepare."""
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Runs at the end of an 'async with' block, even after an error: closes the connection."""
        await self.aclose()

    async def aclose(self) -> None:
        """Close the HTTP connection, if this client created it."""
        if self._owns_http:
            await self._http.aclose()

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        """Send one API request and return its JSON, retrying if Semantic Scholar is busy or silent.

        Every try, retries included, waits its turn with the rate limiter first. See
        servers/retry.py for when it retries and when it gives up. Raises
        httpx.HTTPStatusError when the retries run out, or at once for an error that
        retrying can't fix, such as 400 (bad request) or 403 (bad key). Raises
        httpx.TransportError if Semantic Scholar never answered.
        """

        async def one_try() -> httpx.Response:
            """Wait for our turn, then send the request once."""
            await self._limiter.wait()
            return await self._http.request(method, f"{API_URL}{path}", headers=self._headers, **kwargs)

        response = await send_with_retries(
            one_try,
            service="Semantic Scholar",
            first_wait=FIRST_RETRY_WAIT_SECONDS,
            longest_wait=LONGEST_RETRY_WAIT_SECONDS,
            max_tries=MAX_TRIES,
        )
        return response.json()

    async def search(self, query: str, max_results: int = 10) -> list[Paper]:
        """Search Semantic Scholar and return up to `max_results` papers, most relevant first.

        The query is plain text; Semantic Scholar has no special search syntax here.
        """
        query = query.strip()
        if not query:
            raise ValueError("the search query is empty")
        # Keep the number of results between 1 and MAX_SEARCH_RESULTS.
        max_results = max(1, min(max_results, MAX_SEARCH_RESULTS))

        # Answer from the cache if this exact search was made in the last week.
        if self._cache and (saved := self._cache.get_search("semantic_scholar", query, max_results)) is not None:
            log.info("Semantic Scholar search answered from the cache")
            return saved

        data = await self._request(
            "GET", "/paper/search", params={"query": query, "limit": max_results, "fields": FIELDS}
        )
        # The reply is {"total": ..., "offset": ..., "next": ..., "data": [papers]}.
        found = (_to_paper(item) for item in data.get("data") or [])
        papers = [paper for paper in found if paper is not None]
        if self._cache:
            self._cache.put_search("semantic_scholar", query, max_results, papers)
        return papers

    async def most_cited(self, topic: str, max_results: int = 15) -> list[Paper]:
        """The most-cited papers whose title or abstract has `topic` as an exact phrase, most cited first.

        The plain search ranks by how well the words match, and recent papers match a short
        query best, so the papers that started a field rarely make its top 10 (step 4.5:
        the pipeline missed Switch Transformers, GShard and Mixtral on mixture of experts).
        Sorting by citations finds them.

        Two requests: the bulk search sorted by citations, asking only for ids (it always
        returns up to 1,000 papers, 2.5 MB with abstracts), then a batch lookup of the
        top `max_results` with every field.
        """
        topic = topic.strip().strip('"').strip()
        if not topic:
            raise ValueError("the topic is empty")
        max_results = max(1, min(max_results, MAX_SEARCH_RESULTS))

        if self._cache and (saved := self._cache.get_search(MOST_CITED, topic, max_results)) is not None:
            log.info("Semantic Scholar most-cited search answered from the cache")
            return saved

        data = await self._request(
            "GET",
            "/paper/search/bulk",
            # Quotes make it a phrase: "mixture of experts", not papers with those words anywhere.
            params={"query": f'"{topic}"', "fields": "citationCount", "sort": "citationCount:desc"},
        )
        top_ids = [item["paperId"] for item in (data.get("data") or [])[:max_results] if item.get("paperId")]
        # Semantic Scholar's own paper ids pass through lookup_id unchanged.
        found = await self.resolve(top_ids)
        papers: dict[str, Paper] = {}
        for paper in found.values():
            if paper is not None:
                papers.setdefault(paper.id, paper)
        result = list(papers.values())
        if self._cache:
            self._cache.put_search(MOST_CITED, topic, max_results, result)
        return result

    async def resolve(self, ids: list[str]) -> dict[str, Paper | None]:
        """Look papers up by id, many per request: {each id as given: its Paper, or None}.

        Ids may be arXiv ids, DOIs or CorpusIds, in any common form. Each Paper carries our
        own id (arXiv first, then DOI, then CorpusId), so two ids for the same paper come
        back with the same Paper.id: that's how the benchmark matches a DOI citation to an
        arXiv must-cite. Unlike arXiv, Semantic Scholar answers null for an unknown or junk
        id instead of failing the whole batch.
        """
        # Keep each distinct id once, in the order given, and drop blank ones.
        wanted = list(dict.fromkeys(raw.strip() for raw in ids if raw.strip()))

        # The answer for each id: a Paper, or None for "not found". The cache fills in
        # what it knows; only the rest goes to Semantic Scholar.
        answers: dict[str, Paper | None] = {}
        to_fetch: list[str] = []
        for raw in wanted:
            cached, paper = (
                self._cache.get_lookup("semantic_scholar", lookup_id(raw)) if self._cache else (False, None)
            )
            if cached:
                answers[raw] = paper
            else:
                to_fetch.append(raw)
        if self._cache:
            log.info("Semantic Scholar lookup: %d from the cache, %d to fetch", len(answers), len(to_fetch))

        for start in range(0, len(to_fetch), IDS_PER_REQUEST):
            batch = to_fetch[start : start + IDS_PER_REQUEST]
            try:
                results = await self._request(
                    "POST",
                    "/paper/batch",
                    params={"fields": FIELDS},
                    json={"ids": [lookup_id(raw) for raw in batch]},
                )
            except httpx.HTTPStatusError as error:
                if not no_valid_ids(error.response):
                    raise
                # When none of a batch's ids is known, Semantic Scholar answers 400 "No valid
                # paper ids given" instead of a list of nulls: every id in it is not found.
                results = [None] * len(batch)
            # The reply is a list in the same order as the ids sent, with null where
            # nothing matched, so each answer is paired with the id that asked for it.
            for raw, item in zip(batch, results, strict=True):
                answers[raw] = _to_paper(item) if item else None
                if self._cache:
                    self._cache.put_lookup("semantic_scholar", lookup_id(raw), answers[raw])

        return {raw: answers[raw] for raw in wanted}

    async def get_papers(self, ids: list[str]) -> PaperLookup:
        """Look papers up by id and report the ids that found nothing (see resolve).

        Two ids for the same paper (say its arXiv id and its CorpusId) return it once.
        """
        answers = await self.resolve(ids)
        # Build the result in the order the ids were given.
        papers: dict[str, Paper] = {}
        not_found: list[str] = []
        for raw, paper in answers.items():
            if paper is None:
                not_found.append(raw)
            else:
                # setdefault keeps the first copy when two ids name the same paper.
                papers.setdefault(paper.id, paper)
        return PaperLookup(papers=list(papers.values()), not_found=not_found)


async def _demo(query: str) -> None:
    """Run one search and one batch lookup, and print the results, to try the client by hand.

    It uses the real cache, so a second run is answered from it.
    """
    # Show the client's retry and cache messages (on stderr) while trying it out.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="  [log] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # The cache is a plain 'with' (a file); the client is an 'async with' (a network connection).
    with PaperCache() as cache:
        async with ScholarClient(cache=cache) as client:
            print(f"Search: {query!r}")
            for paper in await client.search(query, max_results=5):
                print(f"  {paper.id:30} {paper.year}  cited {paper.citation_count}  {paper.title[:50]}")

            asked = [
                "arXiv:1706.03762",
                "1706.03762v7",  # the same paper, another form
                "CorpusId:13756489",  # the same paper again, by Semantic Scholar's number
                "https://doi.org/10.48550/arXiv.2309.15217",  # Ragas, by DOI link
                "arXiv:2401.99999",  # doesn't exist
                "nonsense-id",  # not an id at all
            ]
            print(f"\nLook up: {asked}")
            lookup = await client.get_papers(asked)
            for paper in lookup.papers:
                print(f"  {paper.id:30} {paper.year}  {paper.title[:50]}")
            print(f"  not_found: {lookup.not_found}")


if __name__ == "__main__":
    asyncio.run(_demo(" ".join(sys.argv[1:]) or "retrieval augmented generation evaluation"))
