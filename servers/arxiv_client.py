"""A plain async client for the arXiv API: search for papers, and fetch papers by id.

There's no MCP here yet; step 1.4 wraps these methods as MCP tools.
arXiv replies in Atom, an XML format, so this file also parses that XML into `Paper` objects.

Try it by hand:  uv run python -m servers.arxiv_client "retrieval augmented generation"
"""

import asyncio
import logging
import re
import sys
import xml.etree.ElementTree as ET
from typing import Self

import httpx

from servers.cache import PaperCache
from servers.paper import Paper, arxiv_id, make_id
from servers.rate_limit import RateLimiter
from servers.retry import REQUEST_TIMEOUT_SECONDS, send_with_retries

# Messages from this file go through Python's logging, which the MCP server sends to stderr.
log = logging.getLogger(__name__)

API_URL = "https://export.arxiv.org/api/query"

# arXiv asks API users to send at most one request every 3 seconds.
MIN_SECONDS_BETWEEN_REQUESTS = 3.0

# When arXiv is busy or silent, the first retry waits this long, then 6 and 12 s
# (see servers/retry.py). It matches arXiv's 3-second gap.
FIRST_RETRY_WAIT_SECONDS = 3.0

# The most results one search may ask for, to keep replies small and fast.
MAX_SEARCH_RESULTS = 50

# How many ids to fetch in one request; a longer list is split into several requests.
IDS_PER_REQUEST = 50

# XML tags in arXiv's reply carry a namespace (a URL that says which vocabulary they
# come from). ElementTree needs these short prefixes to find them, e.g. "atom:title".
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

# Signs that a query is already written in arXiv's own syntax, such as
# 'ti:transformer AND au:vaswani'. Such queries are sent unchanged.
_ARXIV_SYNTAX = re.compile(r"\b(ti|au|abs|co|jr|cat|rn|id|all):|\b(AND|OR|ANDNOT)\b")

# Splits a query into words, keeping "quoted phrases" together as one piece.
_WORDS_AND_PHRASES = re.compile(r'"[^"]+"|\S+')


def build_query(text: str) -> str:
    """Turn a plain query into arXiv syntax that matches papers containing every word.

    arXiv joins plain words with OR, so 'retrieval augmented generation evaluation'
    matched 1.2 million papers. Joining them with AND matched about 4,300, much closer
    to what was meant. A "quoted phrase" stays one piece.

    'rag "large language models"'  ->  'all:rag AND all:"large language models"'

    A query already in arXiv's syntax is returned unchanged.
    """
    text = text.strip()
    if not text:
        raise ValueError("the search query is empty")
    if _ARXIV_SYNTAX.search(text):
        return text
    return " AND ".join(f"all:{piece}" for piece in _WORDS_AND_PHRASES.findall(text))


def _clean(text: str | None) -> str:
    """Collapse the line breaks and runs of spaces arXiv puts inside titles and abstracts."""
    return " ".join((text or "").split())


def _entry_to_paper(entry: ET.Element) -> Paper:
    """Turn one <entry> element (one paper) from arXiv's reply into a `Paper`."""
    # <id> holds a URL with a version, e.g. http://arxiv.org/abs/1706.03762v7.
    bare_id = arxiv_id(entry.findtext("atom:id", default="", namespaces=NS))
    # <published> is the first version's date, e.g. 2017-06-12T17:57:34Z; we keep the year.
    published = entry.findtext("atom:published", default="", namespaces=NS)
    return Paper(
        id=make_id(arxiv=bare_id),
        title=_clean(entry.findtext("atom:title", namespaces=NS)),
        # Each author is an <author> element with a <name> inside.
        authors=[
            _clean(author.findtext("atom:name", namespaces=NS))
            for author in entry.findall("atom:author", NS)
        ],
        year=int(published[:4]) if published[:4].isdigit() else None,
        # <arxiv:journal_ref> appears only when the paper was also published
        # in a journal or conference, so most preprints get None.
        venue=_clean(entry.findtext("arxiv:journal_ref", namespaces=NS)) or None,
        # arXiv calls the abstract <summary>.
        abstract=_clean(entry.findtext("atom:summary", namespaces=NS)) or None,
        # A link without a version always shows the newest version.
        url=f"https://arxiv.org/abs/{bare_id}",
        source="arxiv",
        # arXiv doesn't count citations; Semantic Scholar does.
        citation_count=None,
    )


def parse_feed(xml_text: str) -> list[Paper]:
    """Parse a whole arXiv reply (an Atom feed) into a list of `Paper`s.

    The reply is one <feed> holding one <entry> per paper. arXiv reports some problems
    as a fake entry whose <id> points to its error page; those are skipped.
    """
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.findall("atom:entry", NS):
        entry_id = entry.findtext("atom:id", default="", namespaces=NS)
        if "/api/errors" in entry_id:
            continue
        papers.append(_entry_to_paper(entry))
    return papers


class ArxivClient:
    """Talks to the arXiv API, sending at most one request every 3 seconds and retrying when it's busy.

    Use it with 'async with', so its connection is closed afterwards:

        async with ArxivClient() as client:
            papers = await client.search("retrieval augmented generation")
    """

    def __init__(
        self, http: httpx.AsyncClient | None = None, cache: PaperCache | None = None
    ) -> None:
        """Set up the HTTP connection, the rate limiter and, if given, the cache.

        Tests can pass in their own httpx client; otherwise one is created here.
        Without a cache, every call goes to arXiv.
        """
        self._cache = cache
        # Only close the HTTP client on exit if we created it ourselves.
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(
            # How long one try waits for arXiv's reply before it counts as "no reply".
            timeout=REQUEST_TIMEOUT_SECONDS,
            # A plain name that says what's calling, with no personal details.
            headers={"User-Agent": "researchpilot/0.1"},
        )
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

    async def _get(self, params: dict[str, str | int]) -> str:
        """Send one request to arXiv and return the reply's text, retrying if arXiv is busy or silent.

        Every try, retries included, waits its turn with the rate limiter first. See
        servers/retry.py for when it retries and when it gives up. Raises
        httpx.HTTPStatusError for an error status (at once if retrying can't fix it), or
        httpx.TransportError if arXiv never answered.
        """

        async def one_try() -> httpx.Response:
            """Wait for our turn, then send the request once."""
            await self._limiter.wait()
            return await self._http.get(API_URL, params=params)

        response = await send_with_retries(one_try, service="arXiv", first_wait=FIRST_RETRY_WAIT_SECONDS)
        return response.text

    async def search(self, query: str, max_results: int = 10) -> list[Paper]:
        """Search arXiv and return up to `max_results` papers, most relevant first.

        `query` can be plain words, which must all appear, or arXiv's own syntax.
        """
        # Keep the number of results between 1 and MAX_SEARCH_RESULTS.
        max_results = max(1, min(max_results, MAX_SEARCH_RESULTS))
        search_query = build_query(query)

        # Answer from the cache if this exact search was made in the last week.
        if self._cache and (saved := self._cache.get_search("arxiv", search_query, max_results)) is not None:
            log.info("arXiv search answered from the cache")
            return saved

        xml_text = await self._get(
            {
                "search_query": search_query,
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
            }
        )
        papers = parse_feed(xml_text)
        if self._cache:
            self._cache.put_search("arxiv", search_query, max_results, papers)
        return papers

    async def get_papers(self, ids: list[str]) -> list[Paper]:
        """Fetch papers by their arXiv ids, many per request, in the order given.

        Ids may come in any form (e.g. '1706.03762v7' or 'arXiv:1706.03762'). Papers that
        aren't found, and ids that are malformed, are simply left out of the result:
        the caller can compare what it asked for with what came back.
        """
        # Put every id in its bare form, drop malformed ones and repeats, and keep the order.
        wanted: list[str] = []
        for raw in ids:
            try:
                bare = arxiv_id(raw)
            except ValueError:
                # One malformed id would make arXiv reject the whole request (HTTP 400),
                # so it's dropped here instead.
                continue
            if bare not in wanted:
                wanted.append(bare)

        # Take what the cache already knows; only the rest goes to arXiv.
        found: dict[str, Paper] = {}
        to_fetch: list[str] = []
        for bare in wanted:
            cached, paper = self._cache.get_lookup("arxiv", bare) if self._cache else (False, None)
            if not cached:
                to_fetch.append(bare)
            elif paper is not None:
                found[paper.id] = paper
            # (cached and paper is None): known not to exist, so it stays out of `found`.
        if self._cache:
            log.info("arXiv lookup: %d from the cache, %d to fetch", len(wanted) - len(to_fetch), len(to_fetch))

        for start in range(0, len(to_fetch), IDS_PER_REQUEST):
            batch = to_fetch[start : start + IDS_PER_REQUEST]
            # max_results must be set: without it arXiv returns at most 10 papers.
            xml_text = await self._get({"id_list": ",".join(batch), "max_results": len(batch)})
            for paper in parse_feed(xml_text):
                found[paper.id] = paper
            # Save each id of this batch: its paper, or None if arXiv left it out.
            if self._cache:
                for bare in batch:
                    self._cache.put_lookup("arxiv", bare, found.get(make_id(arxiv=bare)))

        # arXiv silently leaves out ids it doesn't know, so look each one up.
        return [found[make_id(arxiv=bare)] for bare in wanted if make_id(arxiv=bare) in found]


async def _demo(query: str) -> None:
    """Run one search and one id lookup, and print the results, to try the client by hand.

    It uses the real cache, so a second run is answered from it.
    """
    # Show the client's cache messages (on stderr) while trying it out.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="  [log] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # The cache is a plain 'with' (a file); the client is an 'async with' (a network connection).
    with PaperCache() as cache:
        async with ArxivClient(cache=cache) as client:
            print(f"Search: {query!r}  (sent as {build_query(query)!r})")
            for paper in await client.search(query, max_results=5):
                print(f"  {paper.id:22} {paper.year}  {paper.title[:70]}")

            asked = ["1706.03762v7", "arXiv:2309.15217", "2401.99999", "not-an-id"]
            print(f"\nFetch by id: {asked}")
            papers = await client.get_papers(asked)
            for paper in papers:
                print(f"  {paper.id:22} {paper.year}  {paper.title[:70]}")
            print(f"  ({len(asked) - len(papers)} not found or malformed)")


if __name__ == "__main__":
    asyncio.run(_demo(" ".join(sys.argv[1:]) or "retrieval augmented generation evaluation"))
