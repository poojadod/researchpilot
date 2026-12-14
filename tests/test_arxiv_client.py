"""Tests for servers/arxiv_client.py: queries, XML parsing, lookups and the cache. All offline."""

import httpx
import pytest
import respx

from servers.arxiv_client import ArxivClient, build_query, parse_feed
from servers.cache import PaperCache

# Every arXiv request goes to this host and path; only the query parameters change.
ARXIV = {"host": "export.arxiv.org", "path": "/api/query"}


# --- build_query: plain words become an AND query -------------------------------------


def test_build_query_joins_plain_words_with_and() -> None:
    assert build_query("rag  evaluation") == "all:rag AND all:evaluation"


def test_build_query_keeps_a_quoted_phrase_whole() -> None:
    assert build_query('rag "large language models"') == 'all:rag AND all:"large language models"'


def test_build_query_leaves_arxiv_syntax_alone() -> None:
    assert build_query("ti:transformer AND au:vaswani") == "ti:transformer AND au:vaswani"


def test_build_query_rejects_an_empty_query() -> None:
    with pytest.raises(ValueError, match="empty"):
        build_query("   ")


# --- parse_feed: arXiv's XML becomes Paper objects ------------------------------------


def test_parse_feed_reads_every_field(arxiv_three_papers: str) -> None:
    papers = {paper.id: paper for paper in parse_feed(arxiv_three_papers)}
    assert set(papers) == {"arXiv:1706.03762", "arXiv:1807.00871", "arXiv:2309.15217"}

    attention = papers["arXiv:1706.03762"]
    assert attention.title == "Attention Is All You Need"
    assert attention.authors[0] == "Ashish Vaswani"
    assert len(attention.authors) == 8
    assert attention.year == 2017
    assert attention.venue is None  # no journal reference
    assert attention.abstract is not None
    assert attention.abstract.startswith("The dominant sequence transduction models")
    assert attention.url == "https://arxiv.org/abs/1706.03762"  # no version in the link
    assert attention.source == "arxiv"
    assert attention.citation_count is None  # arXiv doesn't count citations

    # This one has a journal reference, which becomes the venue.
    assert papers["arXiv:1807.00871"].venue == "Nature Nature Communications 9, 2400 (2018)"


def test_parse_feed_collapses_line_breaks_in_titles(arxiv_three_papers: str) -> None:
    for paper in parse_feed(arxiv_three_papers):
        assert "\n" not in paper.title
        assert "  " not in paper.title


def test_parse_feed_skips_arxivs_error_entries(arxiv_error: str) -> None:
    assert parse_feed(arxiv_error) == []


# --- search ---------------------------------------------------------------------------


@respx.mock
async def test_search_sends_the_and_query(arxiv_three_papers: str) -> None:
    route = respx.get(**ARXIV).mock(return_value=httpx.Response(200, text=arxiv_three_papers))
    async with ArxivClient() as client:
        papers = await client.search("rag evaluation", max_results=5)

    sent = route.calls.last.request.url.params
    assert sent["search_query"] == "all:rag AND all:evaluation"
    assert sent["max_results"] == "5"
    assert sent["sortBy"] == "relevance"
    assert len(papers) == 3


@respx.mock
async def test_search_caps_max_results_at_50(arxiv_three_papers: str) -> None:
    route = respx.get(**ARXIV).mock(return_value=httpx.Response(200, text=arxiv_three_papers))
    async with ArxivClient() as client:
        await client.search("rag", max_results=500)
    assert route.calls.last.request.url.params["max_results"] == "50"


# --- retries (the rules themselves are tested in test_retry.py) --------------------------


@respx.mock
async def test_a_busy_arxiv_is_retried_until_it_answers(arxiv_three_papers: str) -> None:
    route = respx.get(**ARXIV).mock(
        side_effect=[httpx.Response(429), httpx.Response(200, text=arxiv_three_papers)]
    )
    async with ArxivClient() as client:
        papers = await client.search("rag")
    assert route.call_count == 2
    assert len(papers) == 3


@respx.mock
async def test_a_silent_arxiv_is_retried_too(arxiv_three_papers: str) -> None:
    route = respx.get(**ARXIV).mock(
        side_effect=[httpx.ReadTimeout("timed out"), httpx.Response(200, text=arxiv_three_papers)]
    )
    async with ArxivClient() as client:
        papers = await client.search("rag")
    assert route.call_count == 2
    assert len(papers) == 3


@respx.mock
async def test_arxiv_gives_up_when_it_stays_busy() -> None:
    # Waits of 3, 6 and 12 s; a fourth wait would start a try after 30 s, so 4 tries in all.
    route = respx.get(**ARXIV).mock(return_value=httpx.Response(503))
    async with ArxivClient() as client:
        with pytest.raises(httpx.HTTPStatusError):
            await client.search("rag")
    assert route.call_count == 4


@respx.mock
async def test_a_bad_request_is_not_retried(arxiv_error: str) -> None:
    route = respx.get(**ARXIV).mock(return_value=httpx.Response(400, text=arxiv_error))
    async with ArxivClient() as client:
        with pytest.raises(httpx.HTTPStatusError):
            await client.search("rag")
    assert route.call_count == 1


# --- get_papers: lookups by id ----------------------------------------------------------


@respx.mock
async def test_get_papers_drops_bad_ids_and_leaves_out_missing_ones(arxiv_three_papers: str) -> None:
    route = respx.get(**ARXIV).mock(return_value=httpx.Response(200, text=arxiv_three_papers))
    async with ArxivClient() as client:
        papers = await client.get_papers(
            ["2309.15217v1", "not-an-id", "2401.99999", "arXiv:1706.03762", "2309.15217"]
        )

    sent = route.calls.last.request.url.params
    # The malformed id and the repeat were dropped before sending; one bad id would
    # otherwise make arXiv fail the whole batch.
    assert sent["id_list"] == "2309.15217,2401.99999,1706.03762"
    # Without max_results arXiv returns at most 10 papers.
    assert sent["max_results"] == "3"
    # In the order asked. 2401.99999 isn't in the reply, so it's left out. The reply also
    # holds 1807.00871, which nobody asked for, so that's left out too.
    assert [paper.id for paper in papers] == ["arXiv:2309.15217", "arXiv:1706.03762"]


async def test_get_papers_with_only_bad_ids_sends_nothing() -> None:
    # No respx here: any real request would fail the test anyway, because there's no network.
    async with ArxivClient() as client:
        assert await client.get_papers(["not-an-id", ""]) == []


# --- the cache --------------------------------------------------------------------------


@respx.mock
async def test_a_repeated_search_is_answered_from_the_cache(
    arxiv_three_papers: str, cache: PaperCache
) -> None:
    route = respx.get(**ARXIV).mock(return_value=httpx.Response(200, text=arxiv_three_papers))
    async with ArxivClient(cache=cache) as client:
        first = await client.search("rag evaluation", max_results=5)
        second = await client.search("rag   evaluation", max_results=5)  # extra spaces: same search
    assert route.call_count == 1
    assert second == first


@respx.mock
async def test_get_papers_fetches_only_ids_the_cache_doesnt_know(
    arxiv_three_papers: str, cache: PaperCache
) -> None:
    route = respx.get(**ARXIV).mock(return_value=httpx.Response(200, text=arxiv_three_papers))
    async with ArxivClient(cache=cache) as client:
        await client.get_papers(["1706.03762", "2401.99999"])
        papers = await client.get_papers(["1706.03762", "2401.99999", "2309.15217"])

    assert route.call_count == 2
    # 1706.03762 was cached as a paper and 2401.99999 as "not found", so only one id is new.
    assert route.calls.last.request.url.params["id_list"] == "2309.15217"
    assert [paper.id for paper in papers] == ["arXiv:1706.03762", "arXiv:2309.15217"]
