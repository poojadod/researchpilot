"""Tests for servers/scholar_client.py: ids, JSON to Paper, lookups, retries and the cache. All offline.

The Semantic Scholar replies here are small and hand-written, with made-up abstracts,
because real Semantic Scholar abstracts must not go into the public repo.
"""

import json

import httpx
import pytest
import respx

from servers.cache import PaperCache
from servers.scholar_client import MAX_TRIES, ScholarClient, _to_paper, lookup_id

SEARCH = {"host": "api.semanticscholar.org", "path": "/graph/v1/paper/search"}
BATCH = {"host": "api.semanticscholar.org", "path": "/graph/v1/paper/batch"}

# A paper with an arXiv id, a DOI and a CorpusId: its id should be the arXiv one.
ATTENTION = {
    "paperId": "204e3073870fae3d05bcbc2f6a8e263d9b72e776",
    "externalIds": {"ArXiv": "1706.03762", "DOI": "10.48550/arXiv.1706.03762", "CorpusId": 13756489},
    "url": "https://www.semanticscholar.org/paper/204e3073870fae3d05bcbc2f6a8e263d9b72e776",
    "title": "Attention is All you Need",
    "venue": "Neural Information Processing Systems",
    "year": 2017,
    "citationCount": 208964,
    "authors": [{"authorId": "1", "name": "Ashish Vaswani"}, {"authorId": "2", "name": "Noam Shazeer"}],
    "abstract": "A made-up abstract for testing.",
}

# A journal paper with no arXiv id, an empty venue, no abstract and no url.
JOURNAL_PAPER = {
    "paperId": "abc123",
    "externalIds": {"DOI": "10.1000/ABC.123", "CorpusId": 42},
    "url": None,
    "title": "A Journal Paper",
    "venue": "",
    "year": None,
    "citationCount": 3,
    "authors": [],
    "abstract": None,
}


# --- lookup_id: ids in the form the batch endpoint understands ---------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1706.03762v7", "arXiv:1706.03762"),
        ("https://arxiv.org/abs/1706.03762", "arXiv:1706.03762"),
        ("https://doi.org/10.1000/ABC", "DOI:10.1000/abc"),
        ("10.1000/abc", "DOI:10.1000/abc"),
        ("corpusid:13756489", "CorpusId:13756489"),
        # Semantic Scholar's own ids and junk are sent unchanged; the API answers null for junk.
        ("204e3073870fae3d05bcbc2f6a8e263d9b72e776", "204e3073870fae3d05bcbc2f6a8e263d9b72e776"),
        ("nonsense-id", "nonsense-id"),
    ],
)
def test_lookup_id(raw: str, expected: str) -> None:
    assert lookup_id(raw) == expected


# --- _to_paper: Semantic Scholar's JSON becomes a Paper -------------------------------------


def test_to_paper_reads_every_field() -> None:
    paper = _to_paper(ATTENTION)
    assert paper is not None
    assert paper.id == "arXiv:1706.03762"  # the arXiv id wins over the DOI and CorpusId
    assert paper.authors == ["Ashish Vaswani", "Noam Shazeer"]
    assert paper.year == 2017
    assert paper.venue == "Neural Information Processing Systems"
    assert paper.abstract == "A made-up abstract for testing."
    assert paper.citation_count == 208964
    assert paper.source == "semantic_scholar"


def test_to_paper_fills_gaps_sensibly() -> None:
    paper = _to_paper(JOURNAL_PAPER)
    assert paper is not None
    assert paper.id == "DOI:10.1000/abc.123"  # no arXiv id, so the DOI, lower-cased
    assert paper.venue is None  # "" becomes None
    assert paper.abstract is None
    assert paper.url == "https://www.semanticscholar.org/paper/abc123"  # built from paperId


def test_to_paper_falls_back_to_the_corpus_id() -> None:
    paper = _to_paper(JOURNAL_PAPER | {"externalIds": {"CorpusId": 42}})
    assert paper is not None
    assert paper.id == "CorpusId:42"


# --- search ------------------------------------------------------------------------------


@respx.mock
async def test_search_sends_the_query_fields_and_key() -> None:
    route = respx.get(**SEARCH).mock(
        return_value=httpx.Response(200, json={"total": 1, "offset": 0, "data": [ATTENTION]})
    )
    async with ScholarClient(api_key="test-key") as client:
        papers = await client.search("attention", max_results=3)

    request = route.calls.last.request
    assert request.url.params["query"] == "attention"
    assert request.url.params["limit"] == "3"
    assert "abstract" in request.url.params["fields"]
    assert request.headers["x-api-key"] == "test-key"
    assert [paper.id for paper in papers] == ["arXiv:1706.03762"]


async def test_search_rejects_an_empty_query() -> None:
    async with ScholarClient(api_key="test-key") as client:
        with pytest.raises(ValueError, match="empty"):
            await client.search("  ")


# --- get_papers: batch lookups --------------------------------------------------------------


@respx.mock
async def test_get_papers_pairs_each_answer_with_its_id() -> None:
    # The batch answer is a list in the order of the ids sent, with null where nothing matched.
    route = respx.post(**BATCH).mock(
        return_value=httpx.Response(200, json=[ATTENTION, None, ATTENTION, None])
    )
    async with ScholarClient(api_key="test-key") as client:
        lookup = await client.get_papers(
            ["1706.03762v7", "arXiv:2401.99999", "CorpusId:13756489", "nonsense-id"]
        )

    sent = json.loads(route.calls.last.request.content)
    assert sent["ids"] == ["arXiv:1706.03762", "arXiv:2401.99999", "CorpusId:13756489", "nonsense-id"]
    # Two ids named the same paper; it comes back once.
    assert [paper.id for paper in lookup.papers] == ["arXiv:1706.03762"]
    assert lookup.not_found == ["arXiv:2401.99999", "nonsense-id"]


@respx.mock
async def test_resolve_maps_each_id_as_given_to_its_paper() -> None:
    """Two forms of one paper's id map to the same Paper, so the benchmark can match them."""
    respx.post(**BATCH).mock(return_value=httpx.Response(200, json=[ATTENTION, ATTENTION, None]))
    async with ScholarClient(api_key="test-key") as client:
        answers = await client.resolve(["1706.03762v7", "CorpusId:13756489", "nonsense-id"])
    assert answers["1706.03762v7"].id == answers["CorpusId:13756489"].id == "arXiv:1706.03762"
    assert answers["nonsense-id"] is None


@respx.mock
async def test_a_batch_of_only_unknown_ids_is_not_found_not_an_error() -> None:
    """Semantic Scholar answers 400 "No valid paper ids given" when no id in a batch is known."""
    respx.post(**BATCH).mock(return_value=httpx.Response(400, json={"error": "No valid paper ids given"}))
    async with ScholarClient(api_key="test-key") as client:
        lookup = await client.get_papers(["arXiv:9999.99999", "arXiv:2210.03629"])
    assert lookup.papers == []
    assert lookup.not_found == ["arXiv:9999.99999", "arXiv:2210.03629"]


@respx.mock
async def test_any_other_400_is_still_an_error() -> None:
    respx.post(**BATCH).mock(return_value=httpx.Response(400, json={"error": "Unrecognized field"}))
    async with ScholarClient(api_key="test-key") as client:
        with pytest.raises(httpx.HTTPStatusError):
            await client.get_papers(["arXiv:1706.03762"])


@respx.mock
async def test_get_papers_fetches_only_ids_the_cache_doesnt_know(cache: PaperCache) -> None:
    route = respx.post(**BATCH).mock(
        side_effect=[
            httpx.Response(200, json=[ATTENTION, None]),  # first call: both ids are new
            httpx.Response(200, json=[JOURNAL_PAPER]),  # second call: only the new id
        ]
    )
    async with ScholarClient(api_key="test-key", cache=cache) as client:
        await client.get_papers(["arXiv:1706.03762", "arXiv:2401.99999"])
        lookup = await client.get_papers(["arXiv:1706.03762", "arXiv:2401.99999", "DOI:10.1000/abc.123"])

    assert json.loads(route.calls.last.request.content)["ids"] == ["DOI:10.1000/abc.123"]
    assert [paper.id for paper in lookup.papers] == ["arXiv:1706.03762", "DOI:10.1000/abc.123"]
    assert lookup.not_found == ["arXiv:2401.99999"]  # remembered from the cache


# --- retries (the rules themselves are tested in test_retry.py) ------------------------------


@respx.mock
async def test_429_is_retried_until_it_succeeds() -> None:
    route = respx.get(**SEARCH).mock(
        side_effect=[
            httpx.Response(429),
            httpx.Response(429),
            httpx.Response(200, json={"total": 1, "data": [ATTENTION]}),
        ]
    )
    async with ScholarClient(api_key="test-key") as client:
        papers = await client.search("attention")
    assert route.call_count == 3
    assert [paper.id for paper in papers] == ["arXiv:1706.03762"]


@respx.mock
async def test_gives_up_after_the_last_retry() -> None:
    route = respx.get(**SEARCH).mock(return_value=httpx.Response(429))
    async with ScholarClient(api_key="test-key") as client:
        with pytest.raises(httpx.HTTPStatusError):
            await client.search("attention")
    assert route.call_count == MAX_TRIES  # the first try plus 11 retries


@respx.mock
async def test_a_server_hiccup_is_retried_too() -> None:
    route = respx.get(**SEARCH).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json={"total": 0, "data": []})]
    )
    async with ScholarClient(api_key="test-key") as client:
        assert await client.search("attention") == []
    assert route.call_count == 2


@respx.mock
async def test_no_reply_is_retried_too() -> None:
    # New with servers/retry.py: before it, a timeout failed at once.
    route = respx.get(**SEARCH).mock(
        side_effect=[httpx.ReadTimeout("timed out"), httpx.Response(200, json={"total": 0, "data": []})]
    )
    async with ScholarClient(api_key="test-key") as client:
        assert await client.search("attention") == []
    assert route.call_count == 2


@respx.mock
async def test_a_rejected_key_is_not_retried() -> None:
    # Retrying can't fix a bad key, so 403 fails at once.
    route = respx.get(**SEARCH).mock(return_value=httpx.Response(403))
    async with ScholarClient(api_key="wrong-key") as client:
        with pytest.raises(httpx.HTTPStatusError):
            await client.search("attention")
    assert route.call_count == 1


# --- most_cited: the papers that started a field ----------------------------------------------

BULK = {"host": "api.semanticscholar.org", "path": "/graph/v1/paper/search/bulk"}


@respx.mock
async def test_most_cited_searches_the_phrase_by_citations_then_looks_up_the_top() -> None:
    bulk = respx.get(**BULK).mock(
        return_value=httpx.Response(
            200,
            json={"total": 3, "data": [{"paperId": "p1", "citationCount": 9}, {"paperId": "p2", "citationCount": 5},
                                       {"paperId": "p3", "citationCount": 1}]},
        )
    )
    batch = respx.post(**BATCH).mock(return_value=httpx.Response(200, json=[ATTENTION, JOURNAL_PAPER]))
    async with ScholarClient(api_key="test-key") as client:
        papers = await client.most_cited(' "mixture of experts" ', max_results=2)

    params = bulk.calls.last.request.url.params
    assert params["query"] == '"mixture of experts"'  # one exact phrase, quotes not doubled
    assert params["sort"] == "citationCount:desc"
    assert "abstract" not in params["fields"]  # the bulk reply carries ids only
    assert json.loads(batch.calls.last.request.content)["ids"] == ["p1", "p2"]  # only the top 2
    assert [paper.id for paper in papers] == ["arXiv:1706.03762", "DOI:10.1000/abc.123"]


async def test_most_cited_rejects_an_empty_topic() -> None:
    async with ScholarClient(api_key="test-key") as client:
        with pytest.raises(ValueError, match="empty"):
            await client.most_cited(' "" ')
