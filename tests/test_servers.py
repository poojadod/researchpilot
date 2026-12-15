"""Tests for both MCP servers, through the real MCP protocol but without a subprocess.

mcp's `Client` can connect to a server object directly, in memory. So these tests do the
same handshake, tools/list and tools/call as an agent, while respx fakes arXiv and
Semantic Scholar. Each test starts the server's lifespan afresh.
"""

from pathlib import Path

import httpx
import pytest
import respx
from mcp import Client

from servers import arxiv_server, scholar_client, scholar_server
from servers.cache import PaperCache

ARXIV = {"host": "export.arxiv.org", "path": "/api/query"}
SCHOLAR_SEARCH = {"host": "api.semanticscholar.org", "path": "/graph/v1/paper/search"}


@pytest.fixture(autouse=True)
def temporary_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Make both servers open a temporary cache, not the real .cache/papers.sqlite.

    The lifespans call PaperCache() by name, so swapping that name in each server's module
    is enough.
    """
    def open_temporary_cache() -> PaperCache:
        return PaperCache(tmp_path / "papers.sqlite")

    monkeypatch.setattr(arxiv_server, "PaperCache", open_temporary_cache)
    monkeypatch.setattr(scholar_server, "PaperCache", open_temporary_cache)


async def test_arxiv_tools_are_listed_as_the_llm_sees_them() -> None:
    async with Client(arxiv_server.server) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    assert set(tools) == {"search_arxiv", "get_arxiv_papers"}
    search = tools["search_arxiv"]
    # ctx is filled in by MCP, so the LLM must never see it as an input.
    assert set(search.input_schema["properties"]) == {"query", "max_results"}
    assert search.input_schema["required"] == ["query"]
    assert search.output_schema is not None
    assert search.annotations is not None and search.annotations.read_only_hint is True


@respx.mock
async def test_get_arxiv_papers_reports_ids_not_found(arxiv_three_papers: str) -> None:
    respx.get(**ARXIV).mock(return_value=httpx.Response(200, text=arxiv_three_papers))
    async with Client(arxiv_server.server) as client:
        result = await client.call_tool(
            "get_arxiv_papers", {"ids": ["1706.03762v7", "2401.99999", "not-an-id"]}
        )

    assert not result.is_error
    assert result.structured_content is not None
    assert [paper["id"] for paper in result.structured_content["papers"]] == ["arXiv:1706.03762"]
    # Both reported exactly as they were given.
    assert result.structured_content["not_found"] == ["2401.99999", "not-an-id"]


async def test_an_empty_query_is_a_clear_tool_error() -> None:
    async with Client(arxiv_server.server) as client:
        result = await client.call_tool("search_arxiv", {"query": "   "})
    assert result.is_error
    assert "the search query is empty" in result.content[0].text


@respx.mock
async def test_an_arxiv_outage_is_a_clear_tool_error() -> None:
    respx.get(**ARXIV).mock(return_value=httpx.Response(503))
    async with Client(arxiv_server.server) as client:
        result = await client.call_tool("search_arxiv", {"query": "rag"})
    assert result.is_error
    assert "arXiv is having server trouble (HTTP 503), even after retrying" in result.content[0].text


@respx.mock
async def test_scholar_says_busy_after_its_retries_and_sends_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("S2_API_KEY", "test-key")
    route = respx.get(**SCHOLAR_SEARCH).mock(return_value=httpx.Response(429))
    async with Client(scholar_server.server) as client:
        result = await client.call_tool("search_scholar", {"query": "attention"})

    assert result.is_error
    assert "Semantic Scholar is busy" in result.content[0].text
    assert route.call_count == scholar_client.MAX_TRIES  # the first try plus 11 retries
    assert route.calls.last.request.headers["x-api-key"] == "test-key"
