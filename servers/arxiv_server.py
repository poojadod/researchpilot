"""The arXiv MCP server: two tools, `search_arxiv` and `get_arxiv_papers`, over stdio.

Agents start this file themselves as a child process and talk to it through stdin and
stdout. Run by hand, it just sits waiting for an MCP client:

    uv run python -m servers.arxiv_server
"""

import logging
import sys
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Annotated

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from servers.arxiv_client import ArxivClient
from servers.cache import PaperCache
from servers.paper import Paper, PaperLookup, make_id
from servers.retry import RETRY_STATUSES

# stdout carries the MCP messages, so a stray print() would corrupt them.
# Every log line goes to stderr instead.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
log = logging.getLogger("arxiv_server")


@asynccontextmanager
async def lifespan(server: MCPServer) -> AsyncIterator[ArxivClient]:
    """Create one ArxivClient (with the paper cache) when the server starts; close both when it stops.

    Every tool call shares this one client, so they also share its rate limiter:
    two calls at the same moment still keep arXiv's one-request-every-3-seconds rule.
    """
    # The cache is opened once too, and closed when the server stops.
    with PaperCache() as cache:
        async with ArxivClient(cache=cache) as client:
            yield client


server = MCPServer(
    "arxiv",
    # Sent to the client during the handshake; the host may show it to the LLM.
    instructions=(
        "Search arXiv and look up arXiv papers by id. Every paper comes back with an id "
        "such as arXiv:1706.03762; cite papers by that id."
    ),
    lifespan=lifespan,
)

# Hints for the host: both tools only read (they change nothing anywhere), and they
# reach an outside service whose answers can change over time.
READ_ONLY_WEB = ToolAnnotations(read_only_hint=True, open_world_hint=True)


def _client(ctx: Context) -> ArxivClient:
    """Return the shared ArxivClient that lifespan() created."""
    return ctx.request_context.lifespan_context


@contextmanager
def _explain_errors() -> Iterator[None]:
    """Turn the failures we expect into a ToolError, whose message the LLM sees and can act on.

    MCP hides the message of any other exception from the client (it could leak internals)
    and only says "Error executing tool"; the full traceback still goes to stderr.
    """
    try:
        yield
    except ValueError as exc:  # e.g. an empty search query
        raise ToolError(str(exc)) from exc
    except httpx.HTTPStatusError as exc:  # an error status; 429 and 5xx were retried first
        status = exc.response.status_code
        if status in RETRY_STATUSES:
            # Models retry a failed tool at once, whatever the message says, so it says
            # plainly that the waiting and retrying have already been done.
            problem = "is busy" if status == 429 else "is having server trouble"
            message = (
                f"arXiv {problem} (HTTP {status}), even after retrying; "
                "calling again right away won't help"
            )
        else:
            message = f"arXiv answered HTTP {status}"
        raise ToolError(message) from exc
    except httpx.TransportError as exc:  # no reply (a timeout, or no connection), even after retrying
        raise ToolError(
            f"couldn't reach arXiv ({type(exc).__name__}), even after retrying; "
            "calling again right away won't help"
        ) from exc


# The docstrings and Field descriptions below are what the LLM reads to decide
# when and how to call each tool, so they're written for it.


@server.tool(annotations=READ_ONLY_WEB)
async def search_arxiv(
    query: Annotated[
        str,
        Field(
            description=(
                "Plain words that must all appear, e.g. 'retrieval augmented generation "
                "evaluation'; a \"quoted phrase\"; or arXiv syntax such as "
                "'ti:transformer AND au:vaswani'"
            )
        ),
    ],
    ctx: Context,
    max_results: Annotated[int, Field(description="How many papers to return, 1 to 50")] = 10,
) -> list[Paper]:
    """Search arXiv for papers, most relevant first.

    Each paper has an id (e.g. arXiv:1706.03762), title, authors, year, venue, abstract and url.
    arXiv ranks famous older papers poorly: if a well-known paper is missing, search for its
    exact title in quotes.
    """
    log.info("search_arxiv query=%r max_results=%d", query, max_results)
    with _explain_errors():
        return await _client(ctx).search(query, max_results)


@server.tool(annotations=READ_ONLY_WEB)
async def get_arxiv_papers(
    ids: Annotated[
        list[str],
        Field(
            description=(
                "arXiv ids in any common form, e.g. '1706.03762', '1706.03762v7', "
                "'arXiv:1706.03762' or 'https://arxiv.org/abs/1706.03762'"
            )
        ),
    ],
    ctx: Context,
) -> PaperLookup:
    """Look up arXiv papers by id, many at once.

    Returns the papers found, in the order given, and not_found: the ids that match no
    arXiv paper or aren't valid arXiv ids. A cited id in not_found means the citation
    points to a paper that doesn't exist on arXiv.
    """
    log.info("get_arxiv_papers ids=%d", len(ids))
    with _explain_errors():
        papers = await _client(ctx).get_papers(ids)

    # The client leaves missing papers out, so work out which of the ids asked for
    # have no paper. They're reported as given, so the caller recognises them.
    found = {paper.id for paper in papers}
    not_found: list[str] = []
    for raw in ids:
        try:
            missing = make_id(arxiv=raw) not in found
        except ValueError:
            missing = True  # not a valid arXiv id at all
        if missing and raw not in not_found:
            not_found.append(raw)
    return PaperLookup(papers=papers, not_found=not_found)


if __name__ == "__main__":
    # stdio is the default transport: MCP messages in on stdin, out on stdout.
    server.run()
