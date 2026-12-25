"""The Semantic Scholar MCP server: `search_scholar`, `search_scholar_classics` and `get_scholar_papers`, over stdio.

Agents start this file themselves as a child process. It reads the API key from the
S2_API_KEY environment variable. A stdio server starts with almost no environment
variables, even if its parent has them, so whoever starts it must pass S2_API_KEY
explicitly (step 2.3 does this for ADK). Run by hand, it just waits for an MCP client:

    uv run --env-file .env python -m servers.scholar_server
"""

import logging
import os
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

from servers.cache import PaperCache
from servers.paper import Paper, PaperLookup
from servers.retry import RETRY_STATUSES
from servers.scholar_client import ScholarClient
from servers.scholar_replay import ReplayScholarClient

# stdout carries the MCP messages, so a stray print() would corrupt them.
# Every log line goes to stderr instead.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
# httpx logs every request at INFO. Keep only its warnings, so our own lines stand out.
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("scholar_server")


def replaying() -> bool:
    """Whether SCHOLAR_REPLAY asks for recorded papers instead of the live site (step 6.3)."""
    return os.environ.get("SCHOLAR_REPLAY", "").strip().lower() in {"1", "true", "yes"}


@asynccontextmanager
async def lifespan(server: MCPServer) -> AsyncIterator[ScholarClient | ReplayScholarClient]:
    """Create one ScholarClient (with the paper cache) when the server starts; close both when it stops.

    Every tool call shares this one client, so they also share its rate limiter:
    all calls together stay at one request per second.

    With SCHOLAR_REPLAY=1 the tools answer from recorded papers instead
    (servers/scholar_replay.py), with no network: the CI eval.
    """
    if replaying():
        log.info("answering from recorded papers (SCHOLAR_REPLAY)")
        yield ReplayScholarClient()
        return
    # The cache is opened once too, and closed when the server stops.
    with PaperCache() as cache:
        async with ScholarClient(cache=cache) as client:
            yield client


server = MCPServer(
    "semantic_scholar",
    # Sent to the client during the handshake; the host may show it to the LLM.
    instructions=(
        "Search Semantic Scholar and look up papers by id. Results include citation counts. "
        "Every paper comes back with an id such as arXiv:1706.03762, DOI:10.18653/v1/... or "
        "CorpusId:215416146; cite papers by that id."
    ),
    lifespan=lifespan,
)

# Hints for the host: both tools only read (they change nothing anywhere), and they
# reach an outside service whose answers can change over time.
READ_ONLY_WEB = ToolAnnotations(read_only_hint=True, open_world_hint=True)


def _client(ctx: Context) -> ScholarClient | ReplayScholarClient:
    """Return the shared ScholarClient that lifespan() created."""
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
        if status == 403:
            message = "Semantic Scholar rejected the API key (HTTP 403)"
        elif status in RETRY_STATUSES:
            # Models retry a failed tool at once, whatever the message says, so it says
            # plainly that the waiting and retrying have already been done.
            problem = "is busy" if status == 429 else "is having server trouble"
            message = (
                f"Semantic Scholar {problem} (HTTP {status}), even after retrying; "
                "calling again right away won't help"
            )
        else:
            message = f"Semantic Scholar answered HTTP {status}"
        raise ToolError(message) from exc
    except httpx.TransportError as exc:  # no reply (a timeout, or no connection), even after retrying
        raise ToolError(
            f"couldn't reach Semantic Scholar ({type(exc).__name__}), even after retrying; "
            "calling again right away won't help"
        ) from exc


# The docstrings and Field descriptions below are what the LLM reads to decide
# when and how to call each tool, so they're written for it.


@server.tool(annotations=READ_ONLY_WEB)
async def search_scholar(
    query: Annotated[
        str,
        Field(
            description=(
                "Plain text, e.g. 'retrieval augmented generation evaluation'. "
                "There is no special search syntax."
            )
        ),
    ],
    ctx: Context,
    max_results: Annotated[int, Field(description="How many papers to return, 1 to 50")] = 10,
) -> list[Paper]:
    """Search Semantic Scholar for papers, most relevant first.

    Covers all publishers, not only arXiv, and gives each paper's citation_count, which
    helps pick well-known papers. Some papers have no abstract (abstract is null).
    """
    log.info("search_scholar query=%r max_results=%d", query, max_results)
    with _explain_errors():
        return await _client(ctx).search(query, max_results)


@server.tool(annotations=READ_ONLY_WEB)
async def search_scholar_classics(
    topic: Annotated[
        str,
        Field(
            description=(
                "The topic as the exact phrase papers use for it, 1 to 4 words, "
                "e.g. 'speculative decoding'. Matched as a whole phrase."
            )
        ),
    ],
    ctx: Context,
    max_results: Annotated[int, Field(description="How many papers to return, 1 to 50")] = 15,
) -> list[Paper]:
    """Find the most-cited papers that use this exact phrase, most cited first.

    Use it to find the papers that started or defined a field, which a normal search
    often misses because newer papers match the words better. Some results only mention
    the phrase in passing (a big model's technical report, say), so check each one.
    """
    log.info("search_scholar_classics topic=%r max_results=%d", topic, max_results)
    with _explain_errors():
        return await _client(ctx).most_cited(topic, max_results)


@server.tool(annotations=READ_ONLY_WEB)
async def get_scholar_papers(
    ids: Annotated[
        list[str],
        Field(
            description=(
                "Paper ids in any common form: arXiv ids ('1706.03762' or 'arXiv:1706.03762'), "
                "DOIs ('DOI:10.18653/v1/2020.acl-main.1' or a doi.org link) or "
                "CorpusIds ('CorpusId:13756489')"
            )
        ),
    ],
    ctx: Context,
) -> PaperLookup:
    """Look up papers by id on Semantic Scholar, many at once.

    Returns the papers found, in the order given (one copy if two ids name the same paper),
    and not_found: the ids that match no paper. A cited id in not_found means the citation
    points to a paper that doesn't exist.
    """
    log.info("get_scholar_papers ids=%d", len(ids))
    with _explain_errors():
        # The client already pairs each answer with its id, so it returns the PaperLookup.
        return await _client(ctx).get_papers(ids)


if __name__ == "__main__":
    # stdio is the default transport: MCP messages in on stdin, out on stdout.
    server.run()
