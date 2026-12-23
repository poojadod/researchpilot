"""The citation checker's A2A server: how other agents reach the checker over the network.

A2A is the protocol (the rules); a2a-sdk is the library that follows them for us. The
server publishes an agent card, the checker's door sign, at
/.well-known/agent-card.json, and answers the JSON-RPC method SendMessage at /.

One check, start to finish:
1. The pipeline's RemoteA2aAgent sends one message with one text part holding JSON:
   {"review": "...", "sources": [{"n": 1, "id": "arXiv:...", "title": "...", "year": 2021}]}
2. CheckerExecutor opens a task (SUBMITTED), stamps it WORKING, and runs check_citations().
3. It adds the report as an artifact named "verdicts" (one text part holding JSON) and
   stamps the task COMPLETED, even when Claude failed: the report's is_error says so, and
   the pipeline decides what to do. A FAILED task would reach the pipeline as nothing.
4. A message that isn't that JSON gets the task REJECTED, with a message saying why.

Run it from the project folder:  uv run --env-file .env python -m checker.server
"""

import json
import logging
from collections import Counter
from typing import Any

import uvicorn
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Part,
    Task,
    TaskState,
    TaskStatus,
)
from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette

from checker import agent as checker

log = logging.getLogger(__name__)

HOST = "localhost"
PORT = 9000
URL = f"http://{HOST}:{PORT}/"

# What the checker expects and sends back: text that holds JSON. ADK passes only text
# parts on to the next step of a Workflow, so the JSON travels as text, not as a data part.
JSON = "application/json"

AGENT_CARD = AgentCard(
    name="citation_checker",
    description=(
        "Checks every citation in a short literature review against the cited paper's "
        "title and abstract, which it looks up itself."
    ),
    version="0.1.0",
    supported_interfaces=[AgentInterface(url=URL, protocol_binding="JSONRPC", protocol_version="1.0")],
    # One finished reply per check: RemoteA2aAgent passes on only finished answers (D32).
    capabilities=AgentCapabilities(streaming=False),
    default_input_modes=[JSON],
    default_output_modes=[JSON],
    skills=[
        AgentSkill(
            id="verify_citations",
            name="Verify citations",
            description=(
                'Send one text part holding JSON: {"review": "...", "sources": [{"n": 1, '
                '"id": "arXiv:... or DOI:... or CorpusId:...", "title": "...", "year": 2021}]}. '
                "Returns an artifact named verdicts: one verdict per cited claim and paper "
                "(supported, partial, unsupported, not_found or unchecked), with a reason."
            ),
            tags=["citations", "literature review", "fact checking"],
            examples=['{"review": "Retrieval helps code models [1].", "sources": [{"n": 1, ...}]}'],
        )
    ],
)


class Source(BaseModel):
    """One cited paper, as check_draft() lists it."""

    n: int
    id: str = Field(min_length=1)
    title: str
    year: int | None = None


class CheckRequest(BaseModel):
    """What one message to the checker must hold."""

    review: str = Field(min_length=1)
    sources: list[Source] = Field(min_length=1)


EXPECTED = (
    'Send one text part holding JSON: {"review": "...", "sources": '
    '[{"n": 1, "id": "...", "title": "...", "year": 2021}]}, with at least one source.'
)


def read_request(text: str) -> CheckRequest:
    """Turn the message's text into a CheckRequest; ValueError says what's wrong.

    pydantic checks the JSON and its shape in one go: a review that isn't empty, and
    at least one source with a number, an id and a title.
    """
    try:
        return CheckRequest.model_validate_json(text)
    except ValidationError as error:
        raise ValueError(f"{EXPECTED} Problem: {error.errors()[0]['msg']}.") from error


def json_part(data: dict[str, Any]) -> Part:
    """One A2A text part holding `data` as JSON, marked as JSON."""
    return Part(text=json.dumps(data), media_type=JSON)


class CheckerExecutor(AgentExecutor):
    """a2a-sdk's slot for the agent's work: here, one citation check per task."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Run one check and report it on the task, as the steps in this file's notes say.

        a2a-sdk 1.x requires a new task's first event to be the Task itself, so it is
        published first, SUBMITTED, with the incoming message as its history.
        """
        if context.current_task is None:
            await event_queue.enqueue_event(
                Task(
                    id=context.task_id,
                    context_id=context.context_id,
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                    history=[context.message] if context.message else [],
                )
            )
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        try:
            request = read_request(context.get_user_input())
        except ValueError as error:
            log.warning("Rejected a check: %s", error)
            await updater.reject(updater.new_agent_message([Part(text=str(error))]))
            return

        await updater.start_work()
        sources = [source.model_dump() for source in request.sources]
        report = await checker.check_citations(request.review, sources)
        counts = Counter(verdict["verdict"] for verdict in report["verdicts"] or [])
        log.info(
            "Checked %d sources: %s; problems %s; error %s; %s turns, $%s",
            len(sources), dict(counts), report["problems"], report["is_error"],
            report["turns"], report["cost_usd"],
        )
        await updater.add_artifact([json_part(report)], name="verdicts")
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Mark the task canceled. a2a-sdk has already stopped execute(), and with it Claude Code."""
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def build_app() -> Starlette:
    """The web app: the agent card route and the JSON-RPC route, wired to CheckerExecutor.

    DefaultRequestHandler answers SendMessage (and GetTask, CancelTask) and keeps each
    task in InMemoryTaskStore, which forgets them when the server stops.
    """
    handler = DefaultRequestHandler(
        agent_executor=CheckerExecutor(),
        task_store=InMemoryTaskStore(),
        agent_card=AGENT_CARD,
    )
    return Starlette(routes=[*create_agent_card_routes(AGENT_CARD), *create_jsonrpc_routes(handler, "/")])


app = build_app()


def main() -> None:
    """Start the server on port 9000, after checking CHECKER_MODEL is set."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    checker.checker_options()  # refuse to start without a model (and, for the API, a key)
    uvicorn.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
