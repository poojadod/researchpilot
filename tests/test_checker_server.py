"""Tests for the checker's A2A server (checker/server.py), all offline.

The app runs in-process through httpx's ASGITransport, so no port is opened, and
check_citations is replaced by a fake, so Claude is never called.
"""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from checker import agent as checker
from checker import server

SOURCES = [{"n": 1, "id": "arXiv:2101.00001", "title": "Retrieval for code", "year": 2021}]
REPORT = {
    "verdicts": [{"n": 1, "claim": "Retrieval helps code models", "verdict": "supported", "reason": "r"}],
    "problems": [],
    "is_error": False,
    "stop": "success",
    "reply": "Done.",
    "turns": 2,
    "cost_usd": 0.0021,
}


@pytest.fixture
def checked(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[dict[str, Any]]]]:
    """Replace check_citations with a fake that returns REPORT; lists what it was given."""
    calls: list[tuple[str, list[dict[str, Any]]]] = []

    async def fake_check(review: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
        calls.append((review, sources))
        return REPORT

    monkeypatch.setattr(checker, "check_citations", fake_check)
    return calls


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """An HTTP client wired straight to the app, with no network."""
    transport = httpx.ASGITransport(app=server.build_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://checker") as http:
        yield http


async def send(client: httpx.AsyncClient, text: str, version: str = "1.0") -> dict[str, Any]:
    """Send one A2A SendMessage with one text part, as RemoteA2aAgent does; return the reply."""
    rpc = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "SendMessage",
        "params": {"message": {"messageId": "m1", "role": "ROLE_USER", "parts": [{"text": text}]}},
    }
    reply = await client.post("/", json=rpc, headers={"A2A-Version": version})
    assert reply.status_code == 200
    return reply.json()


async def test_the_agent_card_advertises_one_skill(client: httpx.AsyncClient) -> None:
    card = (await client.get("/.well-known/agent-card.json")).json()
    assert card["name"] == "citation_checker"
    assert [skill["id"] for skill in card["skills"]] == ["verify_citations"]
    assert card["supportedInterfaces"] == [
        {"url": "http://localhost:9000/", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}
    ]
    assert card["capabilities"].get("streaming", False) is False  # one finished reply (D32)


async def test_a_check_completes_with_the_verdicts_as_json(client: httpx.AsyncClient, checked: list) -> None:
    body = {"review": "Retrieval helps code models [1].", "sources": SOURCES}
    task = (await send(client, json.dumps(body)))["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    [artifact] = task["artifacts"]
    assert artifact["name"] == "verdicts"
    [part] = artifact["parts"]
    assert part["mediaType"] == "application/json"
    assert json.loads(part["text"]) == REPORT
    assert checked == [("Retrieval helps code models [1].", SOURCES)]


async def test_a_failed_claude_run_still_completes_with_its_report(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = REPORT | {"verdicts": None, "is_error": True, "reply": "API Error: Connection refused"}

    async def fake_check(review: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
        return failed

    monkeypatch.setattr(checker, "check_citations", fake_check)
    body = {"review": "Claim [1].", "sources": SOURCES}
    task = (await send(client, json.dumps(body)))["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"  # the report says it failed
    assert json.loads(task["artifacts"][0]["parts"][0]["text"])["is_error"] is True


@pytest.mark.parametrize(
    "text",
    [
        "Please check my review.",  # not JSON
        json.dumps({"review": "Claim [1]."}),  # no sources
        json.dumps({"review": "Claim [1].", "sources": []}),  # nothing to check
        json.dumps({"review": "", "sources": SOURCES}),  # empty review
        json.dumps({"review": "Claim [1].", "sources": [{"n": 1, "title": "T"}]}),  # source without an id
    ],
)
async def test_a_message_that_isnt_a_check_is_rejected(client: httpx.AsyncClient, checked: list, text: str) -> None:
    task = (await send(client, text))["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_REJECTED"
    assert "Send one text part holding JSON" in task["status"]["message"]["parts"][0]["text"]
    assert checked == []  # Claude is never asked


async def test_a_request_without_the_version_header_is_refused(client: httpx.AsyncClient, checked: list) -> None:
    """No A2A-Version header means the old 0.3 protocol, which this server doesn't speak."""
    rpc = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": {}}}
    reply = (await client.post("/", json=rpc)).json()
    assert "not supported" in reply["error"]["message"]
    assert checked == []
