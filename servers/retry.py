"""Retrying HTTP requests that fail for reasons that pass: a busy API, a server error, or no reply.

Both HTTP clients send every request through `send_with_retries`: `ArxivClient._get()` and
`ScholarClient._request()`. The rules:

- Retry when the API answers a status in RETRY_STATUSES (429 "too many requests", or a 5xx
  server error), or doesn't answer at all (httpx.TransportError: a timeout, or no connection).
- Never retry anything else, such as 400 (bad request) or 403 (bad key): retrying can't fix it.
- Before each retry, wait longer than the time before ("exponential backoff"), plus a little at
  random ("jitter"). A client can cap how long the wait grows (`longest_wait`).
- Stop after MAX_TRIES tries (a client can allow more, `max_tries`), or when the next try
  would start more than START_DEADLINE_SECONDS after the first. Each try waits at most REQUEST_TIMEOUT_SECONDS for a reply (the clients
  pass it to httpx), so a call always ends within about 45 s. That's before ADK's
  McpToolset stops waiting for the tool, at 60 s (TOOL_TIMEOUT_SECONDS in
  agents/researchpilot/tools.py).
"""

import logging
import random
from asyncio import sleep
from collections.abc import Awaitable, Callable
from time import monotonic

import httpx

# `sleep` and `monotonic` are imported by name, rather than used as asyncio.sleep and
# time.monotonic, so the tests can swap in a fake clock for this file alone (tests/conftest.py).

# Messages from this file go through Python's logging, which the MCP servers send to stderr.
log = logging.getLogger(__name__)

# Answers worth retrying: 429 (too many requests) and the server-side errors that pass.
RETRY_STATUSES = {429, 500, 502, 503, 504}

# At most this many tries in all, unless a client asks for more: the first one plus up to 4 retries.
MAX_TRIES = 5

# No new try starts later than this many seconds after the first try began.
START_DEADLINE_SECONDS = 30.0

# How long one try may wait for a reply. Both clients give it to httpx.AsyncClient(timeout=...).
# A normal answer takes under 2 seconds.
REQUEST_TIMEOUT_SECONDS = 15.0

# The longest wait we accept from a Retry-After header, and the longest a doubling wait grows.
MAX_WAIT_SECONDS = 30.0


def retry_delay(
    response: httpx.Response | None,
    attempt: int,
    first_wait: float,
    longest_wait: float = MAX_WAIT_SECONDS,
) -> float:
    """Work out how long to wait before the next try, after failed try number `attempt` (from 0).

    If the reply has a Retry-After header with a number of seconds, follow it, up to
    MAX_WAIT_SECONDS. Otherwise wait `first_wait`, doubled after every failed try but never
    more than `longest_wait` (for first_wait=3: 3, 6, 12 s; for first_wait=1 and
    longest_wait=2: 1, 2, 2, 2 s), plus up to half a second at random, so clients that
    failed at the same moment don't all retry at the same moment too. `response` is None
    when there was no reply at all.
    """
    retry_after = response.headers.get("Retry-After", "") if response is not None else ""
    if retry_after.isdigit():
        return min(float(retry_after), MAX_WAIT_SECONDS)
    return min(first_wait * 2**attempt, longest_wait) + random.uniform(0, 0.5)


async def send_with_retries(
    send: Callable[[], Awaitable[httpx.Response]],
    *,
    service: str,
    first_wait: float,
    longest_wait: float = MAX_WAIT_SECONDS,
    max_tries: int = MAX_TRIES,
) -> httpx.Response:
    """Call `send()` until it gets an answer worth returning, and return that answer.

    `send` makes one try: the client's own function that waits its turn with the rate
    limiter, then sends one HTTP request. `service` names the API in log messages, such as
    "arXiv". `first_wait` is the wait before the first retry, in seconds; `longest_wait`
    caps how long the wait grows, and `max_tries` how many tries are allowed. The
    START_DEADLINE_SECONDS limit holds whatever they are.

    Returns the first reply whose status is a success. Raises httpx.HTTPStatusError at once
    for a status that retrying can't fix. Once the retries are used up, it raises the last
    failure: httpx.HTTPStatusError if the API kept answering 429 or 5xx, or
    httpx.TransportError if the last try got no reply.
    """
    started = monotonic()
    for attempt in range(max_tries):
        response: httpx.Response | None = None
        no_reply: httpx.TransportError | None = None
        try:
            response = await send()
        except httpx.TransportError as exc:  # a timeout, or no connection at all
            no_reply = exc

        if response is not None and response.status_code not in RETRY_STATUSES:
            # Success is returned; an error such as 400 or 403 raises here, with no retry.
            response.raise_for_status()
            return response

        # This try failed in a way that may pass. Retry, unless the tries or the time are used up.
        failure = f"HTTP {response.status_code}" if response is not None else type(no_reply).__name__
        delay = retry_delay(response, attempt, first_wait, longest_wait)
        elapsed = monotonic() - started
        if attempt + 1 == max_tries or elapsed + delay > START_DEADLINE_SECONDS:
            log.warning("%s: %s; giving up after %d tries in %.0f s", service, failure, attempt + 1, elapsed)
            if response is not None:
                response.raise_for_status()  # raises: the status is 429 or 5xx
            assert no_reply is not None  # with no response, there's always a TransportError
            raise no_reply
        log.warning(
            "%s: %s; try %d of %d in %.1f s", service, failure, attempt + 2, max_tries, delay
        )
        await sleep(delay)
    raise AssertionError("unreachable: the last try either returns or raises")
