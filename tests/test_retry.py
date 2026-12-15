"""Tests for servers/retry.py: what gets retried, how long each wait is, and when it gives up.

All offline. The `clock` fixture (tests/conftest.py) is a fake clock: waits take no real
time, and each test can check the waits the retry code asked for.
"""

import httpx
import pytest
from conftest import FakeClock

from servers.retry import MAX_TRIES, retry_delay, send_with_retries

REQUEST = httpx.Request("GET", "https://api.example.org/papers")


def reply(status: int, headers: dict[str, str] | None = None) -> httpx.Response:
    """A fake HTTP reply. It's tied to a request, which raise_for_status() needs."""
    return httpx.Response(status, headers=headers, request=REQUEST)


def no_reply() -> httpx.ReadTimeout:
    """The error httpx raises when a reply doesn't come within the timeout."""
    return httpx.ReadTimeout("timed out", request=REQUEST)


class FakeAPI:
    """Stands in for one API. Each try gets the next outcome in the list; the last one repeats."""

    def __init__(
        self,
        *outcomes: httpx.Response | Exception,
        clock: FakeClock | None = None,
        seconds_per_try: float = 0.0,
    ) -> None:
        """Remember the outcomes, and how much fake time each try should take."""
        self.outcomes = outcomes
        self.tries = 0
        self.clock = clock
        self.seconds_per_try = seconds_per_try

    async def send(self) -> httpx.Response:
        """One try: count it, let the fake time pass, then return or raise the next outcome."""
        self.tries += 1
        if self.clock is not None:
            self.clock.now += self.seconds_per_try
        outcome = self.outcomes[min(self.tries, len(self.outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


# --- retry_delay: how long to wait before the next try ------------------------------------


def test_retry_delay_follows_a_retry_after_header() -> None:
    assert retry_delay(reply(429, {"Retry-After": "3"}), attempt=0, first_wait=1.0) == 3.0


def test_retry_delay_caps_a_long_retry_after_at_30_seconds() -> None:
    assert retry_delay(reply(429, {"Retry-After": "600"}), attempt=0, first_wait=1.0) == 30.0


@pytest.mark.parametrize(
    ("first_wait", "attempt", "base"),
    [(1.0, 0, 1.0), (1.0, 1, 2.0), (1.0, 3, 8.0), (3.0, 0, 3.0), (3.0, 1, 6.0), (3.0, 2, 12.0)],
)
def test_retry_delay_doubles_each_time_plus_jitter(first_wait: float, attempt: int, base: float) -> None:
    delay = retry_delay(reply(429), attempt, first_wait)
    assert base <= delay <= base + 0.5


def test_retry_delay_stops_growing_at_the_longest_wait() -> None:
    delays = [retry_delay(reply(429), attempt, first_wait=1.0, longest_wait=2.0) for attempt in range(5)]
    assert [int(delay) for delay in delays] == [1, 2, 2, 2, 2]


def test_retry_delay_after_no_reply_uses_the_same_backoff() -> None:
    assert 3.0 <= retry_delay(None, attempt=0, first_wait=3.0) <= 3.5


# --- send_with_retries: what is retried ---------------------------------------------------


async def test_a_success_returns_at_once(clock: FakeClock) -> None:
    api = FakeAPI(reply(200))
    response = await send_with_retries(api.send, service="test", first_wait=3.0)
    assert response.status_code == 200
    assert api.tries == 1
    assert clock.sleeps == []


async def test_busy_then_fine_is_retried(clock: FakeClock) -> None:
    api = FakeAPI(reply(429), reply(200))
    response = await send_with_retries(api.send, service="test", first_wait=3.0)
    assert response.status_code == 200
    assert api.tries == 2
    assert [int(s) for s in clock.sleeps] == [3]


async def test_no_reply_then_fine_is_retried(clock: FakeClock) -> None:
    api = FakeAPI(no_reply(), reply(200))
    response = await send_with_retries(api.send, service="test", first_wait=3.0)
    assert response.status_code == 200
    assert api.tries == 2


@pytest.mark.parametrize("status", [400, 403, 404])
async def test_an_error_retrying_cant_fix_is_raised_at_once(clock: FakeClock, status: int) -> None:
    api = FakeAPI(reply(status))
    with pytest.raises(httpx.HTTPStatusError):
        await send_with_retries(api.send, service="test", first_wait=3.0)
    assert api.tries == 1
    assert clock.sleeps == []


# --- send_with_retries: when it gives up ------------------------------------------------


async def test_at_arxivs_pace_it_stops_at_the_30_second_line(clock: FakeClock) -> None:
    # Busy every time, with waits of 3, 6 and 12 s: tries start at 0, about 3, 9 and 21 s.
    # The next wait (about 24 s) would start a try after 30 s, so it stops after 4 tries.
    api = FakeAPI(reply(429))
    with pytest.raises(httpx.HTTPStatusError):
        await send_with_retries(api.send, service="test", first_wait=3.0)
    assert api.tries == 4
    assert [int(s) for s in clock.sleeps] == [3, 6, 12]


async def test_doubling_from_1_second_it_stops_after_5_tries(clock: FakeClock) -> None:
    # Failing every time, with waits of 1, 2, 4 and 8 s: all 5 tries start within 30 s.
    api = FakeAPI(reply(503))
    with pytest.raises(httpx.HTTPStatusError):
        await send_with_retries(api.send, service="test", first_wait=1.0)
    assert api.tries == MAX_TRIES
    assert [int(s) for s in clock.sleeps] == [1, 2, 4, 8]


async def test_at_semantic_scholars_pace_it_tries_12_times_in_30_seconds(clock: FakeClock) -> None:
    # Semantic Scholar's settings: waits of 1 s, then 2 s each, up to 12 tries.
    # 11 waits of at most 2.5 s each (with jitter) all fit within the 30 s deadline.
    api = FakeAPI(reply(429))
    with pytest.raises(httpx.HTTPStatusError):
        await send_with_retries(api.send, service="test", first_wait=1.0, longest_wait=2.0, max_tries=12)
    assert api.tries == 12
    assert [int(s) for s in clock.sleeps] == [1] + [2] * 10


async def test_a_busy_run_of_5_is_ridden_out_at_semantic_scholars_pace(clock: FakeClock) -> None:
    # The run that emptied a subtopic: 5 busy answers in a row, then the API answers.
    api = FakeAPI(*[reply(429)] * 5, reply(200))
    response = await send_with_retries(api.send, service="test", first_wait=1.0, longest_wait=2.0, max_tries=12)
    assert response.status_code == 200
    assert api.tries == 6


async def test_a_silent_api_gives_up_before_adks_60_seconds(clock: FakeClock) -> None:
    # Each try waits the whole 15 s timeout. Try 1 runs 0-15 s, then a 3 s wait, then try 2
    # runs 18-33 s. A third try would start after 30 s, so it stops about 33 s in.
    api = FakeAPI(no_reply(), clock=clock, seconds_per_try=15.0)
    with pytest.raises(httpx.ReadTimeout):
        await send_with_retries(api.send, service="test", first_wait=3.0)
    assert api.tries == 2
    assert 33.0 <= clock.now <= 33.5


async def test_a_long_retry_after_ends_the_retries_early(clock: FakeClock) -> None:
    # After a 5 s try, the API asks for a 30 s wait. The next try would start after 30 s,
    # so it gives up at once instead of waiting past ADK's limit.
    api = FakeAPI(reply(429, {"Retry-After": "30"}), clock=clock, seconds_per_try=5.0)
    with pytest.raises(httpx.HTTPStatusError):
        await send_with_retries(api.send, service="test", first_wait=1.0)
    assert api.tries == 1
    assert clock.sleeps == []
