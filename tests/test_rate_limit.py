"""Tests for servers/rate_limit.py. These really wait, but only fractions of a second."""

import asyncio
import itertools
import time

from servers.rate_limit import RateLimiter


async def test_the_first_request_goes_at_once() -> None:
    limiter = RateLimiter(5.0)
    start = time.monotonic()
    await limiter.wait()
    assert time.monotonic() - start < 0.1


async def test_requests_are_spaced_out() -> None:
    limiter = RateLimiter(0.2)
    starts = []
    for _ in range(3):
        await limiter.wait()
        starts.append(time.monotonic())
    gaps = [later - earlier for earlier, later in itertools.pairwise(starts)]
    assert all(gap >= 0.19 for gap in gaps)  # a hair under 0.2 allows for clock rounding


async def test_callers_at_the_same_moment_queue_up() -> None:
    # Three tool calls arriving together must still go out one gap apart: that's the lock's job.
    limiter = RateLimiter(0.1)
    start = time.monotonic()
    await asyncio.gather(limiter.wait(), limiter.wait(), limiter.wait())
    assert time.monotonic() - start >= 0.19  # the 2nd waits 0.1 s, the 3rd another 0.1 s
