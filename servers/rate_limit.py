"""A small async rate limiter, shared by the arXiv and Semantic Scholar clients."""

import asyncio
import time


class RateLimiter:
    """Spaces requests out so that each one starts at least `min_interval` seconds after the last.

    arXiv asks for one request every 3 seconds; our Semantic Scholar key allows one per second.
    """

    def __init__(self, min_interval: float) -> None:
        """Remember the gap to keep. No request has been sent yet, so the first one goes at once."""
        self.min_interval = min_interval
        # The lock makes concurrent callers queue up, so two tool calls at the same
        # moment can't both decide "it's my turn" and break the limit.
        self._lock = asyncio.Lock()
        self._last_start = float("-inf")

    async def wait(self) -> None:
        """Wait, if needed, until it's been `min_interval` seconds since the last request started."""
        async with self._lock:
            # time.monotonic() is a clock that never jumps (unlike wall-clock time),
            # so it's the safe one for measuring gaps.
            delay = self._last_start + self.min_interval - time.monotonic()
            if delay > 0:
                # asyncio.sleep pauses only this request. The server keeps handling
                # other work meanwhile, unlike time.sleep, which freezes everything.
                await asyncio.sleep(delay)
            self._last_start = time.monotonic()
