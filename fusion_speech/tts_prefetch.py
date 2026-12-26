from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable

logger = logging.getLogger(__name__)


class SpeakPrefetcher:
    # FD-1: collects the TTS synthesis chunks for the NEXT queued sentence
    # while the current one still plays, so playback of the next item starts
    # without paying first-chunk synthesis latency. Bounded: if the audio
    # exceeds max_bytes the prefetch aborts (unready) and the caller falls
    # back to live synthesis. Synthesis errors are swallowed (logged) — the
    # live path re-raises them in the normal place.
    def __init__(
        self,
        stream_factory: Callable[[], AsyncIterator[bytes]],
        *,
        max_bytes: int = 1 << 20,
    ):
        self._factory = stream_factory
        self._max_bytes = max_bytes
        self._task: asyncio.Task | None = None
        self._chunks: list[bytes] | None = None
        self._complete = False

    @property
    def ready(self) -> bool:
        return self._complete and self._chunks is not None

    def start(self) -> bool:
        if self._task is not None:
            return False
        self._task = asyncio.create_task(self._run())
        return True

    async def _run(self) -> None:
        chunks: list[bytes] = []
        total = 0
        try:
            async for chunk in self._factory():
                if total + len(chunk) > self._max_bytes:
                    logger.info("tts prefetch aborted: %d bytes exceeds cap %d", total, self._max_bytes)
                    return
                chunks.append(chunk)
                total += len(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("tts prefetch failed, live synthesis will retry: %r", exc)
            return
        self._chunks = chunks
        self._complete = True

    async def wait(self, timeout: float) -> bool:
        # True when the prefetch task settled within the budget (success,
        # overflow, or error — caller checks .ready for usability).
        if self._task is None:
            return False
        deadline = time.monotonic() + timeout
        while not self._task.done() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        return self._task.done()

    def chunks(self) -> list[bytes]:
        return list(self._chunks) if self.ready else []

    def cancel(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None
        self._chunks = None
        self._complete = False

    def __del__(self):
        with contextlib.suppress(Exception):
            if self._task is not None and not self._task.done():
                self._task.cancel()
