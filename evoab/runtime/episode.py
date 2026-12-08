"""One episode's admission boundary for planning and new commands."""
from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Stop:
    reason: str
    message: str


_TIMEOUT = Stop("timeout", "Episode time budget exhausted.")


class EpisodeStopped(RuntimeError):
    def __init__(self, stop: Stop):
        super().__init__(stop.message)
        self.stop = stop


class EpisodeControl:
    """All roles share the first stop. Physical requests keep their original receipts."""

    def __init__(self):
        self.deadline: float | None = None
        self._stop: Stop | None = None
        self._lock = threading.RLock()
        self._models: set[asyncio.Task] = set()

    @property
    def stopped(self) -> Stop | None:
        return self._resolve()

    def _resolve(self, requested: Stop | None = None) -> Stop | None:
        with self._lock:
            if self._stop is None:
                if self.deadline is not None and time.monotonic() >= self.deadline:
                    requested = _TIMEOUT
                if requested is not None:
                    self._stop = requested
                    for task in self._models:
                        task.get_loop().call_soon_threadsafe(task.cancel)
            return self._stop

    def stop(self, reason: str, message: str) -> None:
        self._resolve(Stop(reason, message))

    def check(self) -> None:
        if stop := self.stopped:
            raise EpisodeStopped(stop)

    def observe_state(self, state, max_steps: int) -> None:
        if state.ended or state.native_steps >= max_steps:
            self.stop("episode_ended", f"Environment ended at native step {state.native_steps}.")

    async def model_call(self, send, **kwargs):
        """Interrupt only model I/O, including provider retry waits. Tool work drains normally."""
        loop = asyncio.get_running_loop()

        async def request():
            self.check()
            return await send(**kwargs)

        with self._lock:
            self.check()
            task = loop.create_task(request())
            self._models.add(task)
        timer = None
        if self.deadline is not None:
            timer = loop.call_later(self.deadline - time.monotonic(), self._resolve, _TIMEOUT)
        try:
            return await task
        except asyncio.CancelledError:
            self.check()
            raise
        finally:
            if timer is not None:
                timer.cancel()
            with self._lock:
                self._models.remove(task)
