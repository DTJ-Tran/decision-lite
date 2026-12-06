"""A fixed set of model instances that any thread can borrow (FR-8.1, FR-8.2, FR-8.5).

A model instance is used by one call at a time, because the models are not safe to call from several threads
at once. Instances are created on first use, up to ``size``, and lent to whichever thread asks. The pool does
not care which thread that is: the earlier version kept one instance per thread, so every new thread (and
asyncio creates many) loaded its own copy of the model, about 160 MB and several seconds each.

When all instances are busy a caller waits for one to come back. With ``size=1`` calls run one after another
on the single instance, which is also what a CPU decision model does on its own: in a measurement, eight
threads sharing one MediaPipe instance gave correct answers but were slower than a serial run.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")


class ModelPool(Generic[T]):
    def __init__(self, factory: Callable[[], T], size: int) -> None:
        self._factory = factory
        self.size = max(1, size)
        self._cond = threading.Condition()
        self._idle: list[T] = []          # instances nobody is using
        self._all: list[T] = []           # every instance that exists
        self._reserved = 0                # instances that exist or are being created
        self._closed = False
        self._visit = threading.Lock()    # one run_on_all at a time, so two callers cannot each hold half the pool

    @property
    def created(self) -> int:
        """How many instances have been created so far."""
        with self._cond:
            return len(self._all)

    def _acquire(self, timeout: float | None) -> T:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                if self._closed:
                    raise RuntimeError("the model pool is shut down")
                if self._idle:
                    return self._idle.pop()
                if self._reserved < self.size:
                    self._reserved += 1       # this caller creates the next instance
                    break
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("no model instance became free in time")
                self._cond.wait(remaining)
        try:
            instance = self._factory()        # slow, so it runs without holding the lock
        except BaseException:
            with self._cond:
                self._reserved -= 1           # give the slot back so the next caller can try again
                self._cond.notify()
            raise
        with self._cond:
            self._all.append(instance)
        return instance

    def _release(self, instance: T) -> None:
        with self._cond:
            self._idle.append(instance)
            self._cond.notify()

    def run(self, func: Callable[[T], R]) -> R:
        """Run ``func`` with an instance of its own for the duration of the call."""
        instance = self._acquire(None)
        try:
            return func(instance)
        finally:
            self._release(instance)

    def run_on_all(self, func: Callable[[T], object], timeout: float = 120.0) -> None:
        """Run ``func`` once on every instance, creating the ones that do not exist yet. Used for prewarming.

        It waits for busy instances to come back and raises ``TimeoutError`` if that takes longer than ``timeout``.
        """
        deadline = time.monotonic() + timeout
        with self._visit:
            held: list[T] = []
            try:
                for _ in range(self.size):
                    held.append(self._acquire(max(0.0, deadline - time.monotonic())))
                for instance in held:
                    func(instance)
            finally:
                for instance in held:
                    self._release(instance)

    def shutdown(self) -> None:
        """Close every instance. Call it after the last ``run`` has returned."""
        with self._cond:
            self._closed = True
            instances, self._idle = list(self._all), []
            self._cond.notify_all()
        for instance in instances:
            close = getattr(instance, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:             # closing is best effort: one failure must not skip the others
                    pass
