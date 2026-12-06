"""ModelPool: instances are created lazily, reused by any thread, and never used by two calls at once."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from decision_sdk.pool import ModelPool


class Instance:
    """Detects overlapping use: entering twice at once is a bug in the pool."""

    def __init__(self, ident: int) -> None:
        self.ident, self.busy, self.closed = ident, False, False
        self.uses = 0

    def use(self, pause: float = 0.0) -> int:
        assert not self.busy, f"instance {self.ident} was used by two calls at once"
        self.busy = True
        try:
            self.uses += 1
            time.sleep(pause)
            return self.ident
        finally:
            self.busy = False

    def close(self) -> None:
        self.closed = True


def make_pool(size: int, delay: float = 0.0, failures: int = 0) -> tuple[ModelPool[Instance], dict]:
    state = {"created": 0, "failures": failures, "instances": []}
    lock = threading.Lock()

    def factory() -> Instance:
        time.sleep(delay)
        with lock:
            if state["failures"]:
                state["failures"] -= 1
                raise RuntimeError("model failed to load")
            state["created"] += 1
            instance = Instance(state["created"])
            state["instances"].append(instance)
            return instance

    return ModelPool(factory, size), state


def test_an_instance_is_created_on_first_use_and_reused_afterwards():
    pool, state = make_pool(3)
    assert pool.created == 0
    assert [pool.run(lambda m: m.use()) for _ in range(5)] == [1, 1, 1, 1, 1]
    assert state["created"] == 1 and pool.created == 1


def test_many_threads_share_a_fixed_number_of_instances():
    pool, state = make_pool(2, delay=0.05)
    with ThreadPoolExecutor(16) as executor:
        results = list(executor.map(lambda _: pool.run(lambda m: m.use(pause=0.005)), range(80)))
    assert len(results) == 80 and state["created"] <= 2        # 16 threads, but never more than 2 copies of the model
    assert sum(i.uses for i in state["instances"]) == 80        # and no call was lost or run twice


def test_a_pool_of_one_runs_calls_one_after_another_on_a_single_instance():
    pool, state = make_pool(1, delay=0.05)
    with ThreadPoolExecutor(8) as executor:
        results = list(executor.map(lambda _: pool.run(lambda m: m.use(pause=0.005)), range(24)))
    assert set(results) == {1} and state["created"] == 1       # Instance.use fails if two calls ever overlap


def test_a_new_thread_does_not_load_a_new_copy():
    """The bug this pool fixes: asyncio makes new threads all the time, and each used to load its own model."""
    pool, state = make_pool(1)
    for _ in range(6):
        thread = threading.Thread(target=lambda: pool.run(lambda m: m.use()))
        thread.start()
        thread.join()
    assert state["created"] == 1


def test_an_exception_in_the_call_still_returns_the_instance():
    pool, state = make_pool(1)
    with pytest.raises(ValueError):
        pool.run(lambda m: (_ for _ in ()).throw(ValueError("boom")))
    assert pool.run(lambda m: m.use()) == 1 and state["created"] == 1


def test_a_failed_load_gives_the_slot_back_so_the_next_call_can_try_again():
    pool, state = make_pool(1, failures=1)
    with pytest.raises(RuntimeError, match="failed to load"):
        pool.run(lambda m: m.use())
    assert pool.created == 0
    assert pool.run(lambda m: m.use()) == 1 and state["created"] == 1


def test_a_caller_waits_while_every_instance_is_busy():
    pool, _ = make_pool(1)
    started, release, order = threading.Event(), threading.Event(), []

    def holder() -> None:
        def hold(m: Instance) -> None:
            started.set()
            release.wait(5)
            order.append("holder done")
        pool.run(hold)

    thread = threading.Thread(target=holder)
    thread.start()
    started.wait(5)
    waiter = threading.Thread(target=lambda: pool.run(lambda m: order.append("waiter ran")))
    waiter.start()
    time.sleep(0.1)
    assert order == []                                          # the waiter has not run: the only instance is busy
    release.set()
    thread.join(5)
    waiter.join(5)
    assert order == ["holder done", "waiter ran"]


def test_run_on_all_creates_the_missing_instances_and_visits_each_once():
    pool, state = make_pool(3)
    pool.run(lambda m: m.use())                                 # one exists already
    visited: list[int] = []
    pool.run_on_all(lambda m: visited.append(m.ident))
    assert sorted(visited) == [1, 2, 3] and state["created"] == 3 and pool.created == 3


def test_run_on_all_gives_up_when_an_instance_stays_busy():
    pool, _ = make_pool(2)
    started, release = threading.Event(), threading.Event()

    def hold(m: Instance) -> None:
        started.set()
        release.wait(5)

    thread = threading.Thread(target=lambda: pool.run(hold))
    thread.start()
    started.wait(5)
    with pytest.raises(TimeoutError):
        pool.run_on_all(lambda m: None, timeout=0.2)
    release.set()
    thread.join(5)
    pool.run_on_all(lambda m: None, timeout=5)                  # nothing was left held by the failed attempt


def test_shutdown_closes_every_instance_and_refuses_new_work():
    pool, state = make_pool(2)
    pool.run_on_all(lambda m: None)
    pool.shutdown()
    assert all(i.closed for i in state["instances"]) and len(state["instances"]) == 2
    with pytest.raises(RuntimeError, match="shut down"):
        pool.run(lambda m: None)
    pool.shutdown()                                             # a second call is harmless


def test_a_failing_close_does_not_stop_the_others_from_closing():
    pool, state = make_pool(2)
    pool.run_on_all(lambda m: None)

    def broken_close() -> None:
        raise OSError("already gone")

    state["instances"][0].close = broken_close
    pool.shutdown()
    assert state["instances"][1].closed
