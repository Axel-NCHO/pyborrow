from collections.abc import Callable
from concurrent.futures import Future
from threading import Thread
from time import monotonic
from time import sleep
from typing import Any

import pytest

from pyborrow.own import Owned
from pyborrow.ref import Ref
from pyborrow.ref import borrow
from pyborrow.ref import borrow_mut
from pyborrow.ref import borrow_mut_wait
from pyborrow.ref import borrow_wait

TIMEOUT = 2.0


class Box:
    def __init__(self, val: int = 0) -> None:
        self.val = val


def start(fn: Callable[[], object]) -> Future[object]:
    future: Future[object] = Future()

    def run() -> None:
        try:
            future.set_result(fn())
        except BaseException as e:
            future.set_exception(e)

    Thread(target=run, daemon=True).start()
    return future


def until(predicate: Callable[[], bool]) -> None:
    deadline = monotonic() + TIMEOUT
    while not predicate():
        assert monotonic() < deadline, "timed out"
        sleep(0.001)


def enter(ref: Ref[Any]) -> None:
    with ref:
        pass


# --- basic rules ---


def test_many_readers() -> None:
    x = Box(1)
    with borrow(x) as a, borrow(x) as b:
        assert (~a).val == (~b).val == 1


@pytest.mark.parametrize(
    "first, second",
    [(borrow, borrow_mut), (borrow_mut, borrow), (borrow_mut, borrow_mut)],
)
def test_conflicting_borrows_raise(
    first: Callable[[Box], Ref[Box]], second: Callable[[Box], Ref[Box]]
) -> None:
    x = Box()
    with first(x):
        with pytest.raises(RuntimeError, match="already borrowed"):
            enter(second(x))


def test_objects_are_independent() -> None:
    with borrow_mut(Box()), borrow_mut(Box()):
        pass


def test_released_after_exception() -> None:
    x = Box()
    with pytest.raises(ValueError):
        with borrow_mut(x):
            raise ValueError
    enter(borrow_mut(x))


@pytest.mark.parametrize("factory", [borrow, borrow_mut])
def test_ref_lifecycle(factory: Callable[[Box], Ref[Box]]) -> None:
    ref = factory(Box())
    with pytest.raises(RuntimeError, match="not active"):
        _ = ~ref
    enter(ref)
    with pytest.raises(RuntimeError, match="not active"):
        _ = ~ref
    with pytest.raises(RuntimeError, match="single use"):
        ref.take()


# --- waiting and reentrancy ---


def test_writer_goes_before_late_reader() -> None:
    x = Box()
    order = []

    def write() -> None:
        with borrow_mut_wait(x):
            order.append("writer")

    def read() -> None:
        with borrow_wait(x):
            order.append("reader")

    with borrow(x) as held:
        writer = start(write)
        until(lambda: held._state.waiting_writers == 1)
        reader = start(read)
        assert order == []

    writer.result(TIMEOUT)
    reader.result(TIMEOUT)
    assert order == ["writer", "reader"]


def test_nested_read_with_waiting_writer() -> None:
    x = Box()

    def scenario() -> None:
        with borrow_wait(x) as outer:
            writer = start(lambda: enter(borrow_mut_wait(x)))
            until(lambda: outer._state.waiting_writers == 1)
            enter(borrow_wait(x))
        writer.result(TIMEOUT)

    start(scenario).result(TIMEOUT * 2)


@pytest.mark.parametrize(
    "first, second",
    [
        (borrow, borrow_mut_wait),
        (borrow_mut, borrow_wait),
        (borrow_mut, borrow_mut_wait),
    ],
)
def test_self_deadlock_raises(
    first: Callable[[Box], Ref[Box]], second: Callable[[Box], Ref[Box]]
) -> None:
    x = Box()

    def scenario() -> None:
        with first(x):
            enter(second(x))

    with pytest.raises(RuntimeError, match="would deadlock"):
        start(scenario).result(TIMEOUT)


def test_interrupted_writer_leaves_no_waiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = Box()
    ref = borrow_mut_wait(x)

    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(ref._state.cond, "wait_for", interrupt)
    with pytest.raises(KeyboardInterrupt):
        ref.take()
    assert ref._state.waiting_writers == 0


# --- ownership ---


def test_move_invalidates_source() -> None:
    x = Owned(Box(5))
    y = x.move().take()
    assert y.get().val == 5
    with pytest.raises(RuntimeError, match="was moved"):
        x.get()
    with pytest.raises(RuntimeError, match="already moved"):
        x.move()


def test_take_only_once() -> None:
    moved = Owned(Box()).move()
    moved.take()
    with pytest.raises(RuntimeError, match="already taken"):
        moved.take()


@pytest.mark.parametrize("method", ["borrow", "borrow_mut"])
def test_cannot_move_while_borrowed(method: str) -> None:
    x = Owned(Box())
    with getattr(x, method)():
        with pytest.raises(RuntimeError, match="cannot move"):
            x.move()
    x.move()


def test_destroy_moves_value() -> None:
    x = Owned(Box())
    with x.destroy():
        pass
    with pytest.raises(RuntimeError, match="was moved"):
        x.get()


def test_stale_ref_cannot_be_taken_after_move() -> None:
    x = Owned(Box())
    ref = x.borrow_mut()
    x.move()
    with pytest.raises(RuntimeError):
        ref.take()
