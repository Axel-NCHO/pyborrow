from collections.abc import Callable
from concurrent.futures import Future
from threading import Thread
from time import monotonic
from time import sleep
from typing import Any
from typing import Self

import pytest

from pyborrow import Moved
from pyborrow.own import Owned
from pyborrow.own import moves
from pyborrow.own import mutates_wait
from pyborrow.own import reads_wait
from pyborrow.ref import MutableRef
from pyborrow.ref import Ref
from pyborrow.ref import borrow
from pyborrow.ref import borrow_mut
from pyborrow.ref import borrow_mut_wait
from pyborrow.ref import borrow_wait

TIMEOUT = 2.0


class Box:
    __slots__ = "val"

    def __init__(self, val: int = 0) -> None:
        self.val = val

    @classmethod
    def add(
        cls, ref: MutableRef[Self], amount: int = 1, *, times: int = 1
    ) -> None:
        (~ref).val += amount * times

    @classmethod
    def value(cls, ref: Ref[Self]) -> int:
        return (~ref).val

    @classmethod
    def fail(cls, ref: Ref[Self]) -> None:
        raise ValueError("boom")

    @classmethod
    def call(cls, ref: Ref[Self], fn: Callable[..., Any]) -> Any:
        return fn()

    @classmethod
    def into_box_add(
        cls, moved: Moved[OwnedBox], amount: int = 1, *, times: int = 1
    ) -> OwnedBox:
        owned = moved.take()
        owned.add(amount, times=times)
        return owned

    @classmethod
    def ignore(cls, moved: Moved[OwnedBox]) -> None:
        pass

    @classmethod
    def take_then_fail(cls, moved: Moved[OwnedBox]) -> None:
        moved.take()
        raise ValueError("boom")


class OwnedBox(Owned[Box]):
    __slots__ = ()

    add = mutates_wait(Box.add)
    get = Owned.get  # keep the raw accessor, borrows rely on it
    value = reads_wait(Box.value)
    fail_read = reads_wait(Box.fail)
    fail_write = mutates_wait(Box.fail)
    while_reading = reads_wait(Box.call)
    while_writing = mutates_wait(Box.call)


class MovableBox(OwnedBox):
    __slots__ = ()

    into_box_add = moves(Box.into_box_add)
    ignore = moves(Box.ignore)
    take_then_fail = moves(Box.take_then_fail)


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
    with pytest.raises(RuntimeError, match="was moved"):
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


def test_forwards_arguments_and_return_value() -> None:
    x = OwnedBox(Box())
    assert x.add() is None
    x.add(2, times=3)
    assert x.value() == 7


@pytest.mark.parametrize("method", ["fail_read", "fail_write"])
def test_releases_after_exception(method: str) -> None:
    x = OwnedBox(Box())
    with pytest.raises(ValueError, match="boom"):
        getattr(x, method)()
    x.add()  # would raise if the borrow had leaked
    assert x.value() == 1


def test_nested_reads_are_allowed() -> None:
    x = OwnedBox(Box())
    assert x.while_reading(x.value) == 0


@pytest.mark.parametrize(
    "outer, inner",
    [
        ("while_reading", "add"),
        ("while_writing", "add"),
        ("while_writing", "value"),
    ],
)
def test_self_deadlock_raises(outer: str, inner: str) -> None:
    x = OwnedBox(Box())
    with pytest.raises(RuntimeError, match="would deadlock"):
        getattr(x, outer)(getattr(x, inner))


@pytest.mark.parametrize("method", ["while_reading", "while_writing"])
def test_cannot_move_during_method(method: str) -> None:
    x = OwnedBox(Box())
    with pytest.raises(RuntimeError, match="cannot move"):
        getattr(x, method)(x.move)


def test_methods_follow_the_move() -> None:
    x = OwnedBox(Box())
    x.add()
    y = x.move().take()

    assert type(y) is OwnedBox
    assert y.value() == 1
    with pytest.raises(RuntimeError, match="was moved"):
        x.value()
    with pytest.raises(RuntimeError, match="was moved"):
        x.add()


@pytest.mark.parametrize("method", ["add", "value"])
def test_waits_for_a_writer(method: str) -> None:
    x = OwnedBox(Box())
    thread = Thread(target=getattr(x, method), daemon=True)

    with x.borrow_mut():
        thread.start()
        thread.join(0.1)
        assert thread.is_alive()

    thread.join(2)
    assert not thread.is_alive()


def test_moves_forwards_arguments_and_new_owner() -> None:
    x = MovableBox(Box())
    y = x.into_box_add(2, times=3)

    assert y is not x
    assert type(y) is MovableBox
    assert y.value() == 6
    with pytest.raises(RuntimeError, match="was moved"):
        x.value()


def test_moves_only_once() -> None:
    x = MovableBox(Box())
    x.into_box_add()
    with pytest.raises(RuntimeError):
        x.into_box_add()


def test_moves_even_if_never_taken() -> None:
    x = MovableBox(Box())
    x.ignore()
    with pytest.raises(RuntimeError, match="was moved"):
        x.value()


def test_moves_even_if_function_raises() -> None:
    x = MovableBox(Box())
    with pytest.raises(ValueError, match="boom"):
        x.take_then_fail()
    with pytest.raises(RuntimeError, match="was moved"):
        x.value()


@pytest.mark.parametrize("borrow_method", ["borrow", "borrow_mut"])
def test_moves_refuses_while_borrowed(borrow_method: str) -> None:
    x = MovableBox(Box())
    with getattr(x, borrow_method)():
        with pytest.raises(RuntimeError, match="cannot move"):
            x.into_box_add()

    assert x.value() == 0  # still valid, function never ran
