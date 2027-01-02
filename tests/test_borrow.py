from collections.abc import Callable
from concurrent.futures import Future
from contextlib import AbstractContextManager
from threading import Thread
from time import monotonic
from time import sleep
from typing import Any
from typing import Self
from typing import override

import pytest

from pyborrow.borrow import Clone
from pyborrow.borrow import Owned
from pyborrow.borrow import Ref
from pyborrow.borrow import Tracked
from pyborrow.borrow import borrow
from pyborrow.borrow import borrow_mut
from pyborrow.borrow import borrow_mut_wait
from pyborrow.borrow import borrow_wait
from pyborrow.borrow import clone
from pyborrow.borrow import mutates
from pyborrow.borrow import reads
from tests.test_types.conftest import Box

TIMEOUT = 2.0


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
    order: list[str] = []

    def write() -> None:
        with borrow_mut_wait(x):
            order.append("writer")

    def read() -> None:
        with borrow_wait(x):
            order.append("reader")

    with borrow(x) as held:
        target_state = held._states[0]
        writer = start(write)
        until(lambda: target_state.waiting_writers == 1)
        reader = start(read)
        assert order == []

    writer.result(TIMEOUT)
    reader.result(TIMEOUT)
    assert order == ["writer", "reader"]


def test_nested_read_with_waiting_writer() -> None:
    x = Box()

    def scenario() -> None:
        with borrow_wait(x) as outer:
            target_state = outer._states[0]
            writer = start(lambda: enter(borrow_mut_wait(x)))
            until(lambda: target_state.waiting_writers == 1)
            enter(borrow_wait(x))
        writer.result(TIMEOUT)

    start(scenario).result(TIMEOUT * 2)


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
    x = Box()
    assert x.add() is None
    x.add(2, times=3)
    assert x.value() == 7


@pytest.mark.parametrize("method", ["fail_read", "fail_write"])
def test_releases_after_exception(method: str) -> None:
    x = Box()
    with pytest.raises(ValueError, match="boom"):
        getattr(x, method)()
    x.add()  # would raise if the borrow had leaked
    assert x.value() == 1


def test_nested_reads_are_allowed() -> None:
    x = Box()
    assert x.while_reading(x.value) == 0


@pytest.mark.parametrize(
    "outer, inner",
    [
        ("while_reading", "add"),
    ],
)
def test_self_deadlock_raises(outer: str, inner: str) -> None:
    x = Box()
    with pytest.raises(RuntimeError, match="would deadlock"):
        getattr(x, outer)(getattr(x, inner))


@pytest.mark.parametrize("method", ["while_reading", "while_writing"])
def test_cannot_move_during_method(method: str) -> None:
    x = Box()
    with pytest.raises(RuntimeError, match="cannot move"):
        getattr(x, method)(x.move)


def test_methods_follow_the_move() -> None:
    x = Box()
    x.add()
    y = x.move().take()

    assert type(y) is Box
    assert y.value() == 1
    with pytest.raises(RuntimeError, match="was moved"):
        x.value()
    with pytest.raises(RuntimeError, match="was moved"):
        x.add()


@pytest.mark.parametrize("method", ["add", "value"])
def test_waits_for_a_writer(method: str) -> None:
    x = Box()
    thread = Thread(target=getattr(x, method), daemon=True)

    with x.borrow_mut():
        thread.start()
        thread.join(0.1)
        assert thread.is_alive()

    thread.join(2)
    assert not thread.is_alive()


def test_moves_forwards_arguments_and_new_owner() -> None:
    x = Box()
    y = x.into_box_add(2, times=3)

    assert y is not x
    assert type(y) is Box
    assert y.value() == 6
    with pytest.raises(RuntimeError, match="was moved"):
        x.value()


def test_moves_only_once() -> None:
    x = Box()
    x.into_box_add()
    with pytest.raises(RuntimeError):
        x.into_box_add()


def test_moves_even_if_never_taken() -> None:
    x = Box()
    x.ignore()
    with pytest.raises(RuntimeError, match="was moved"):
        x.value()


def test_moves_even_if_function_raises() -> None:
    x = Box()
    with pytest.raises(ValueError, match="boom"):
        x.take_then_fail()
    with pytest.raises(RuntimeError, match="was moved"):
        x.value()


@pytest.mark.parametrize("borrow_method", ["borrow", "borrow_mut"])
def test_moves_refuses_while_borrowed(borrow_method: str) -> None:
    x = Box()
    with getattr(x, borrow_method)():
        with pytest.raises(RuntimeError, match="cannot move"):
            x.into_box_add()

    assert x.value() == 0  # still valid, function never ran


def test_borrow_an_active_borrow() -> None:
    x = Box()

    with x.borrow() as ref, ref.borrow() as ref_on_ref:
        assert ~ref == ~~ref_on_ref == Box(0)
        assert ref is ~ref_on_ref
        (
            ~ref
        ).val += 1  # normally should be avoided (bypassing borrowing + mut inside an immutable ref)
        assert ~ref == ~~ref_on_ref == Box(1)


def test_borrow_an_inactive_borrow() -> None:
    x = Box()

    with x.borrow() as ref:
        pass
    with pytest.raises(RuntimeError, match="not active"):
        _ = ~ref
    with pytest.raises(RuntimeError, match="not active"):
        with ref.borrow():
            pass


def test_borrowed_borrow_goes_inactive() -> None:
    x = Box()

    with x.borrow() as ref:
        child = ref.borrow()
        ref_on_ref = child.__enter__()

    try:
        _ = ~ref_on_ref
        with pytest.raises(RuntimeError, match="not active"):
            _ = ~~ref_on_ref  # value not reachable, parent is dead
        x.add(1)  # ref_on_ref isn't in x so x is free
    finally:
        child.__exit__()


def test_move_a_mutable_ref() -> None:
    x = Box()
    with x.borrow_mut() as ref:
        assert ref.is_active()
        moved = ref.move().take()
        assert not ref.is_active()
        assert moved.is_active()
        with moved:
            assert moved.is_active()
            pass
    assert not ref.is_active()
    assert not moved.is_active()


def test_moved_ref_keeps_lock_after_original_scope_exits() -> None:
    x = Box()
    with x.borrow_mut() as ref:
        moved = ref.move().take()

    # ref's block has ended, but moved still holds the borrow
    assert moved.is_active()
    with pytest.raises(RuntimeError, match="already borrowed"):
        with x.borrow_mut():
            pass

    moved.release()

    # now the object is free again
    with x.borrow_mut() as again:
        assert again.is_active()


def test_old_mut_ref_is_unusable_after_move() -> None:
    x = Box()
    with x.borrow_mut() as ref:
        with ref.move().take():
            with pytest.raises(RuntimeError):
                _ = ~ref
            with pytest.raises(RuntimeError):
                ref.move()


def test_cannot_move_mut_ref_while_reborrowed() -> None:
    x = Box()
    with x.borrow_mut() as ref:
        with ref.borrow_mut():
            with pytest.raises(RuntimeError, match="while it is borrowed"):
                ref.move()
        assert ref.is_active()  # a failed move changes nothing


def test_decorators_pass_owner_not_inner_value() -> None:
    received: list[object] = []

    @mutates
    def append(data: Owned[list[int]], value: int) -> None:
        received.append(data)
        data.get().append(value)

    @reads
    def total(data: Owned[list[int]]) -> int:
        received.append(data)
        return sum(data.get())

    data = Owned([1, 2])

    append(data, 3)  # through the owner
    assert total(data) == 6

    with borrow_mut(data) as ref:
        append(ref, 4)  # through a mutable ref
        assert total(ref) == 10

    assert data.get() == [1, 2, 3, 4]
    assert len(received) == 4
    assert all(item is data for item in received)


class Node(Tracked):
    pass


def test_del_detaches_child() -> None:
    first, second, child = Node(), Node(), Node()
    first.child = child

    del first.child  # type: ignore[attr-defined]

    assert not hasattr(first, "child")
    second.child = child  # fails if first still owns it


def test_del_keeps_child_held_by_another_field() -> None:
    parent, other, child = Node(), Node(), Node()
    parent.left = child
    parent.right = child

    del parent.left  # type: ignore[attr-defined]
    with pytest.raises(
        RuntimeError, match="already owned, or would create a cycle"
    ):
        other.child = child  # still owned through right

    del parent.right  # type: ignore[attr-defined]
    other.child = child


@pytest.mark.parametrize("borrow_fn", [borrow, borrow_mut])
def test_del_borrowed_child_panics(
    borrow_fn: Callable[..., AbstractContextManager[Any]],
) -> None:
    parent, child = Node(), Node()
    parent.child = child

    with borrow_fn(child):
        with pytest.raises(
            RuntimeError, match="cannot replace a borrowed value"
        ):
            del parent.child  # type: ignore[attr-defined]

    assert getattr(parent, "child") is child
    del parent.child  # allowed once released   # type: ignore[attr-defined]


def test_del_through_mutable_borrow_of_parent() -> None:
    parent, child = Node(), Node()
    parent.child = child

    with borrow_mut(parent) as ref:
        del (~ref).child  # type: ignore[attr-defined]

    assert not hasattr(parent, "child")


# --- clone ---


def test_clone_int() -> None:

    class MyObj(Owned[int], Clone):
        @override
        def _clone(self) -> Self:
            return type(self)(clone(self.get()))

    myobj = MyObj(42)
    basic_obj = 42
    myobj_clone = myobj.clone()
    basic_obj_clone = clone(basic_obj)
    assert myobj_clone == basic_obj_clone == 42
    assert id(myobj) != id(myobj_clone)
    assert myobj == myobj_clone
    assert basic_obj == basic_obj_clone


def test_clone_bool() -> None:

    class MyObj(Owned[bool], Clone):
        @override
        def _clone(self) -> Self:
            return type(self)(self.get())

    myobj = MyObj(True)
    basic_obj = True
    myobj_clone = myobj.clone()
    basic_obj_clone = clone(basic_obj)
    assert myobj_clone == basic_obj_clone == True
    assert id(myobj) != id(myobj_clone)
    assert myobj == myobj_clone
    assert basic_obj == basic_obj_clone


def test_clone_none() -> None:

    class MyObj(Owned[None], Clone):
        @override
        def _clone(self) -> Self:
            return type(self)(self.get())

    myobj = MyObj(None)
    basic_obj = None
    myobj_clone = myobj.clone()
    basic_obj_clone = clone(basic_obj)
    assert myobj_clone == basic_obj_clone == None
    assert id(myobj) != id(myobj_clone)
    assert myobj == myobj_clone
    assert basic_obj == basic_obj_clone


def test_clone_float() -> None:

    class MyObj(Owned[float], Clone):
        @override
        def _clone(self) -> Self:
            return type(self)(self.get())

    myobj = MyObj(1.0)
    basic_obj = 1.0
    myobj_clone = myobj.clone()
    basic_obj_clone = clone(basic_obj)
    assert myobj_clone == basic_obj_clone == 1.0
    assert id(myobj) != id(myobj_clone)
    assert myobj == myobj_clone
    assert basic_obj == basic_obj_clone


def test_clone_str() -> None:

    class MyObj(Owned[str], Clone):
        @override
        def _clone(self) -> Self:
            return type(self)(self.get())

    myobj = MyObj("hello")
    basic_obj = "hello"
    myobj_clone = myobj.clone()
    basic_obj_clone = clone(basic_obj)
    assert myobj_clone == basic_obj_clone == "hello"
    assert id(myobj) != id(myobj_clone)
    assert myobj == myobj_clone
    assert basic_obj == basic_obj_clone


def test_clone_bytes() -> None:

    class MyObj(Owned[bytes], Clone):
        @override
        def _clone(self) -> Self:
            return type(self)(self.get())

    myobj = MyObj(b"hello")
    basic_obj = b"hello"
    myobj_clone = myobj.clone()
    basic_obj_clone = clone(basic_obj)
    assert myobj_clone == basic_obj_clone == b"hello"
    assert id(myobj) != id(myobj_clone)
    assert myobj == myobj_clone
    assert basic_obj == basic_obj_clone


def test_flag_fake_clone() -> None:

    class MyObj(Owned[str], Clone):
        @override
        def _clone(self) -> Self:
            return self  # same Owned object

    class MyObj2(Owned[MyObj], Clone):
        @override
        def _clone(self) -> Self:
            # Owned is new but the actual owned value is not
            return type(self)(self.get())

    myobj = MyObj("hello")
    with pytest.raises(RuntimeError, match="must produce a different object"):
        myobj.clone()
    myobj2 = MyObj2(myobj)
    with pytest.raises(RuntimeError, match="must produce a different object"):
        myobj2.clone()


def test_clone_custom() -> None:
    x = Box()
    cloned = x.clone()
    assert x == cloned
    assert x is not cloned
    x.add(1)
    assert x != cloned


def test_clone_reference() -> None:
    x = Box()
    with x.borrow() as ref, ref.clone() as cloned:
        assert (~ref).val == (~cloned).val == 0
        (
            ~ref
        ).val += 1  # normally should be avoided (bypassing borrowing + mut inside an immutable ref)
        assert (~ref).val == (~cloned).val == 1
