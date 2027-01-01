from threading import Barrier
from threading import Thread
from time import sleep
from typing import Any

import pytest

from pyborrow.types.func import Fn
from pyborrow.types.func import FnMut
from pyborrow.types.func import FnOnce


def test_fn_mut_concurrent_calls() -> None:
    nums = [0]

    def increment() -> None:
        value = nums[0]
        sleep(0.0001)  # time to let another thread in
        nums[0] = value + 1

    guarded = FnMut(increment)
    threads = [Thread(target=guarded) for _ in range(100)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert nums == [100]


def test_fn_mut_return_value() -> None:
    guarded: FnMut[[int], int] = FnMut(lambda x: x * 2)
    assert guarded(21) == 42


def test_fn_mut_sequential_calls() -> None:
    nums = [0]

    def increment() -> int:
        nums[0] += 1
        return nums[0]

    guarded = FnMut(increment)

    assert guarded() == 1
    assert guarded() == 2
    assert guarded() == 3


def test_fn_mut_releases_borrow_after_exception() -> None:
    nums: list[int] = []

    def push_then_fail() -> None:
        nums.append(1)
        raise ValueError("boom")

    guarded = FnMut(push_then_fail)

    for _ in range(2):
        with pytest.raises(ValueError, match="boom"):
            guarded()

    assert nums == [1, 1]


def test_fn_allows_concurrent_readers() -> None:
    nums = [42]
    guarded = Fn(lambda barrier: (barrier.wait(), nums[0])[1])
    barrier = Barrier(2, timeout=1)  # breaks if calls are serialised
    results: list[int] = []

    threads = [
        Thread(target=lambda: results.append(guarded(barrier)))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == [42, 42]


def test_fn_rejects_rebinding() -> None:
    count = 0

    def increment() -> None:
        nonlocal count
        count += 1

    with pytest.raises(TypeError, match="cannot rebind"):
        Fn(increment, move=True)

    assert count == 0  # a failed constructor moves nothing


@pytest.mark.parametrize("wrapper", [Fn, FnMut, FnOnce])
def test_rejects_non_functions(
    wrapper: Fn[Any, Any] | FnMut[Any, Any] | FnOnce[Any, Any],
) -> None:
    with pytest.raises(TypeError, match="plain function"):
        wrapper(print)


@pytest.mark.parametrize("wrapper", [Fn, FnMut, FnOnce])
def test_move_unbinds_capture_at_creation(
    wrapper: Fn[Any, Any] | FnMut[Any, Any] | FnOnce[Any, Any],
) -> None:
    nums = [1, 2, 3]
    guarded = wrapper(lambda: len(nums), move=True)

    with pytest.raises(NameError):
        _ = nums  # gone before the first call

    assert guarded() == 3


def test_move_copies_immutable_captures() -> None:
    count = 0

    def increment() -> int:
        nonlocal count
        count += 1
        return count

    guarded = FnMut(increment, move=True)

    assert guarded() == 1
    assert guarded() == 2
    assert count == 0  # the closure has its own copy


def test_fn_once_borrows_by_default() -> None:
    nums: list[int] = []
    guarded = FnOnce(lambda: nums.append(1))
    guarded()

    assert nums == [1]


def test_fn_once_is_consumed_even_if_it_raises() -> None:
    def fail() -> None:
        raise ValueError("boom")

    guarded = FnOnce(fail)

    with pytest.raises(ValueError):
        guarded()
    with pytest.raises(RuntimeError):
        guarded()
