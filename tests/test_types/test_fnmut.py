from threading import Thread
from time import sleep

from pyborrow.types.func import FnMut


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
