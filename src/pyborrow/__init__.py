from threading import Thread
from time import sleep

from .own import Moved
from .own import Owned
from .ref import MutableRef
from .ref import Ref
from .ref import borrow
from .ref import borrow_mut
from .ref import borrow_mut_wait
from .ref import borrow_wait
from .types import FnMut
from .types import Iterator
from .types import OwnedIterator

__all__ = (
    "Moved",
    "Owned",
    "MutableRef",
    "Ref",
    "borrow",
    "borrow_mut",
    "borrow_mut_wait",
    "borrow_wait",
)


class MyIterator(Iterator[int]):
    def __init__(self) -> None:
        self.__nums = iter([1, 2, 3, 4, 5])

    def __next__(self) -> int:
        return next(self.__nums)


class MyOwnedIterator(OwnedIterator[int, MyIterator]):
    pass


def main() -> None:
    iter_map()


def iter_map() -> None:
    it = MyOwnedIterator(MyIterator(), MyIterator)
    doubled = it.map(lambda x: x * 2)  # moved
    for i in doubled:  # moved
        print(i)
    type(it.get())


def fn_mut() -> None:
    nums = [0]

    def increment() -> None:
        value = nums[0]
        sleep(0.001)  # invite another thread in
        nums[0] = value + 1

    guarded = FnMut(increment)
    threads = [Thread(target=guarded) for _ in range(42)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert nums == [42], nums
