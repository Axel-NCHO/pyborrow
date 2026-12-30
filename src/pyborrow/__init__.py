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


class MyIterator(Iterator[Owned[int]]):
    def __init__(self) -> None:
        self.__nums = iter([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)])

    def __next__(self) -> Owned[int]:
        return next(self.__nums)


class MyOwnedIterator(OwnedIterator[Owned[int], MyIterator]):
    pass


def main() -> None:
    iter_filter()


def iter_map() -> None:
    it = MyOwnedIterator(MyIterator(), MyIterator)
    doubled = it.map(lambda x: ~x * 2)  # 'it' moved
    for i in doubled:  # 'doubled' moved
        print(i)


def iter_filter() -> None:
    it = MyOwnedIterator(MyIterator(), MyIterator)
    odd = it.filter(lambda x: ~x % 2 == 1)  # 'it' moved
    for i in odd:  # 'even' moved
        print(~i)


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
