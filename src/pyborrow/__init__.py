from collections.abc import Iterable
from collections.abc import Iterator as builtin_iterator
from threading import Thread
from time import sleep
from typing import Any
from typing import Self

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
from .types import OwnedFromIterator
from .types import OwnedIntoIterator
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
    def __init__(self, iterable: Iterable[Owned[int]]) -> None:
        self.__nums: builtin_iterator[Owned[int]] = iter(iterable)

    def __next__(self) -> Owned[int]:
        return next(self.__nums)


class MyOwnedIterator(OwnedIterator[Owned[int], MyIterator]):
    @classmethod
    def from_iter(cls, into_iter: Moved[OwnedIntoIterator[Owned[int]]]) -> Self:
        source = into_iter.take().into_iter()
        return cls(MyIterator(source), MyIterator)


def main() -> None:
    iter_map()
    iter_filter()
    into_iter()
    from_iter()
    collect()
    fn_mut()


def iter_map() -> None:
    it = MyOwnedIterator(
        MyIterator([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)]),
        MyIterator,
    )
    doubled = it.map(lambda x: Owned(~x * 2))  # 'it' moved
    for i in doubled:  # 'doubled' moved
        print(~i)


def iter_filter() -> None:
    it = MyOwnedIterator(
        MyIterator([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)]),
        MyIterator,
    )
    odd = it.filter(lambda x: ~x % 2 == 1)  # 'it' moved
    for i in odd:  # 'even' moved
        print(~i)


def into_iter() -> None:
    it = MyOwnedIterator(
        MyIterator([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)]),
        MyIterator,
    )

    def _into_iter(into_iter: OwnedIntoIterator[Owned[int]]) -> None:
        for item in into_iter.into_iter():
            print(~item)

    _into_iter(it)


def from_iter() -> None:
    it = MyOwnedIterator(
        MyIterator([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)]),
        MyIterator,
    )

    def _from_iter[O: OwnedFromIterator[Any]](
        type_: type[O],
    ) -> O:
        return type_.from_iter(it.move())

    it2 = _from_iter(MyOwnedIterator)
    for item in it2:
        print(~item)


def collect() -> None:
    it = MyOwnedIterator(
        MyIterator([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)]),
        MyIterator,
    )
    it2 = (
        it.filter(lambda x: ~x % 2 == 0)
        .map(lambda x: Owned(~x * 2))
        .collect(MyOwnedIterator.from_iter)
    )
    for item in it2:
        print(~item)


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
