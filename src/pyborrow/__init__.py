from threading import Thread
from time import sleep
from typing import Any

from .own import Moved
from .own import Owned
from .ref import MutableRef
from .ref import Ref
from .ref import borrow
from .ref import borrow_mut
from .ref import borrow_mut_wait
from .ref import borrow_wait
from .types import FnMut
from .types import FromIterator
from .types import IntoIterator
from .types import Iterator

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


def main() -> None:
    iter_map()
    iter_filter()
    into_iter()
    from_iter()
    collect()
    fn_mut()


def iter_map() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)])
    doubled = it.map(lambda x: Owned(~x * 2))  # 'it' moved
    for i in doubled:  # 'doubled' moved
        print(~i)


def iter_filter() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)])
    odd = it.filter(lambda x: ~x % 2 == 1)  # 'it' moved
    for i in odd:  # 'even' moved
        print(~i)


def into_iter() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)])

    def _into_iter(into_iter: IntoIterator[Owned[int]]) -> None:
        for item in into_iter.into_iter():
            print(~item)

    _into_iter(it)


def from_iter() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)])

    def _from_iter[O: FromIterator[Any]](
        type_: type[O],
    ) -> O:
        return type_.from_iter(it.move())

    it2 = _from_iter(Iterator)
    for item in it2:
        print(~item)


def collect() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)])
    it2 = (
        it.filter(lambda x: ~x % 2 == 0)
        .map(lambda x: Owned(~x * 2))
        .collect(Iterator[Owned[int]].from_iter)
    )
    for item in it2:
        print(~item)
    it2.get()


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
