from abc import ABC
from collections.abc import Callable
from collections.abc import Iterator as builtin_iterator
from typing import Any
from typing import Self

from pyborrow import Moved
from pyborrow import MutableRef
from pyborrow import Owned
from pyborrow.own import moves
from pyborrow.own import mutates_wait
from pyborrow.types import FnMut


class Iterator[Item](builtin_iterator[Item], ABC):
    @classmethod
    def _next(cls, self: MutableRef[Self]) -> Item | None:
        return next(~self, None)

    @classmethod
    def _map[O](
        cls, moved: Moved[OwnedIterator[Item, Self]], fn: Callable[[Item], O]
    ) -> OwnedMap[O, Map[Item, O]]:
        return OwnedMap(Map(FnMut(fn), moved), Map)


class OwnedIterator[Item, I: Iterator[Any]](Owned[I], ABC):
    def __init__(self, iter: I, t: type[I]) -> None:
        super().__init__(iter)
        self.__type: type[I] = t

    def next(self) -> Item | None:
        return mutates_wait(self.__type._next)(self)

    def map[O](self, fn: Callable[[Item], O]) -> OwnedMap[O, Map[Item, O]]:
        return moves(self.__type._map)(self, fn)

    def __iter__(self) -> builtin_iterator[Item]:
        owned = self.move().take()

        def items():
            with owned.borrow_mut_wait() as ref:
                yield from ~ref

        return items()


class Map[I, Item](Iterator[Item]):
    def __init__(
        self, fn: FnMut[[I], Item], iter: Moved[OwnedIterator[I, Iterator]]
    ) -> None:
        self.__map = map(fn, iter.take().get())

    def __next__(self) -> Item:
        return next(self.__map)


class OwnedMap[Item, M: Map](OwnedIterator[Item, M]):
    pass
