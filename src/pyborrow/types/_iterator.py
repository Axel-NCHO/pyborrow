from abc import ABC
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterator as builtin_iterator
from typing import Any
from typing import Protocol
from typing import Self
from typing import overload

from pyborrow import Moved
from pyborrow import MutableRef
from pyborrow import Owned
from pyborrow import Ref
from pyborrow.own import Borrowable
from pyborrow.own import moves
from pyborrow.own import mutates_wait
from pyborrow.types import FnMut


class Iterator[Item: Borrowable[Any]](builtin_iterator[Item], ABC):
    @classmethod
    def _next(cls, self: MutableRef[Self]) -> Item | None:
        return next(~self, None)

    @classmethod
    def _map[B: Borrowable[Any]](
        cls, moved: Moved[OwnedIterator[Item, Self]], fn: Callable[[Item], B]
    ) -> OwnedMap[B, Map[Item, B]]:
        return OwnedMap(Map(FnMut(fn), moved), Map)

    @classmethod
    def _filter[B: Borrowable[Any]](
        cls,
        moved: Moved[OwnedIterator[B, Any]],
        fn: Callable[[Ref[Any]], bool],
    ) -> OwnedFilter[B, Filter[B]]:
        return OwnedFilter(Filter(FnMut(fn), moved), Filter)

    @classmethod
    def _into_iter[O: OwnedIterator[Any, Any]](cls, moved: Moved[O]) -> O:
        return moved.take()

    @classmethod
    def _collect[B: Borrowable[Any], C](
        cls,
        moved: Moved[OwnedIterator[B, Self]],
        from_iter: Callable[[Moved[OwnedIntoIterator[B]]], C],
    ) -> C:
        return from_iter(moved)


class OwnedIterator[Item: Borrowable[Any], I: Iterator[Any]](Owned[I], ABC):
    __slots__ = "__type"

    def __init__(self, iter: I, t: type[I]) -> None:
        super().__init__(iter)
        self.__type: type[I] = t

    def next(self) -> Item | None:
        return mutates_wait(self.__type._next)(self)

    def map[T, O: Owned[Any] | Ref[Any]](
        self: OwnedIterator[Owned[T] | Ref[T], Any], fn: Callable[[Item], O]
    ) -> OwnedMap[O, Map[Item, O]]:
        _map: OwnedMap[O, Map[Item, O]] = moves(self.__type._map)(self, fn)
        return _map

    @overload
    def filter[T](
        self: OwnedIterator[Owned[T], Any], fn: Callable[[Ref[T]], bool]
    ) -> OwnedFilter[Owned[T], Filter[Owned[T]]]: ...

    @overload
    def filter[T](
        self: OwnedIterator[Ref[T], Any], fn: Callable[[Ref[Ref[T]]], bool]
    ) -> OwnedFilter[Ref[T], Filter[Ref[T]]]: ...

    def filter[B: Borrowable[Any]](
        self: OwnedIterator[B, Any],
        fn: Callable[[Ref[Any]], bool],
    ) -> OwnedFilter[Any, Filter[Any]]:
        _filter: OwnedFilter[B, Filter[B]] = moves(self.__type._filter)(
            self, fn
        )
        return _filter

    def into_iter(self) -> Self:
        return moves(self.__type._into_iter)(self)

    def collect[C](
        self,
        from_iter: Callable[[Moved[OwnedIntoIterator[Item]]], C],
    ) -> C:
        return moves(self.__type._collect)(self, from_iter)

    def __iter__(self) -> builtin_iterator[Item]:
        owned = self.move().take()

        def items() -> Generator[Any]:
            with owned.borrow_mut_wait() as ref:
                yield from ~ref

        return items()


class IntoIterator[Item: Owned[Any] | Ref[Any]](Protocol):
    @classmethod
    def _into_iter(
        cls, moved: Moved[Owned[Self]]
    ) -> OwnedIterator[Item, Any]: ...


class OwnedIntoIterator[Item: Owned[Any] | Ref[Any]](Protocol):
    def into_iter(self) -> OwnedIterator[Item, Any]: ...


class OwnedFromIterator[Item: Owned[Any] | Ref[Any]](Protocol):
    @classmethod
    def from_iter(cls, into_iter: Moved[OwnedIntoIterator[Item]]) -> Self: ...


class Map[I: Owned[Any] | Ref[Any], Item: Owned[Any] | Ref[Any]](
    Iterator[Item]
):
    __slots__ = "__map"

    def __init__(
        self, fn: FnMut[[I], Item], iter: Moved[OwnedIterator[I, Iterator[I]]]
    ) -> None:
        self.__map = map(fn, iter.take())

    def __next__(self) -> Item:
        return next(self.__map)


class OwnedMap[Item: Owned[Any] | Ref[Any], M: Map[Any, Any]](
    OwnedIterator[Item, M]
):
    pass


class Filter[Item: Owned[Any] | Ref[Any]](Iterator[Item]):
    __slots__ = ("__iter", "__fn")

    def __init__(
        self,
        fn: FnMut[[Ref[Any]], bool],
        moved: Moved[OwnedIterator[Item, Iterator[Item]]],
    ) -> None:
        self.__fn = fn
        self.__iter = moved.take()

    def __next__(self) -> Item:
        while (item := self.__iter.next()) is not None:
            with item.borrow_wait() as ref:
                keep = self.__fn(ref)
            if keep:
                return item
        raise StopIteration


class OwnedFilter[Item: Owned[Any] | Ref[Any], F: Filter[Any]](
    OwnedIterator[Item, F]
):
    pass
