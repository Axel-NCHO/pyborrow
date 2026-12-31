from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from typing import Any
from typing import Protocol
from typing import Self
from typing import overload

from pyborrow.borrow import Borrowable
from pyborrow.borrow import ImmutableRef
from pyborrow.borrow import Moved
from pyborrow.borrow import MutableRef
from pyborrow.borrow import Owned
from pyborrow.borrow import moves
from pyborrow.borrow import moves_cls_bound
from pyborrow.borrow import mutates_wait
from pyborrow.types.func import FnMut


class Iterator[Item: Borrowable[Any]](Owned["Iterator[Item]"]):
    __slots__ = "__source"

    def __init__(self, source: Iterable[Item]) -> None:
        super().__init__(self)
        self.__source = iter(source)

    @classmethod
    def _items(cls, moved: Moved[Self]) -> Generator[Item]:
        with moved.take().borrow_mut_wait() as ref:
            yield from (~ref).__source

    @classmethod
    def _next(cls, ref: MutableRef[Self]) -> Item | None:
        return next((~ref).__source, None)

    @classmethod
    def _map[B: Borrowable[Any]](
        cls, moved: Moved[Self], fn: Callable[[Item], B]
    ) -> Iterator[B]:
        return Iterator(map(FnMut(fn), moved.take()))

    @classmethod
    def _filter[B: Borrowable[Any]](
        cls,
        moved: Moved[Iterator[B]],
        fn: Callable[[ImmutableRef[Any]], bool],
    ) -> Iterator[B]:
        pred = FnMut(fn)

        def keep(item: B) -> bool:
            with item.borrow_wait() as ref:
                return pred(ref)

        return Iterator(filter(keep, moved.take()))

    @classmethod
    def _into_iter(cls, moved: Moved[Self], /) -> Self:
        return moved.take()

    @classmethod
    def _collect[C](
        cls,
        moved: Moved[Self],
        from_iter: Callable[[Moved[IntoIterator[Item]]], C],
    ) -> C:
        return from_iter(moved)

    @classmethod
    def from_iter(cls, into_iter: Moved[IntoIterator[Item]], /) -> Self:
        return cls(into_iter.take().into_iter())

    next = mutates_wait(_next)
    map = moves(_map)
    collect = moves(_collect)
    into_iter = moves(_into_iter)
    __iter__ = moves(_items)

    @overload
    def filter[T](
        self: Iterator[Owned[T]], fn: Callable[[ImmutableRef[T]], bool]
    ) -> Iterator[Owned[T]]: ...

    @overload
    def filter[T](
        self: Iterator[ImmutableRef[T]],
        fn: Callable[[ImmutableRef[ImmutableRef[T]]], bool],
    ) -> Iterator[ImmutableRef[T]]: ...

    def filter[B: Borrowable[Any]](
        self: Iterator[B],
        fn: Callable[[ImmutableRef[Any]], bool],
    ) -> Iterator[B]:
        return moves_cls_bound(self._filter)(self, fn)


class IntoIterator[Item: Borrowable[Any]](Protocol):
    @classmethod
    def _into_iter(cls, moved: Moved[Self], /) -> Iterator[Item]: ...

    def into_iter(self) -> Iterator[Item]: ...


class FromIterator[Item: Borrowable[Any]](Protocol):
    @classmethod
    def from_iter(cls, into_iter: Moved[IntoIterator[Item]], /) -> Self: ...
