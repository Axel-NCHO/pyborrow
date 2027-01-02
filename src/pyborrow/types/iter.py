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
from pyborrow.borrow import Owned
from pyborrow.borrow import moves
from pyborrow.borrow import moves_fn
from pyborrow.borrow import mutates
from pyborrow.types.func import to_fnmut
from pyborrow.types.result import Empty
from pyborrow.types.result import Option
from pyborrow.types.result import Some


class Iterator[Item: Borrowable[Any]](Owned["Iterator[Item]"]):
    __slots__ = "__source"

    def __init__(self, source: Iterable[Item]) -> None:
        super().__init__(self)
        self.__source = iter(source)

    @classmethod
    def _items(cls, moved: Moved[Self]) -> Generator[Item]:
        iterator = moved.take()
        while (item := iterator.next()).is_some():
            yield item.unwrap_unchecked()

    @mutates
    def next(self) -> Option[Item]:
        """
        Advances the iterator and returns the next value.
        Returns Empty when iteration is finished.
        """
        try:
            item = next(self.__source)
        except StopIteration:
            return Empty()
        return Some(item)

    @classmethod
    def _map[B: Borrowable[Any]](
        cls, moved: Moved[Self], fn: Callable[[Item], B]
    ) -> Iterator[B]:
        """
        Takes a closure and creates an iterator which calls that closure on each element.
        """
        return Iterator(map(to_fnmut(fn), moved.take()))

    @classmethod
    def _filter[B: Borrowable[Any]](
        cls,
        moved: Moved[Iterator[B]],
        fn: Callable[[ImmutableRef[Any]], bool],
    ) -> Iterator[B]:
        """
        Creates an iterator which uses a closure to determine if an element should be yielded.
        """
        pred = to_fnmut(fn)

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
        """
        Transforms an iterator into a collection.
        collect() takes ownership of an iterator and produces whichever collection type you request.
        """
        return from_iter(moved)

    @classmethod
    def from_iter(cls, into_iter: Moved[IntoIterator[Item]], /) -> Self:
        return cls(into_iter.take().into_iter())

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
        """
        Creates an iterator which uses a closure to determine if an element should be yielded.
        """
        return moves_fn(self._filter)(self, fn)


class IntoIterator[Item: Borrowable[Any]](Protocol):
    """
    Conversion into an Iterator.
    """

    @classmethod
    def _into_iter(cls, moved: Moved[Self], /) -> Iterator[Item]:
        """
        Creates an iterator from a value.
        """
        ...

    def into_iter(self) -> Iterator[Item]:
        """
        Creates an iterator from a value.
        """
        ...


class FromIterator[Item: Borrowable[Any]](Protocol):
    """
    Conversion from an Iterator.
    """

    @classmethod
    def from_iter(cls, into_iter: Moved[IntoIterator[Item]], /) -> Self:
        """
        Creates a value from an iterator.
        """
        ...
