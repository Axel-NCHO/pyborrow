from collections.abc import Callable
from collections.abc import Generator
from contextlib import contextmanager
from copy import copy
from typing import Any
from typing import Concatenate
from typing import Self
from typing import cast

from pyborrow.ref import MutableRef
from pyborrow.ref import Ref
from pyborrow.ref import borrow
from pyborrow.ref import borrow_mut
from pyborrow.ref import borrow_mut_wait
from pyborrow.ref import borrow_wait
from pyborrow.ref import not_borrowed


class Moved[O]:
    __slots__ = ("__owned",)

    def __init__(self, owned: O) -> None:
        self.__owned: O | None = owned

    def take(self) -> O:
        if (owned := self.__owned) is None:
            raise RuntimeError("owned value was already taken after move")
        self.__owned = None
        return owned


class Owned[T]:
    __slots__ = ("__obj", "__valid")

    def __init__(self, obj: T) -> None:
        self.__obj: T | None = obj
        self.__valid = True

    def __invert__(self) -> T:
        return self.get()

    def __eq__(self, value: object, /) -> bool:
        if isinstance(value, Owned):
            return bool(value.get() == self.get())
        if isinstance(value, type(self.get())):
            return bool(value == self.get())
        return NotImplemented

    def move(self) -> Moved[Self]:
        with not_borrowed(self.__obj):
            self.get()  # raises if already moved
            new = copy(self)  # skip the subclass __init__
            if self.__obj is self:
                new.__obj = cast(T, new)
                getattr(self, "__dict__", {}).clear()
            self.__valid = False
            self.__obj = None
        return Moved(new)

    @contextmanager
    def destroy(self) -> Generator[Self]:
        try:
            yield self
        finally:
            self.move()

    def get(self) -> T:
        if not self.__valid:
            raise RuntimeError("value was moved")

        return self.__get()

    def borrow(self) -> Ref[T]:
        return borrow(self.get(), check=self.get)

    def borrow_mut(self) -> MutableRef[T]:
        return borrow_mut(self.get(), check=self.get)

    def borrow_wait(self) -> Ref[T]:
        return borrow_wait(self.get(), check=self.get)

    def borrow_mut_wait(self) -> MutableRef[T]:
        return borrow_mut_wait(self.get(), check=self.get)

    def __get(self) -> T:
        return cast(T, self.__obj)


type Borrowable[T] = Owned[T] | Ref[T]


def reads_wait[T, **P, R](
    fn: Callable[Concatenate[Any, Ref[T], P], R],
) -> Callable[Concatenate[Owned[T], P], R]:
    name = cast(Any, fn).__name__

    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow_wait() as ref:
            return cast(R, getattr(type(self), name)(ref, *args, **kwargs))

    return method


def reads_wait_cls_bound[T, **P, R](
    fn: Callable[Concatenate[Ref[T], P], R],
) -> Callable[Concatenate[Owned[T], P], R]:
    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow_wait() as ref:
            return fn(ref, *args, **kwargs)

    return method


def mutates_wait[T, **P, R](
    fn: Callable[Concatenate[Any, MutableRef[T], P], R],
) -> Callable[Concatenate[Owned[T], P], R]:
    name = cast(Any, fn).__name__

    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow_mut_wait() as ref:
            return cast(R, getattr(type(self), name)(ref, *args, **kwargs))

    return method


def mutates_wait_cls_bound[T, **P, R](
    fn: Callable[Concatenate[MutableRef[T], P], R],
) -> Callable[Concatenate[Owned[T], P], R]:
    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow_mut_wait() as ref:
            return fn(ref, *args, **kwargs)

    return method


def moves[O: Owned[Any], **P, R](
    fn: Callable[Concatenate[Any, Moved[O], P], R],
) -> Callable[Concatenate[O, P], R]:
    name = cast(Any, fn).__name__

    def method(self: O, /, *args: P.args, **kwargs: P.kwargs) -> R:
        return cast(R, getattr(type(self), name)(self.move(), *args, **kwargs))

    return method


def moves_cls_bound[O: Owned[Any], **P, R](
    fn: Callable[Concatenate[Moved[O], P], R],
) -> Callable[Concatenate[O, P], R]:
    def method(self: O, /, *args: P.args, **kwargs: P.kwargs) -> R:
        return fn(self.move(), *args, **kwargs)

    return method
