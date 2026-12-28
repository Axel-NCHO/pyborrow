from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Self
from typing import cast

from pyborrow.ref import MutableRef
from pyborrow.ref import Ref
from pyborrow.ref import borrow
from pyborrow.ref import borrow_mut
from pyborrow.ref import borrow_mut_wait
from pyborrow.ref import borrow_wait
from pyborrow.ref import is_borrowed
from pyborrow.ref import is_borrowed_unsynced
from pyborrow.ref import prevent_borrow


class Moved[T]:
    def __init__(self, owned: Owned[T]) -> None:
        self.__owned: Owned[T] | None = owned

    def take(self) -> Owned[T]:
        if (owned := self.__owned) is None:
            raise RuntimeError("owned value was already taken after move")
        self.__owned = None
        return owned


class Owned[T]:
    def __init__(self, obj: T) -> None:
        self.__obj: T | None = obj
        self.__valid = True

    def __invert__(self) -> T:
        return self.get()

    def move(self) -> Moved[T]:
        if not self.__valid:
            raise RuntimeError("value already moved")

        with prevent_borrow():
            if is_borrowed_unsynced(self.__obj):
                raise RuntimeError("cannot move borrowed object")

            self.__valid = False
            new = Owned(self.__get())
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
        return borrow(self.get())

    def borrow_mut(self) -> MutableRef[T]:
        return borrow_mut(self.get())

    def borrow_wait(self) -> Ref[T]:
        return borrow_wait(self.get())

    def borrow_mut_wait(self) -> MutableRef[T]:
        return borrow_mut_wait(self.get())

    def __get(self) -> T:
        return cast(T, self.__obj)
