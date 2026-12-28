from abc import ABC
from abc import abstractmethod
from collections.abc import Generator
from contextlib import contextmanager
from threading import Condition
from threading import Lock
from types import TracebackType
from typing import ClassVar
from typing import Self
from typing import override

_lock: Lock = Lock()
_condition = Condition(_lock)

_readers: dict[int, dict[int, int]] = {}  # object id -> {thread: count}
_writers: dict[int, int] = {}  # object id -> thread
_waiting_writers: dict[int, int] = {}


class Ref[T](ABC):
    def __init__(self, val: T) -> None:
        self._released = False
        self._taken = False
        self.__val = val

    @abstractmethod
    def take(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def release(self) -> None:
        raise NotImplementedError

    def _val_id(self) -> int:
        return id(self.__val)

    def __invert__(self) -> T:
        if not self._taken or self._released:
            raise RuntimeError("borrow is not active")
        return self.__val

    def __enter__(self) -> Self:
        self.take()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        tb: TracebackType | None = None,
    ) -> None:
        self.release()


class ImmutableRef[T](Ref[T]):
    _refs: ClassVar[dict[int, int]] = dict()  # ref -> count

    def __init__(self, val: T, wait: bool = False) -> None:
        super().__init__(val)
        self.__wait = wait

    @override
    def take(self) -> None:
        id_ = self._val_id()

        with _condition:
            if self._released or self._taken:
                raise RuntimeError("refs are single use")

            def available() -> bool:
                return (
                    id_ not in MutableRef._refs
                    and _waiting_writers.get(id_, 0) == 0
                )

            if self.__wait:
                _condition.wait_for(available)
            elif not available():
                raise RuntimeError("object is already borrowed")

            ImmutableRef._refs[id_] = ImmutableRef._refs.get(id_, 0) + 1
            self._taken = True

    @override
    def release(self) -> None:
        id_ = self._val_id()
        with _condition:
            if not self._taken or self._released:
                return

            ImmutableRef._refs[id_] -= 1

            if ImmutableRef._refs[id_] <= 0:
                del ImmutableRef._refs[id_]

            self._released = True
            _condition.notify_all()


class MutableRef[T](Ref[T]):
    _refs: ClassVar[set[int]] = set()

    def __init__(self, val: T, wait: bool = False) -> None:
        super().__init__(val)
        self.__wait = wait

    @override
    def take(self) -> None:
        id_ = self._val_id()

        with _condition:
            if self._released or self._taken:
                raise RuntimeError("refs are single use")

            def available() -> bool:
                return (
                    id_ not in MutableRef._refs
                    and id_ not in ImmutableRef._refs
                )

            if self.__wait:
                _waiting_writers[id_] = _waiting_writers.get(id_, 0) + 1

                try:
                    _condition.wait_for(available)
                finally:
                    _waiting_writers[id_] -= 1

                    if _waiting_writers[id_] == 0:
                        del _waiting_writers[id_]

            elif not available():
                raise RuntimeError("object is already borrowed")

            MutableRef._refs.add(id_)
            self._taken = True

    @override
    def release(self) -> None:
        id_ = self._val_id()

        with _condition:
            if not self._taken or self._released:
                return

            MutableRef._refs.remove(id_)

            self._released = True
            _condition.notify_all()


def borrow_mut[T](obj: T) -> MutableRef[T]:
    return MutableRef(obj)


def borrow[T](obj: T) -> Ref[T]:
    return ImmutableRef(obj)


def borrow_mut_wait[T](obj: T) -> MutableRef[T]:
    return MutableRef(obj, wait=True)


def borrow_wait[T](obj: T) -> Ref[T]:
    return ImmutableRef(obj, wait=True)


def is_borrowed(obj: object) -> bool:
    with _condition:
        return is_borrowed_unsynced(obj)


def is_borrowed_unsynced(obj: object) -> bool:
    return id(obj) in MutableRef._refs or id(obj) in ImmutableRef._refs


@contextmanager
def prevent_borrow() -> Generator[None]:
    try:
        _condition.acquire()
        yield None
    finally:
        _condition.release()
