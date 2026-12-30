from collections.abc import Callable
from collections.abc import Generator
from contextlib import contextmanager
from threading import Condition
from threading import Lock
from threading import get_ident
from types import TracebackType
from typing import Self
from typing import cast
from typing import override
from weakref import WeakValueDictionary


class _State:
    __slots__ = ("cond", "readers", "writer", "waiting_writers", "__weakref__")

    def __init__(self) -> None:
        self.cond = Condition()  # one lock per object
        self.readers: dict[int, int] = {}  # thread -> count
        self.writer: int | None = None  # owning thread
        self.waiting_writers = 0


_registry_lock = Lock()
_registry: WeakValueDictionary[int, _State] = WeakValueDictionary()


def _state_for(obj: object) -> _State:
    with _registry_lock:
        state = _registry.get(id(obj))
        if state is None:
            state = _registry[id(obj)] = _State()
        return state


class Ref[T]:
    __slots__ = ("_val", "_wait", "_state", "_owner", "_released", "_check")

    def __init__(
        self,
        val: T,
        wait: bool = False,
        check: Callable[[], object] | None = None,
    ) -> None:
        self._val = val
        self._wait = wait
        self._state = _state_for(val)
        self._owner: int | None = None
        self._released = False
        self._check = check

    def __invert__(self) -> T:
        if not self.is_active():
            raise RuntimeError("borrow is not active")
        return self._val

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

    def is_active(self) -> bool:
        return self._owner is not None and not self._released

    def ensure_is_active(self) -> None:
        if self.is_active():
            return
        raise RuntimeError("borrow is not active")

    def take(self) -> None:
        s = self._state
        me = get_ident()
        with s.cond:
            if self._owner is not None:
                raise RuntimeError("refs are single use")
            self._acquire(s, me)
            try:
                # for Owned, tie the Ref to the validiy of the Owned
                if self._check is not None:
                    self._check()
            except RuntimeError:
                self._drop(s, me)
                s.cond.notify_all()
                raise
            self._owner = me

    def release(self) -> None:
        s = self._state
        with s.cond:
            if not self.is_active():
                return
            self._owner = cast(
                int, self._owner
            )  # active means owner is not None
            self._drop(s, self._owner)
            self._released = True
            s.cond.notify_all()

    def borrow(self) -> Ref[Self]:
        return borrow(self, check=self.ensure_is_active)

    def borrow_mut(self) -> MutableRef[Self]:
        return borrow_mut(self, check=self.ensure_is_active)

    def borrow_wait(self) -> Ref[Self]:
        return borrow_wait(self, check=self.ensure_is_active)

    def borrow_mut_wait(self) -> MutableRef[Self]:
        return borrow_mut_wait(self, check=self.ensure_is_active)

    def _acquire(self, s: _State, me: int) -> None:
        raise NotImplementedError

    def _drop(self, s: _State, owner: int) -> None:
        raise NotImplementedError


class ImmutableRef[T](Ref[T]):
    __slots__ = ()

    @override
    def _acquire(self, s: _State, me: int) -> None:
        if self._wait and s.writer == me:
            raise RuntimeError("would deadlock")

        def available() -> bool:
            return s.writer is None and (
                me in s.readers or s.waiting_writers == 0
            )

        if self._wait:
            s.cond.wait_for(available)
        elif not available():
            raise RuntimeError("object is already borrowed")

        s.readers[me] = s.readers.get(me, 0) + 1

    @override
    def _drop(self, s: _State, owner: int) -> None:
        s.readers[owner] -= 1
        if s.readers[owner] == 0:
            del s.readers[owner]


class MutableRef[T](Ref[T]):
    __slots__ = ()

    @override
    def _acquire(self, s: _State, me: int) -> None:
        if self._wait and (s.writer == me or me in s.readers):
            raise RuntimeError("would deadlock")

        def available() -> bool:
            return s.writer is None and not s.readers

        if self._wait:
            s.waiting_writers += 1
            try:
                s.cond.wait_for(available)
            finally:
                s.waiting_writers -= 1
                s.cond.notify_all()
        elif not available():
            raise RuntimeError("object is already borrowed")

        s.writer = me

    @override
    def _drop(self, s: _State, owner: int) -> None:
        s.writer = None


def borrow_mut[T](
    obj: T, check: Callable[[], object] | None = None
) -> MutableRef[T]:
    return MutableRef(obj, check=check)


def borrow[T](obj: T, check: Callable[[], object] | None = None) -> Ref[T]:
    return ImmutableRef(obj, check=check)


def borrow_mut_wait[T](
    obj: T, check: Callable[[], object] | None = None
) -> MutableRef[T]:
    return MutableRef(obj, wait=True, check=check)


def borrow_wait[T](obj: T, check: Callable[[], object] | None = None) -> Ref[T]:
    return ImmutableRef(obj, wait=True, check=check)


@contextmanager
def not_borrowed(obj: object) -> Generator[None]:
    s = _state_for(obj)
    with s.cond:
        if s.writer is not None or s.readers or s.waiting_writers:
            raise RuntimeError("cannot move a borrowed value")
        yield
