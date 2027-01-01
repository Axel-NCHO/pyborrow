import inspect
from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Generator
from contextlib import contextmanager
from copy import copy
from functools import wraps
from threading import Condition
from threading import Lock
from threading import get_ident
from types import TracebackType
from typing import Any
from typing import Concatenate
from typing import Never
from typing import Protocol
from typing import Self
from typing import cast
from typing import final
from typing import override
from weakref import WeakValueDictionary

from pyborrow._display import panic_display

IMMUTABLE = (type(None), bool, int, float, str, bytes)


class Moved[O]:
    __slots__ = ("__owned",)

    def __init__(self, owned: O) -> None:
        self.__owned: O | None = owned

    def take(self) -> O:
        if (owned := self.__owned) is None:
            panic_display("owned value was already taken after move")
        self.__owned = None
        return owned


class Clone(ABC):
    @abstractmethod
    def _clone(self) -> Self:
        raise NotImplementedError

    @final
    def clone(self) -> Self:
        obj: Self = self._clone()
        actually_cloned = self is not obj

        if (
            isinstance(self, Owned)
            and isinstance(obj, Owned)
            and type(self.get()) not in IMMUTABLE
        ):
            actually_cloned = actually_cloned and self.get() is not obj.get()

        if not actually_cloned:
            panic_display("clone must produce a different object")

        return obj


class Default(Protocol):
    @classmethod
    def default(cls) -> Self: ...


def clone[T: None | int | bool | float | str | bytes](obj: T, /) -> T:
    return obj  # these are immutable anyway


def clone_owned[T: None | int | bool | float | str | bytes](
    obj: Owned[T], /
) -> Owned[T]:
    return Owned(clone(obj.get()))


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
            panic_display("value was moved")

        return self.__get()

    def borrow(self) -> ImmutableRef[T]:
        return borrow(self.get(), check=self.get)

    def borrow_mut(self) -> MutableRef[T]:
        return borrow_mut(self.get(), check=self.get)

    def borrow_wait(self) -> ImmutableRef[T]:
        return borrow_wait(self.get(), check=self.get)

    def borrow_mut_wait(self) -> MutableRef[T]:
        return borrow_mut_wait(self.get(), check=self.get)

    def __get(self) -> T:
        return cast(T, self.__obj)


type Borrowable[T] = Owned[T] | Ref[T]

type FnCreatesImmutableRef[T, **P] = Callable[
    Concatenate[T, P], ImmutableRef[T]
]
type FnCreatesMutableRef[T, **P] = Callable[Concatenate[T, P], MutableRef[T]]
type FnCreatesRef[T, **P] = (
    FnCreatesImmutableRef[T, P] | FnCreatesMutableRef[T, P]
)

type BoundFnReads[T, **P, R] = Callable[  # Any refers to "cls"/"self"
    Concatenate[Any, ImmutableRef[T], P], R
]
type BoundFnMutates[T, **P, R] = Callable[Concatenate[Any, MutableRef[T], P], R]
type FnReads[T, **P, R] = Callable[Concatenate[ImmutableRef[T], P], R]
type FnMutates[T, **P, R] = Callable[Concatenate[MutableRef[T], P], R]
type FnHidesBorrow[T, **P, R] = Callable[Concatenate[Owned[T], P], R]
type BoundFnMoves[O, **P, R] = Callable[Concatenate[Any, Moved[O], P], R]
type FnMoves[O: Owned[Any], **P, R] = Callable[Concatenate[Moved[O], P], R]
type FnHidesMove[O: Owned[Any], **P, R] = Callable[Concatenate[O, P], R]


def reads[T, **P, R](
    fn: BoundFnReads[T, P, R],
) -> FnHidesBorrow[T, P, R]:
    """
    Wraps a bound method fn with a function that borrows the associated object
    before executing fn with the newly created immutable reference.
    The wrapper waits if the object cannot be borrowed immediately, and
    the reference is dropped when fn exits.
    """
    check_exits_before_borrow_ends(fn)
    name = cast(Any, fn).__name__

    @wraps(fn)
    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow_wait() as ref:
            return cast(R, getattr(type(self), name)(ref, *args, **kwargs))

    return method


def reads_nowait[T, **P, R](
    fn: BoundFnReads[T, P, R],
) -> FnHidesBorrow[T, P, R]:
    """
    Wraps a bound method fn with a function that borrows the associated object
    before executing fn with the newly created immutable reference.
    The wrapper does not wait if the object cannot be borrowed immediately, which raises ("panic").
    The reference is dropped when fn exits.
    """
    check_exits_before_borrow_ends(fn)
    name = cast(Any, fn).__name__

    @wraps(fn)
    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow() as ref:
            return cast(R, getattr(type(self), name)(ref, *args, **kwargs))

    return method


def reads_fn[T, **P, R](
    fn: FnReads[T, P, R],
) -> FnHidesBorrow[T, P, R]:
    """
    Wraps a free function fn with a function that borrows the associated object
    before executing fn with the newly created immutable reference.
    The wrapper waits if the object cannot be borrowed immediately, and
    the reference is dropped when fn exits.
    """
    check_exits_before_borrow_ends(fn)

    @wraps(fn)
    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow_wait() as ref:
            return fn(ref, *args, **kwargs)

    return method


def reads_fn_nowait[T, **P, R](
    fn: FnReads[T, P, R],
) -> FnHidesBorrow[T, P, R]:
    """
    Wraps a free function fn with a function that borrows the associated object
    before executing fn with the newly created immutable reference.
    The wrapper does not wait if the object cannot be borrowed immediately, which raises ("panic").
    The reference is dropped when fn exits.
    """
    check_exits_before_borrow_ends(fn)

    @wraps(fn)
    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow() as ref:
            return fn(ref, *args, **kwargs)

    return method


def mutates[T, **P, R](
    fn: BoundFnMutates[T, P, R],
) -> FnHidesBorrow[T, P, R]:
    """
    Wraps a bound method fn with a function that borrows the associated object
    before executing fn with the newly created mutable reference.
    The wrapper waits if the object cannot be borrowed immediately, and
    the reference is dropped when fn exits.
    """
    check_exits_before_borrow_ends(fn)
    name = cast(Any, fn).__name__

    @wraps(fn)
    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow_mut_wait() as ref:
            return cast(R, getattr(type(self), name)(ref, *args, **kwargs))

    return method


def mutates_nowait[T, **P, R](
    fn: BoundFnMutates[T, P, R],
) -> FnHidesBorrow[T, P, R]:
    """
    Wraps a bound method fn with a function that borrows the associated object
    before executing fn with the newly created mutable reference.
    The wrapper does not wait if the object cannot be borrowed immediately, which raises ("panic").
    The reference is dropped when fn exits.
    """
    check_exits_before_borrow_ends(fn)
    name = cast(Any, fn).__name__

    @wraps(fn)
    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow_mut() as ref:
            return cast(R, getattr(type(self), name)(ref, *args, **kwargs))

    return method


def mutates_fn[T, **P, R](
    fn: FnMutates[T, P, R],
) -> FnHidesBorrow[T, P, R]:
    """
    Wraps a free function fn with a function that borrows the associated object
    before executing fn with the newly created mutable reference.
    The wrapper waits if the object cannot be borrowed immediately, and
    the reference is dropped when fn exits.
    """
    check_exits_before_borrow_ends(fn)

    @wraps(fn)
    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow_mut_wait() as ref:
            return fn(ref, *args, **kwargs)

    return method


def mutates_fn_nowait[T, **P, R](
    fn: FnMutates[T, P, R],
) -> FnHidesBorrow[T, P, R]:
    """
    Wraps a free function fn with a function that borrows the associated object
    before executing fn with the newly created mutable reference.
    The wrapper does not wait if the object cannot be borrowed immediately, which raises ("panic").
    The reference is dropped when fn exits.
    """
    check_exits_before_borrow_ends(fn)

    @wraps(fn)
    def method(self: Owned[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self.borrow_mut() as ref:
            return fn(ref, *args, **kwargs)

    return method


def moves[O: Owned[Any], **P, R](
    fn: BoundFnMoves[O, P, R],
) -> FnHidesMove[O, P, R]:
    """
    Wraps a bound method with a function that moves the associated object before
    executing fn with the moved object.
    The wrapper does not wait if the object cannot be moved immediately, which raises ("panics").
    """
    check_exits_before_borrow_ends(fn)
    name = cast(Any, fn).__name__

    def method(self: O, /, *args: P.args, **kwargs: P.kwargs) -> R:
        return cast(R, getattr(type(self), name)(self.move(), *args, **kwargs))

    return method


def moves_fn[O: Owned[Any], **P, R](
    fn: FnMoves[O, P, R],
) -> FnHidesMove[O, P, R]:
    """
    Wraps a free function with a function that moves the associated object before
    executing fn with the moved object.
    The wrapper does not wait if the object cannot be moved immediately, which raises ("panics").
    """
    check_exits_before_borrow_ends(fn)

    @wraps(fn)
    def method(self: O, /, *args: P.args, **kwargs: P.kwargs) -> R:
        return fn(self.move(), *args, **kwargs)

    return method


def check_exits_before_borrow_ends(fn: Callable[..., Any]) -> None:
    if (
        inspect.isgeneratorfunction(fn)
        or inspect.iscoroutinefunction(fn)
        or inspect.isasyncgenfunction(fn)
    ):
        raise TypeError("body would run after the borrows are released")


# --- refs ---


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


class Ref[T](ABC):
    __slots__ = (
        "_val",
        "_wait",
        "_state",
        "_owner",
        "_released",
        "_check",
        "_pending_enter",
    )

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
        self._pending_enter = False

    def __invert__(self) -> T:
        if not self.is_active():
            panic_display("borrow is not active")
        return self._val

    def __eq__(self, value: object, /) -> bool:
        self._ensure_is_active()
        if isinstance(value, Ref):
            value._ensure_is_active()
            return bool(self._val == value._val)
        if isinstance(value, type(self._val)):
            return self._val == value
        return NotImplemented

    def __enter__(self) -> Self:
        with self._state.cond:
            if self._pending_enter and self.is_active():
                self._pending_enter = False
                return self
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

    def _ensure_is_active(self) -> None:
        if self.is_active():
            return
        panic_display("borrow is not active")

    def _ensure_never_taken(self) -> None:
        if self._owner is not None or self._released:
            panic_display("refs are single use")

    def _ensure_value_exists(self) -> None:
        if self._check is not None:
            self._check()

    def take(self) -> None:
        s = self._state
        me = get_ident()
        with s.cond:
            self._ensure_never_taken()
            self._acquire(s, me)
            try:
                # _acquire may have waited, releasing the lock in the meantime.
                # The ref may therefore have been taken or moved by another thread.
                self._ensure_never_taken()
                # for Owned, tie the Ref to the validiy of the Owned
                self._ensure_value_exists()
                self._owner = me
            except RuntimeError:
                self._drop(s, me)
                s.cond.notify_all()
                raise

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

    def borrow(self) -> ImmutableRef[Self]:
        self._ensure_is_active()
        return borrow(self, check=self._ensure_is_active)

    def borrow_mut(self) -> MutableRef[Self]:
        self._ensure_is_active()
        return borrow_mut(self, check=self._ensure_is_active)

    def borrow_wait(self) -> ImmutableRef[Self]:
        self._ensure_is_active()
        return borrow_wait(self, check=self._ensure_is_active)

    def borrow_mut_wait(self) -> MutableRef[Self]:
        self._ensure_is_active()
        return borrow_mut_wait(self, check=self._ensure_is_active)

    @abstractmethod
    def _acquire(self, s: _State, me: int) -> None:
        raise NotImplementedError

    @abstractmethod
    def _drop(self, s: _State, owner: int) -> None:
        raise NotImplementedError


class ImmutableRef[T](Ref[T], Clone):
    __slots__ = ()

    @override
    def _acquire(self, s: _State, me: int) -> None:
        # check not already holding a write lock
        if self._wait and s.writer == me:
            panic_display("would deadlock")

        def available() -> bool:
            return s.writer is None and (
                me in s.readers or s.waiting_writers == 0
            )

        if self._wait:
            s.cond.wait_for(available)
        elif not available():
            panic_display("object is already borrowed")

        s.readers[me] = s.readers.get(me, 0) + 1

    @override
    def _drop(self, s: _State, owner: int) -> None:
        s.readers[owner] -= 1
        if s.readers[owner] == 0:
            del s.readers[owner]

    @override
    def _clone(self) -> Self:
        """
        Creates a sibling, a new ref on the same underlying data.
        Waits if not available.
        """
        return cast(Self, borrow_wait(self._val, check=self._check))

    def clone_no_wait(self) -> ImmutableRef[T]:
        """
        Creates a sibling, a new ref on the same underlying data.
        Does not waits if not available, raises instead.
        """
        return cast(Self, borrow(self._val, check=self._check))


class MutableRef[T](Ref[T]):
    __slots__ = ()

    @override
    def _acquire(self, s: _State, me: int) -> None:
        # check not already holding lock
        if self._wait and (s.writer == me or me in s.readers):
            panic_display("would deadlock")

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
            panic_display("object is already borrowed")

        s.writer = me

    @override
    def _drop(self, s: _State, owner: int) -> None:
        s.writer = None

    def move(self) -> Moved[Self]:
        # Reborrows of this ref are tracked on the state of the ref itself
        reborrows = _state_for(self)
        with reborrows.cond:
            s = self._state
            with s.cond:
                if self._released:
                    panic_display("cannot move a released or moved ref")
                # a never-taken ref has no owner and holds no lock
                if self._owner not in (None, get_ident()):
                    panic_display("only the owning thread can move a ref")
                if reborrows.writer is not None or reborrows.readers:
                    panic_display("cannot move a ref while it is borrowed")

                new = type(self)(self._val, wait=self._wait, check=self._check)
                new._owner = self._owner
                # only an already-active ref skips take() on `with`
                new._pending_enter = self._owner is not None
                self._released = True  # deactivate the old ref
                return Moved(new)


def borrow_mut[T](
    obj: T, check: Callable[[], object] | None = None
) -> MutableRef[T]:
    return MutableRef(obj, check=check)


def borrow[T](
    obj: T, check: Callable[[], object] | None = None
) -> ImmutableRef[T]:
    return ImmutableRef(obj, check=check)


def borrow_mut_wait[T](
    obj: T, check: Callable[[], object] | None = None
) -> MutableRef[T]:
    return MutableRef(obj, wait=True, check=check)


def borrow_wait[T](
    obj: T, check: Callable[[], object] | None = None
) -> ImmutableRef[T]:
    return ImmutableRef(obj, wait=True, check=check)


@contextmanager
def not_borrowed(obj: object) -> Generator[None]:
    s = _state_for(obj)
    with s.cond:
        if s.writer is not None or s.readers or s.waiting_writers:
            panic_display("cannot move a borrowed value")
        yield


def make_owned[T: Borrowable[Any]](obj: T) -> T:
    """
    Makes sure an Owned or Ref is owned.
    Owned and MutableRef are simply moved which invalidates the previous object.
    ImmutableRef id cloned, creating a new ref on the same underlying data.
    """
    if isinstance(obj, (Owned, MutableRef)):
        return cast(T, obj.move().take())
    elif isinstance(obj, ImmutableRef):
        return obj.clone()
    else:
        _unsupported_type(type(obj))


def _unsupported_type(_type: type[Any]) -> Never:
    panic_display(f"unsupported type: {_type}")
