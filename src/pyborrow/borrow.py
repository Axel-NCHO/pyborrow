"""
Runtime emulation of Rust's ownership and borrowing rules.

Objects form ownership trees: assigning a Tracked object to an attribute of
another makes it a child. Borrowing an object also borrows everything below it.
All borrow state of a tree is protected by the lock of the tree's root.
"""

import inspect
import weakref
from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Generator
from contextlib import AbstractContextManager
from contextlib import ExitStack
from contextlib import contextmanager
from contextlib import nullcontext
from contextvars import ContextVar
from functools import wraps
from operator import methodcaller
from threading import Condition
from threading import Lock
from threading import get_ident
from types import TracebackType
from typing import Any
from typing import ClassVar
from typing import Concatenate
from typing import Never
from typing import Self
from typing import cast
from typing import final
from typing import overload
from typing import override
from weakref import ReferenceType

from pyborrow._display import panic_display

IMMUTABLE = (type(None), bool, int, float, str, bytes)

# bookkeeping slots of Tracked, never treated as user fields
_META = ("_borrow_parent", "_borrow_lock", "_borrow_state")
_IGNORED_FIELDS = ("__dict__", "__weakref__", *_META)
_UNSET = object()


# --- borrow state and ownership tree ---

_anchors: weakref.WeakValueDictionary[int, Owned[Any]] = (
    weakref.WeakValueDictionary()
)
_anchors_lock = Lock()


_in_clone: ContextVar[list[Tracked] | None] = ContextVar(
    "_in_clone", default=None
)
"""
Objects being cloned in this thread
"""
_fake_clone_detected: ContextVar[bool] = ContextVar(
    "_fake_clone_detected", default=False
)
"""
Remembers that a fake clone happened, even if _clone swallows _FakeCloneError
with a broad except and returns something anyway.
"""


def _anchor(obj: object) -> Tracked:
    """The object that holds the borrow state for obj."""
    if isinstance(obj, Tracked):
        return obj
    with _anchors_lock:
        anchor = _anchors.get(id(obj))
        if anchor is None:
            # the anchor keeps obj alive, so its id can't be reused
            anchor = _anchors[id(obj)] = Owned(obj)
        return anchor


class _State:
    """Borrow state of one object. Guarded by the lock of its root."""

    __slots__ = ("readers", "writer", "writers", "direct", "waiting_writers")

    def __init__(self) -> None:
        self.readers: dict[int, int] = {}  # thread -> count
        self.writer: int | None = None  # thread holding mutable access
        self.writers = 0  # number of mutable borrows covering the object
        self.direct = False  # the object itself is mutably borrowed
        self.waiting_writers = 0

    def free_for(self, me: int) -> bool:
        """
        True if there is no writer, or if this thread only has mutable access
        through an ancestor, in which case it may reborrow.
        """
        return self.writer is None or (self.writer == me and not self.direct)


class Tracked:
    """
    Base class of objects whose attribute writes are checked against borrows,
    and which can own other Tracked objects.
    """

    __slots__ = (*_META, "__weakref__")
    _internal: ClassVar[frozenset[str]] = frozenset()  # written unchecked

    _borrow_parent: ReferenceType["Tracked"] | None
    _borrow_lock: Condition
    _borrow_state: _State

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        self = super().__new__(cls)
        object.__setattr__(self, "_borrow_parent", None)
        object.__setattr__(self, "_borrow_lock", Condition())  # used while root
        object.__setattr__(self, "_borrow_state", _State())
        return self

    def __setattr__(self, name: str, value: Any, /) -> None:
        if name in _META or name in self._internal:
            object.__setattr__(self, name, value)
            return

        child = value if _is_child(value) else None
        involved = (self,) if child is None else (self, child)
        with _locked(*involved):
            _ensure_writable(self)
            others = self._fields()
            old = others.pop(name, None)
            replaced = old is not value and _is_child(old)
            if replaced:
                _ensure_replaceable(cast(Tracked, old))
            if child is not None:
                _attach(self, child)
            object.__setattr__(self, name, value)
            # detach the old child, unless another field still holds it
            if replaced and all(old is not v for v in others.values()):
                cast(Tracked, old)._borrow_parent = None

    def __delattr__(self, name: str, /) -> None:
        if name in _META or name in self._internal:
            object.__delattr__(self, name)
            return

        with _locked(self):
            _ensure_writable(self)
            others = self._fields()
            old = others.pop(name, None)
            orphaned = _is_child(old) and all(
                old is not v for v in others.values()
            )
            if orphaned:
                _ensure_replaceable(old)
            object.__delattr__(self, name)
            if orphaned:
                old._borrow_parent = None

    def _fields(self) -> dict[str, Any]:
        """
        All attributes, whether stored in __dict__ or in __slots__.
        """
        fields = dict(getattr(self, "__dict__", {}))
        for cls in type(self).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            for name in (slots,) if isinstance(slots, str) else slots:
                if name in _IGNORED_FIELDS:
                    continue
                if name.startswith("__") and not name.endswith("__"):
                    name = f"_{cls.__name__.lstrip('_')}{name}"  # mangling
                value = getattr(self, name, _UNSET)
                if value is not _UNSET:
                    fields[name] = value
        return fields

    def _children(self) -> list[Any]:
        return [
            value
            for name, value in self._fields().items()
            if name not in self._internal and _is_child(value)
        ]


def _root_of(obj: Tracked) -> Tracked:
    for obj in _ancestors(obj):
        pass
    return obj


def _ancestors(obj: Tracked) -> Generator[Tracked]:
    while (parent := _parent_of(obj)) is not None:
        yield parent
        obj = parent


def _is_child(value: object) -> bool:
    return isinstance(value, Tracked) and not isinstance(value, Ref)


def _parent_of(obj: Tracked) -> Tracked | None:
    link = obj._borrow_parent
    return None if link is None else link()


def _reachable(obj: Tracked) -> Generator[Tracked]:
    """
    Yields obj first, then all its descendants.
    """
    seen: set[int] = set()
    stack = [obj]
    while stack:
        current = stack.pop()
        if id(current) not in seen:
            seen.add(id(current))
            yield current
            stack.extend(current._children())


def _ancestors_allow(obj: Tracked, me: int) -> bool:
    """
    False if another thread has mutable access to an ancestor.
    """
    while (parent := _parent_of(obj)) is not None:
        if parent._borrow_state.writer not in (None, me):
            return False
        obj = parent
    return True


def _ancestors_have_readers(obj: Tracked, me: int) -> bool:
    """
    True if any ancestor has an active reader (other than reborrowing mut).
    """
    while (parent := _parent_of(obj)) is not None:
        readers = parent._borrow_state.readers
        if readers and (len(readers) > 1 or me not in readers):
            return True
        obj = parent
    return False


@contextmanager
def _locked(*objs: Tracked) -> Generator[list[Condition]]:
    """
    Locks the roots of the trees containing the given objects.
    """
    while True:
        roots = [_root_of(o) for o in objs]
        # a fixed locking order prevents deadlocks between threads
        conds = sorted({r._borrow_lock for r in roots}, key=id)
        with ExitStack() as stack:
            for cond in conds:
                stack.enter_context(cond)
            # a root may have changed before we got its lock
            if all(_root_of(o) is r for o, r in zip(objs, roots)):
                yield conds
                return


def _ensure_writable(obj: Tracked) -> None:
    me = get_ident()
    state = obj._borrow_state
    if (
        any(owner != me for owner in state.readers)
        or state.writer not in (None, me)
        or not _ancestors_allow(obj, me)
    ):
        panic_display("object is borrowed")


def _ensure_replaceable(root: Tracked) -> None:
    """
    A child may be replaced by a thread mutably borrowing its parent.
    """
    me = get_ident()
    for obj in _reachable(root):
        s = obj._borrow_state
        if (
            s.readers
            or s.direct
            or s.waiting_writers
            or s.writer not in (None, me)
        ):
            panic_display("cannot replace a borrowed value")


def _ensure_unborrowed(root: Tracked) -> None:
    for obj in _reachable(root):
        s = obj._borrow_state
        if s.readers or s.writer is not None or s.waiting_writers:
            panic_display("cannot move a borrowed value")


def _attach(parent: Tracked, child: Tracked) -> None:
    """
    Makes parent the owner of child. The caller holds both locks.
    """
    if _parent_of(child) is parent:
        return
    if _parent_of(child) is not None or _root_of(parent) is child:
        active = _in_clone.get()
        if active is not None and child in active:
            _fake_clone_detected.set(True)
            raise _FakeCloneError
        panic_display("already owned, or would create a cycle")
    _ensure_unborrowed(child)
    child._borrow_parent = weakref.ref(parent)
    child._borrow_lock.notify_all()  # waiters must move to the new root


# --- owned values ---


_MOVE_TOKEN = object()


class Moved[O]:
    """
    A value in transit, which can be taken exactly once.
    """

    __slots__ = ("__owned",)

    def __init__(self, owned: O, _token: object) -> None:
        if _token is not _MOVE_TOKEN:
            panic_display("object was not moved")
        self.__owned: O | None = owned

    def take(self) -> O:
        if (owned := self.__owned) is None:
            panic_display("owned value was already taken after move")
        self.__owned = None
        return owned


class _FakeCloneError(RuntimeError):
    """
    Internal signal used when _clone() tries to re-attach an existing object.
    """


class Clone(Tracked, ABC):
    __slots__ = ()

    @abstractmethod
    def _clone(self) -> Self:
        raise NotImplementedError

    @final
    def clone(self) -> Self:
        tracked_objs: list[Tracked] = [
            self
        ]  # list of things that must not be reused
        if isinstance(self, Owned):
            inner = self.get()
            if _is_child(inner):
                tracked_objs.append(cast(Tracked, inner))

        token_objs = _in_clone.set([self])
        token_flag = _fake_clone_detected.set(False)
        try:
            obj: Self = self._clone()
        except _FakeCloneError:
            panic_display("clone must produce a different object")
        finally:
            fake = _fake_clone_detected.get()
            _in_clone.reset(token_objs)
            _fake_clone_detected.reset(token_flag)

        actually_cloned = (not fake) and (self is not obj)

        if (
            isinstance(self, Owned)
            and isinstance(obj, Owned)
            and type(self.get()) not in IMMUTABLE
        ):
            actually_cloned = actually_cloned and self.get() is not obj.get()

        if not actually_cloned:
            panic_display("clone must produce a different object")

        return obj


def clone[T: None | int | bool | float | str | bytes](obj: T, /) -> T:
    return obj  # these are immutable anyway


def clone_owned[T: None | int | bool | float | str | bytes](
    obj: Owned[T], /
) -> Owned[T]:
    return Owned(clone(obj.get()))


class Owned[T](Tracked):
    """
    Owner of a value. Subclasses own themselves with super().__init__(self).
    """

    __slots__ = ("__obj", "__valid")
    _internal = frozenset({"_Owned__obj", "_Owned__valid"})

    def __init__(self, obj: T) -> None:
        child = (
            cast(Tracked, obj) if obj is not self and _is_child(obj) else None
        )
        involved = (self,) if child is None else (self, child)
        with _locked(*involved):
            if child is not None:
                _attach(self, child)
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
        """
        Transfers the content to a new object and invalidates this one.
        """
        with _locked(self):
            self.get()  # raises if already moved
            if _parent_of(self) is not None:
                panic_display("cannot move a value out of its parent")
            _ensure_unborrowed(self)

            new = Tracked.__new__(type(self))
            fields = self._fields()
            for name, value in fields.items():
                object.__setattr__(new, name, new if value is self else value)
            for child in new._children():
                if _parent_of(child) is self:
                    child._borrow_parent = weakref.ref(new)

            for name in fields:
                if name not in self._internal:
                    object.__delattr__(self, name)
            self.__valid = False
            self.__obj = None
        return Moved(new, _MOVE_TOKEN)

    @contextmanager
    def destroy(self) -> Generator[None]:
        """
        self is moved when the cm exits.
        """
        try:
            yield
        finally:
            self.move()

    def forget(self) -> None:
        """
        self is moved but the new value is not returned
        which makes it inaccessible.
        """
        with self.destroy():
            pass

    def get(self) -> T:
        if not self.__valid:
            panic_display("value was moved")
        return cast(T, self.__obj)

    def borrow(self) -> ImmutableRef[T]:
        return borrow(self, check=self.get)

    def borrow_mut(self) -> MutableRef[T]:
        return borrow_mut(self, check=self.get)

    def borrow_wait(self) -> ImmutableRef[T]:
        return borrow_wait(self, check=self.get)

    def borrow_mut_wait(self) -> MutableRef[T]:
        return borrow_mut_wait(self, check=self.get)

    @override
    def _children(self) -> list[Any]:
        children = super()._children()
        obj = getattr(self, "_Owned__obj", None)
        if obj is not self and _is_child(obj):
            children.append(obj)
        return children


# --- refs ---


class Ref[T](Tracked, ABC):
    """
    A single use borrow of an Owned, or a reborrow of another Ref.
    T is the type returned by ~ref.
    """

    __slots__ = (
        "_val",
        "_wait",
        "_states",
        "_owner",
        "_released",
        "_check",
        "_pending_enter",
    )
    _internal = frozenset(__slots__)

    @overload
    def __init__(
        self,
        val: Owned[T],
        wait: bool = False,
        check: Callable[[], object] | None = None,
    ) -> None: ...

    @overload
    def __init__[R: Ref[Any]](
        self: Ref[R],
        val: R,
        wait: bool = False,
        check: Callable[[], object] | None = None,
    ) -> None: ...

    def __init__(
        self,
        val: Owned[Any] | Ref[Any],
        wait: bool = False,
        check: Callable[[], object] | None = None,
    ) -> None:
        self._val = _anchor(val)
        self._wait = wait
        self._states: list[_State] = []  # the first one is the target
        self._owner: int | None = None
        self._released = False
        self._check = check
        self._pending_enter = False

    def __invert__(self) -> T:
        self._ensure_is_active()
        if isinstance(self._val, Owned):
            return cast(T, self._val.get())
        return cast(T, self._val)  # reborrow

    def __eq__(self, value: object, /) -> bool:
        mine = ~self
        if isinstance(value, Ref):
            return bool(mine == ~value)
        if isinstance(value, type(mine)):
            return bool(mine == value)
        return NotImplemented

    def __enter__(self) -> Self:
        with _locked(self._val):
            # a moved ref is already active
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

    def take(self) -> None:
        """
        Acquires the borrow on the target and all its descendants.
        """
        me = get_ident()
        while True:
            with _locked(self._val) as (cond,):
                root = _root_of(self._val)
                states = [o._borrow_state for o in _reachable(self._val)]

                def ready() -> bool:
                    if isinstance(self, MutableRef) and _ancestors_have_readers(
                        self._val, me
                    ):
                        return False
                    return _ancestors_allow(self._val, me) and all(
                        self._available(s, me) for s in states
                    )

                self._ensure_never_taken()
                self._ensure_value_exists()
                if ready():
                    for index, s in enumerate(states):
                        self._add(s, me, index == 0)
                    self._states, self._owner = states, me
                    return
                if not self._wait:
                    panic_display("object is already borrowed")
                if any(self._own_conflict(s, me) for s in states):
                    panic_display("would deadlock")
                with self._queued(states, cond):
                    # also wake up if the tree moved under another root
                    cond.wait_for(
                        lambda: _root_of(self._val) is not root or ready()
                    )

    def release(self) -> None:
        with _locked(self._val) as (cond,):
            if not self.is_active():
                return
            for index, s in enumerate(self._states):
                self._drop(s, cast(int, self._owner), index == 0)
            self._released = True
            cond.notify_all()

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

    @override
    def _children(self) -> list[Any]:
        return []  # don't walk into the referent

    def _ensure_is_active(self) -> None:
        if not self.is_active():
            panic_display("borrow is not active")

    def _ensure_never_taken(self) -> None:
        if self._owner is not None or self._released:
            panic_display("refs are single use")

    def _ensure_value_exists(self) -> None:
        if self._check is not None:
            self._check()

    @abstractmethod
    def _own_conflict(self, s: _State, me: int) -> bool:
        """
        True if waiting would mean waiting for ourselves.
        """

    @abstractmethod
    def _available(self, s: _State, me: int) -> bool: ...

    @abstractmethod
    def _add(self, s: _State, me: int, target: bool) -> None: ...

    @abstractmethod
    def _drop(self, s: _State, owner: int, target: bool) -> None: ...

    @abstractmethod
    def _queued(
        self, states: list[_State], cond: Condition
    ) -> AbstractContextManager[None]:
        """
        Active while waiting for the borrow.
        """


class ImmutableRef[T](Ref[T], Clone):
    __slots__ = ()

    @override
    def _own_conflict(self, s: _State, me: int) -> bool:
        return s.writer == me and s.direct

    @override
    def _available(self, s: _State, me: int) -> bool:
        # new readers queue behind writers, unless we already have access
        return s.free_for(me) and (
            s.writer == me or me in s.readers or s.waiting_writers == 0
        )

    @override
    def _add(self, s: _State, me: int, target: bool) -> None:
        s.readers[me] = s.readers.get(me, 0) + 1

    @override
    def _drop(self, s: _State, owner: int, target: bool) -> None:
        s.readers[owner] -= 1
        if s.readers[owner] == 0:
            del s.readers[owner]

    @override
    def _queued(
        self, states: list[_State], cond: Condition
    ) -> AbstractContextManager[None]:
        return nullcontext()

    @override
    def _clone(self) -> Self:
        """
        Creates a sibling ref on the same data. Waits if needed.
        """
        return cast(Self, borrow_wait(self._val, check=self._check))

    def clone_no_wait(self) -> Self:
        """
        Creates a sibling ref on the same data. Raises if unavailable.
        """
        return cast(Self, borrow(self._val, check=self._check))


class MutableRef[T](Ref[T]):
    __slots__ = ()

    @override
    def _own_conflict(self, s: _State, me: int) -> bool:
        return me in s.readers or (s.writer == me and s.direct)

    @override
    def _available(self, s: _State, me: int) -> bool:
        return s.free_for(me) and not s.readers

    @override
    def _add(self, s: _State, me: int, target: bool) -> None:
        s.writer = me
        s.writers += 1
        if target:
            s.direct = True

    @override
    def _drop(self, s: _State, owner: int, target: bool) -> None:
        s.writers -= 1
        if target:
            s.direct = False
        if s.writers == 0:
            s.writer = None

    @override
    @contextmanager
    def _queued(self, states: list[_State], cond: Condition) -> Generator[None]:
        for s in states:
            s.waiting_writers += 1
        try:
            yield
        finally:
            for s in states:
                s.waiting_writers -= 1
            cond.notify_all()

    def move(self) -> Moved[Self]:
        """
        Transfers the borrow to a new ref and deactivates this one.
        """
        with _locked(self, self._val):
            if self._released:
                panic_display("cannot move a released or moved ref")
            if self._owner not in (None, get_ident()):
                panic_display("only the owning thread can move a ref")
            reborrows = self._borrow_state
            if reborrows.writer is not None or reborrows.readers:
                panic_display("cannot move a ref while it is borrowed")

            new = type(self)(
                cast(Any, self._val), wait=self._wait, check=self._check
            )
            new._owner = self._owner
            new._states = self._states
            new._pending_enter = self._owner is not None
            self._released = True
            return Moved(new, _MOVE_TOKEN)


# --- borrow functions ---


type Borrowable[T] = Owned[T] | Ref[T]


@overload
def borrow[T](
    obj: Owned[T], check: Callable[[], object] | None = None
) -> ImmutableRef[T]: ...
@overload
def borrow[R: Ref[Any]](
    obj: R, check: Callable[[], object] | None = None
) -> ImmutableRef[R]: ...
@overload
def borrow[T](
    obj: T, check: Callable[[], object] | None = None
) -> ImmutableRef[T]: ...
def borrow(obj: Any, check: Callable[[], object] | None = None) -> Any:
    """
    Creates an inactive immutable ref on obj, raising if unavailable.
    """
    return ImmutableRef(obj, check=check)


@overload
def borrow_mut[T](
    obj: Owned[T], check: Callable[[], object] | None = None
) -> MutableRef[T]: ...
@overload
def borrow_mut[R: Ref[Any]](
    obj: R, check: Callable[[], object] | None = None
) -> MutableRef[R]: ...
@overload
def borrow_mut[T](
    obj: T, check: Callable[[], object] | None = None
) -> MutableRef[T]: ...
def borrow_mut(obj: Any, check: Callable[[], object] | None = None) -> Any:
    """
    Creates an inactive mutable ref on obj, raising if unavailable.
    """
    return MutableRef(obj, check=check)


@overload
def borrow_wait[T](
    obj: Owned[T], check: Callable[[], object] | None = None
) -> ImmutableRef[T]: ...
@overload
def borrow_wait[R: Ref[Any]](
    obj: R, check: Callable[[], object] | None = None
) -> ImmutableRef[R]: ...
@overload
def borrow_wait[T](
    obj: T, check: Callable[[], object] | None = None
) -> ImmutableRef[T]: ...
def borrow_wait(obj: Any, check: Callable[[], object] | None = None) -> Any:
    """
    Creates an inactive immutable ref on obj, waiting if unavailable.
    """
    return ImmutableRef(obj, wait=True, check=check)


@overload
def borrow_mut_wait[T](
    obj: Owned[T], check: Callable[[], object] | None = None
) -> MutableRef[T]: ...
@overload
def borrow_mut_wait[R: Ref[Any]](
    obj: R, check: Callable[[], object] | None = None
) -> MutableRef[R]: ...
@overload
def borrow_mut_wait[T](
    obj: T, check: Callable[[], object] | None = None
) -> MutableRef[T]: ...
def borrow_mut_wait(obj: Any, check: Callable[[], object] | None = None) -> Any:
    """
    Creates an inactive mutable ref on obj, waiting if unavailable.
    """
    return MutableRef(obj, wait=True, check=check)


def make_owned[T: Borrowable[Any]](obj: T) -> T:
    """
    Makes sure an Owned or Ref is owned.
    Owned and MutableRef are moved, which invalidates the previous object.
    ImmutableRef is cloned, creating a new ref on the same data.

    If obj is already owned by a parent, use `detach(parent, obj)` which
    frees obj, but parent shouldn't be used afterwards.

    Ex::
        >>> from pyborrow.borrow import make_owned
        >>> from pyborrow.borrow import detach
        >>> x = Some(Owned(1))
        >>> y = make_owned(x) # ok
        >>> match y:
        ...     case Some(val):
        ...         z = make_owned(val)   # not ok
        ...         detach(y, val)  # detach first
        ...         z = make_owned(val)
        ...     case _: pass
        ...

    """
    if isinstance(obj, (Owned, MutableRef)):
        return cast(T, obj.move().take())
    if isinstance(obj, ImmutableRef):
        return cast(T, obj.clone())
    _unsupported_type(type(obj))


def detach(parent: Tracked, child: object) -> None:
    """
    Detaches `child` from `parent`'s ownership tree so it can be moved into
    a new owner without triggering `cannot move a value out of its parent`.

    Intended for destructuring a container that has already been consumed via
    `move()` / `Moved.take()`, or for custom ownership wrappers. No-ops if
    `child` is not a `Tracked` child or is not currently owned by `parent`.
    """
    if not _is_child(child):
        return
    # is_child already validates that child is Tracked
    tracked = cast(Tracked, child)
    with _locked(parent, tracked) as conds:
        if _parent_of(tracked) is not parent:
            return
        _ensure_unborrowed(tracked)
        tracked._borrow_parent = None
        for cond in conds:
            cond.notify_all()


# --- decorators ---


# in BoundFn..., Any refers to "cls"/"self"
type BoundFnMoves[O, **P, R] = Callable[Concatenate[Any, Moved[O], P], R]
type FnMoves[O: Owned[Any], **P, R] = Callable[Concatenate[Moved[O], P], R]
type FnHidesMove[O: Owned[Any], **P, R] = Callable[Concatenate[O, P], R]


def reads[T: Owned[Any], **P, R](
    fn: Callable[Concatenate[T, P], R],
) -> Callable[Concatenate[T | Ref[Any], P], R]:
    """
    Runs fn under an immutable borrow, waiting if needed.
    """
    return _borrows("borrow_wait", fn)


def reads_nowait[T: Owned[Any], **P, R](
    fn: Callable[Concatenate[T, P], R],
) -> Callable[Concatenate[T | Ref[Any], P], R]:
    """
    Runs fn under an immutable borrow, raising if unavailable.
    """
    return _borrows("borrow", fn)


def mutates[T: Owned[Any], **P, R](
    fn: Callable[Concatenate[T, P], R],
) -> Callable[Concatenate[T | MutableRef[Any], P], R]:
    """
    Runs fn under a mutable borrow, waiting if needed.
    """
    return _borrows("borrow_mut_wait", fn)


def mutates_nowait[T: Owned[Any], **P, R](
    fn: Callable[Concatenate[T, P], R],
) -> Callable[Concatenate[T | MutableRef[Any], P], R]:
    """
    Runs fn under a mutable borrow, raising if unavailable.
    """
    return _borrows("borrow_mut", fn)


def moves[O: Owned[Any], **P, R](
    fn: BoundFnMoves[O, P, R],
) -> FnHidesMove[O, P, R]:
    """
    Moves the object into a method. Raises if it cannot be moved.
    """
    check_exits_before_borrow_ends(fn)
    return _moves(fn, bound=True)


def moves_fn[O: Owned[Any], **P, R](
    fn: FnMoves[O, P, R],
) -> FnHidesMove[O, P, R]:
    """
    Same as moves, for a free function.
    """
    return _moves(fn, bound=False)


_held: ContextVar[tuple[tuple[object, MutableRef[Any]], ...]] = ContextVar(
    "_held", default=()
)
"""
MutableRef-s held by a decorator during a function call in this thread
"""


def _held_ref(obj: object) -> object:
    """
    The mutable ref a decorator holds on obj in this thread, else obj.
    """
    me = get_ident()
    for target, ref in reversed(_held.get()):
        if target is obj and ref._owner == me and ref.is_active():
            return ref
    return obj


def _borrows[T, **P, R](
    acquire: str, fn: Callable[Concatenate[T, P], R]
) -> Callable[Concatenate[Any, P], R]:
    check_exits_before_borrow_ends(fn)
    borrow_from = methodcaller(acquire)
    mutable = "mut" in acquire

    @wraps(fn)
    def method(obj: T | Ref[T], /, *args: P.args, **kwargs: P.kwargs) -> R:
        if mutable and isinstance(obj, ImmutableRef):
            panic_display("cannot mutably borrow through an immutable ref")

        with borrow_from(_held_ref(obj)) as ref:
            target = ref
            while isinstance(target, Ref):
                target = target._val

            held = _held.get()
            if isinstance(ref, MutableRef):
                held = (*held, (target, ref))
            token = _held.set(held)
            try:
                return fn(cast(T, target), *args, **kwargs)
            finally:
                _held.reset(token)

    return method


def _moves(fn: Callable[..., Any], *, bound: bool) -> Callable[..., Any]:
    check_exits_before_borrow_ends(fn)
    name = cast(Any, fn).__name__

    @wraps(fn)
    def method(self: Owned[Any], /, *args: Any, **kwargs: Any) -> Any:
        target = getattr(type(self), name) if bound else fn
        return target(self.move(), *args, **kwargs)

    return method


def check_exits_before_borrow_ends(fn: Callable[..., Any]) -> None:
    if (
        inspect.isgeneratorfunction(fn)
        or inspect.iscoroutinefunction(fn)
        or inspect.isasyncgenfunction(fn)
    ):
        raise TypeError("body would run after the borrows are released")


def _unsupported_type(_type: type[Any]) -> Never:
    panic_display(f"unsupported type: {_type}")
