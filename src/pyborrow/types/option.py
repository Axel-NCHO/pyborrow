from collections.abc import Callable
from typing import Any
from typing import Never
from typing import cast
from typing import final

from pyborrow._display import panic_display
from pyborrow.borrow import Borrowable
from pyborrow.borrow import ImmutableRef
from pyborrow.borrow import Moved
from pyborrow.borrow import MutableRef
from pyborrow.borrow import Owned
from pyborrow.borrow import _unsupported_type
from pyborrow.borrow import borrow_mut_wait
from pyborrow.borrow import borrow_wait
from pyborrow.borrow import make_owned
from pyborrow.borrow import moves
from pyborrow.borrow import mutates_wait
from pyborrow.borrow import reads_wait
from pyborrow.types.func import FnOnce


class Option[T: Borrowable[Any]](Owned["Option[T]"]):
    __slots__ = ()

    @classmethod
    def _is_some(cls, option: ImmutableRef[Option[T]]) -> bool:
        """
        Returns True if the option is a Some value.
        """
        return isinstance(~option, Some)

    @classmethod
    def _is_some_and(
        cls, moved: Moved[Option[T]], pred: Callable[[T], bool]
    ) -> bool:
        """
        Returns True if the option is a Some and the value inside of it matches a predicate.
        """
        option = moved.take()
        return isinstance(option, Some) and FnOnce(pred)(option.val)

    @classmethod
    def _is_none(cls, option: ImmutableRef[Option[Any]]) -> bool:
        """
        Returns True if the option is a None value.
        """
        return isinstance(~option, Empty)

    @classmethod
    def _is_none_or(
        cls, moved: Moved[Option[T]], pred: Callable[[T], bool]
    ) -> bool:
        """
        Returns True if the option is a None or the value inside of it matches a predicate.
        """
        option = moved.take()
        if isinstance(option, Empty):
            return True
        if isinstance(option, Some):
            return FnOnce(pred)(option.val)
        _unsupported_type(type(option))

    @classmethod
    def _as_ref(
        cls,
        ref: ImmutableRef[Option[T]],
    ) -> Option[ImmutableRef[T]]:
        """
        Converts from Option[T] to Option[&T].
        """
        match ~ref:
            case Some(val):
                return Some(borrow_wait(val))
            case _:
                return Empty()

    @classmethod
    def _as_mut(
        cls,
        option: MutableRef[Option[T]],
    ) -> Option[MutableRef[T]]:
        """
        Converts from Option[T] to Option[&mut T].
        """
        match ~option:
            case Some(val):
                return Some(borrow_mut_wait(val))
            case _:
                return Empty()

    @classmethod
    def _expect(cls, moved: Moved[Option[T]], msg: str) -> T:
        """
        Returns the contained Some value, consuming the Option.
        Raises if the value is a None with a custom message provided by msg.
        """
        option: Option[T] = moved.take()
        match option:
            case Some(val):
                result: T = val
                return result
            case _:
                _expect_failed(msg)

    @classmethod
    def _unwrap(cls, moved: Moved[Option[T]]) -> T:
        """
        Returns the contained Some value, consuming the option.
        Because this function may raise, its use is generally discouraged.
        Instead, prefer to use pattern matching and handle the Empty case explicitly,
        or call unwrap_or, unwrap_or_else, or unwrap_or_default.
        """
        option = moved.take()
        match option:
            case Some(val):
                result: T = val
                return result
            case _:
                _unwrap_failed()

    @classmethod
    def _unwrap_or(cls, moved: Moved[Option[T]], default: T) -> T:
        """
        Returns the contained Some value or a provided default.
        """
        option = moved.take()
        match option:
            case Some(val):
                result: T = val
                return result
            case _:
                return make_owned(default)

    @classmethod
    def _unwrap_or_else(cls, moved: Moved[Option[T]], f: Callable[[], T]) -> T:
        """
        Returns the contained Some value or computes it from a closure.
        """
        option = moved.take()
        match option:
            case Some(val):
                result: T = val
                return result
            case _:
                return make_owned(FnOnce(f)())

    @classmethod
    def _unwrap_unchecked(cls, moved: Moved[Option[T]]) -> T:
        """
        Returns the contained Some value, consuming the option, without checking that the value is not Empty.
        Calling this method on Empty is undefined behavior.
        """
        option = moved.take()
        return cast(Some[T], option).val

    @classmethod
    def _map[U: Borrowable[Any]](
        cls, moved: Moved[Option[T]], mapf: Callable[[T], U]
    ) -> Option[U]:
        """
        Maps an Option[T] to Option[U] by applying a function to a contained value (if Some) or returns Empty (if Empty).
        """
        option = moved.take()
        match option:
            case Some(val):
                return Some(FnOnce(mapf)(val))
            case _:
                return Empty()

    @classmethod
    def _inspect(
        cls, moved: Moved[Option[T]], f: Callable[[ImmutableRef[T]], None]
    ) -> Option[T]:
        """
        Calls a function with a reference to the contained value if Some.
        Returns the original option.
        """
        option = moved.take()
        match option:
            case Some(val):
                with borrow_wait(val) as ref:
                    FnOnce(f)(ref)
            case _:
                pass
        return option

    @classmethod
    def _map_or[U: Borrowable[Any]](
        cls, moved: Moved[Option[T]], default: U, f: Callable[[T], U]
    ) -> U:
        """
        Returns the provided default result (if empty), or applies a
        function to the contained value (if any).
        """
        option = moved.take()
        match option:
            case Some(val):
                return make_owned(FnOnce(f)(val))
            case _:
                return make_owned(default)

    @classmethod
    def _map_or_else[U: Borrowable[Any]](
        cls,
        moved: Moved[Option[T]],
        default: Callable[[], U],
        f: Callable[[T], U],
    ) -> U:
        """
        Computes a default function result (if empty), or applies a different function
        to the contained value (if any).
        """
        option = moved.take()
        match option:
            case Some(val):
                return make_owned(FnOnce(f)(val))
            case _:
                return make_owned(FnOnce(default)())

    is_some = reads_wait(_is_some)
    is_some_and = moves(_is_some_and)
    is_none = reads_wait(_is_none)
    is_none_or = moves(_is_none_or)
    as_ref = reads_wait(_as_ref)
    as_mut = mutates_wait(_as_mut)
    expect = moves(_expect)
    unwrap = moves(_unwrap)
    unwrap_or = moves(_unwrap_or)
    unwrap_or_else = moves(_unwrap_or_else)
    unwrap_unchecked = moves(_unwrap_unchecked)
    map = moves(_map)
    inspect = moves(_inspect)
    map_or = moves(_map_or)
    map_or_else = moves(_map_or_else)

    @classmethod
    def ref_as_ref(
        cls, ref: ImmutableRef[Option[T]]
    ) -> Option[ImmutableRef[T]]:
        """
        Converts from &Option[T] to Option[&T].
        """
        return (~ref).as_ref()

    @classmethod
    def ref_as_mut(cls, ref: MutableRef[Option[T]]) -> Option[MutableRef[T]]:
        """
        Converts from &mut Option[T] to Option[&mut T].
        """
        option = ~ref
        ref.release()
        return option.as_mut()


@final
class Some[T: Borrowable[Any]](Option[T]):
    __slots__ = "__val"
    __match_args__ = ("val",)

    def __init__(self, obj: T) -> None:
        super().__init__(self)
        self.__val = make_owned(obj)

    def __eq__(self, value: object, /) -> bool:
        if isinstance(value, Some):
            return bool(self.__val == value.__val)
        return NotImplemented

    def __hash__(self) -> int:
        return hash((Some, self.__val))

    @property
    def val(self) -> T:
        return self.__val


@final
class Empty[T: Borrowable[Any]](Option[T]):
    def __init__(self) -> None:
        super().__init__(self)

    def __bool__(self) -> bool:
        return False

    def __eq__(self, other: object) -> bool:
        return other is None or isinstance(other, Empty)

    def __hash__(self) -> int:
        return hash(None)

    def __repr__(self) -> str:
        return "None"


def _expect_failed(msg: str) -> Never:
    panic_display(msg)


def _unwrap_failed() -> Never:
    panic_display("called `Option.unwrap()` on a `Empty` value")
