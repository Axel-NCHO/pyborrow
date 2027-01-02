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
from pyborrow.borrow import detach
from pyborrow.borrow import make_owned
from pyborrow.borrow import moves
from pyborrow.borrow import mutates
from pyborrow.borrow import reads
from pyborrow.types.func import to_fnonce


class Result[T: Borrowable[Any], E: Borrowable[Any]](Owned["Result[T, E]"]):
    @reads
    def is_ok(self) -> bool:
        """
        Returns True if the result is Ok.
        """
        return isinstance(self, Ok)

    @classmethod
    def _is_ok_and(
        cls, moved: Moved[Result[T, E]], pred: Callable[[T], bool]
    ) -> bool:
        """
        Returns True if the result is Ok and the value inside of it matches a predicate.
        """
        result = moved.take()
        if isinstance(result, Ok):
            val = result.val
            detach(result, val)
            return to_fnonce(pred)(val)
        return False

    @reads
    def is_err(self) -> bool:
        """
        Returns True if the result is Err.
        """
        return isinstance(self, Err)

    @classmethod
    def _is_err_and(
        cls, moved: Moved[Result[T, E]], pred: Callable[[E], bool]
    ) -> bool:
        """
        Returns True if the result is Err and the value inside of it matches a predicate.
        """
        result = moved.take()
        if isinstance(result, Err):
            error = result.error
            detach(result, error)
            return to_fnonce(pred)(error)
        return False

    @classmethod
    def _ok(cls, moved: Moved[Result[T, E]]) -> Option[T]:
        """
        Converts from Result[T, E] to Option[T].
        Converts self into an Option[T], consuming self, and converting the error to Empty, if any.
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return Some(val)
            case Err(_):
                return Empty()
        _unsupported_type(type(result))

    @classmethod
    def _err(cls, moved: Moved[Result[T, E]]) -> Option[E]:
        """
        Converts from Result[T, E] to Option[E].
        Converts self into an Option[E], consuming self, and discarding the success value, if any.
        """
        result = moved.take()
        match result:
            case Ok(val):
                return Empty()
            case Err(error):
                detach(result, error)
                return Some(error)
        _unsupported_type(type(result))

    @reads
    def as_ref(
        self,
    ) -> Result[ImmutableRef[T], ImmutableRef[E]]:
        """
        Converts from Result[T, E] to Result[&T, &E].
        Produces a new Result, containing a reference into the original, leaving the original in place.
        """
        match self:
            case Ok(val):
                return Ok(borrow_wait(val))
            case Err(error):
                return Err(borrow_wait(error))
        _unsupported_type(type(self))

    @mutates
    def as_mut(
        self,
    ) -> Result[MutableRef[T], MutableRef[E]]:
        """
        Converts from Result[T] to Result[&mut T].
        """
        match self:
            case Ok(val):
                return Ok(borrow_mut_wait(val))
            case Err(error):
                return Err(borrow_mut_wait(error))
        _unsupported_type(type(self))

    @classmethod
    def _map[U: Borrowable[Any]](
        cls, moved: Moved[Result[T, E]], f: Callable[[T], U]
    ) -> Result[U, E]:
        """
        Maps a Result[T, E] to Result[U, E] by applying a function to a contained
        Ok value, leaving an Err value untouched.
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return Ok(to_fnonce(f)(val))
            case Err(error):
                detach(result, error)
                return Err(error)
        _unsupported_type(type(result))

    @classmethod
    def _map_or[U: Borrowable[Any]](
        cls, moved: Moved[Result[T, E]], default: U, f: Callable[[T], U]
    ) -> U:
        """
        Returns the provided default (if Err), or applies a function to the contained value (if Ok).
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return make_owned(to_fnonce(f)(val))
            case Err(_):
                return make_owned(default)
        _unsupported_type(type(result))

    @classmethod
    def _map_or_else[U: Borrowable[Any]](
        cls,
        moved: Moved[Result[T, E]],
        default: Callable[[E], U],
        f: Callable[[T], U],
    ) -> U:
        """
        Maps a Result[T, E] to U by applying fallback function default to a
        contained Err value, or function f to a contained Ok value.
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return make_owned(to_fnonce(f)(val))
            case Err(error):
                detach(result, error)
                return make_owned(to_fnonce(default)(error))
        _unsupported_type(type(result))

    @classmethod
    def _map_err[F: Borrowable[Any]](
        cls,
        moved: Moved[Result[T, E]],
        op: Callable[[E], F],
    ) -> Result[T, F]:
        """
        Maps a Result[T, E] to Result[T, F] by applying a function to a contained Err value,
        leaving an Ok value untouched. This function can be used to pass through a successful
        result while handling an error.
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return Ok(val)
            case Err(error):
                detach(result, error)
                return Err(make_owned(to_fnonce(op)(error)))
        _unsupported_type(type(result))

    @classmethod
    def _inspect(
        cls,
        moved: Moved[Result[T, E]],
        f: Callable[[ImmutableRef[T]], None],
    ) -> Result[T, E]:
        """
        Calls a function with a reference to the contained value if Ok.
        Returns the original result.
        """
        result = moved.take()
        match result:
            case Ok(val):
                with borrow_wait(val) as ref:
                    to_fnonce(f)(ref)
            case Err(_):
                pass
            case _:
                _unsupported_type(type(result))
        return result

    @classmethod
    def _inspect_err(
        cls,
        moved: Moved[Result[T, E]],
        f: Callable[[ImmutableRef[E]], None],
    ) -> Result[T, E]:
        """
        Calls a function with a reference to the contained value if Err.
        Returns the original result.
        """
        result = moved.take()
        match result:
            case Ok(val):
                pass
            case Err(error):
                with borrow_wait(error) as ref:
                    to_fnonce(f)(ref)
            case _:
                _unsupported_type(type(result))
        return result

    @classmethod
    def _expect(cls, moved: Moved[Result[T, E]], msg: str) -> T:
        """
        Returns the contained Ok value, consuming the self value.
        Because this function may panic, its use is generally discouraged. Instead, prefer to use
        pattern matching and handle the Err case explicitly, or call unwrap_or or unwrap_or_else.
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return cast(T, val)
            case Err(_):
                _expect_failed(msg)
        _unsupported_type(type(result))

    @classmethod
    def _unwrap(cls, moved: Moved[Result[T, E]]) -> T:
        """
        Returns the contained Ok value, consuming the self value.
        Because this function may panic, its use is generally discouraged. Panics are meant for
        unrecoverable errors, and may abort the entire program.
        Instead, prefer pattern matching to handle the Err case explicitly, or call
        unwrap_or or unwrap_or_else.
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return cast(T, val)
            case Err(_):
                _result_unwrap_failed()
        _unsupported_type(type(result))

    @classmethod
    def _expect_err(cls, moved: Moved[Result[T, E]], msg: str) -> E:
        """
        Returns the contained Err value, consuming the self value.
        Panics if the value is an Ok, with a panic message including the passed message,
        and the content of the Ok.
        """
        result = moved.take()
        match result:
            case Ok(_):
                _expect_failed(msg)
            case Err(error):
                detach(result, error)
                return cast(E, error)
        _unsupported_type(type(result))

    @classmethod
    def _unwrap_err(cls, moved: Moved[Result[T, E]]) -> E:
        """
        Returns the contained Err value, consuming the self value.
        Panics if the value is an Ok, with a custom panic message provided by the Ok’s value.
        """
        result = moved.take()
        match result:
            case Ok(_):
                _result_unwrap_err_failed()
            case Err(error):
                detach(result, error)
                return cast(E, error)
        _unsupported_type(type(result))

    @classmethod
    def _and[U: Borrowable[Any]](
        cls, moved: Moved[Result[T, E]], res: Result[U, E]
    ) -> Result[U, E]:
        """
        Returns res if the result is Ok, otherwise returns the Err value of self.
        """
        result = moved.take()
        match result:
            case Ok(_):
                return res
            case Err(error):
                detach(result, error)
                return Err(error)
        _unsupported_type(type(result))

    @classmethod
    def _and_then[U: Borrowable[Any]](
        cls, moved: Moved[Result[T, E]], op: Callable[[T], Result[U, E]]
    ) -> Result[U, E]:
        """
        Calls op if the result is Ok, otherwise returns the Err value of self.
        This function can be used for control flow based on Result values.
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return make_owned(to_fnonce(op)(val))
            case Err(error):
                detach(result, error)
                return Err(error)
        _unsupported_type(type(result))

    @classmethod
    def _or[F: Borrowable[Any]](
        cls, moved: Moved[Result[T, E]], res: Result[T, F]
    ) -> Result[T, F]:
        """
        Returns res if the result is Err, otherwise returns the Ok value of self.
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return Ok(val)
            case Err(_):
                return res
        _unsupported_type(type(result))

    @classmethod
    def _or_else[F: Borrowable[Any]](
        cls, moved: Moved[Result[T, E]], op: Callable[[E], Result[T, F]]
    ) -> Result[T, F]:
        """
        Calls op if the result is Err, otherwise returns the Ok value of self.
        This function can be used for control flow based on result values.
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return Ok(val)
            case Err(error):
                detach(result, error)
                return make_owned(to_fnonce(op)(error))
        _unsupported_type(type(result))

    @classmethod
    def _unwrap_or(cls, moved: Moved[Result[T, E]], default: T) -> T:
        """
        Returns the contained Ok value or a provided default.
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return cast(T, val)
            case Err(_):
                return make_owned(default)
        _unsupported_type(type(result))

    @classmethod
    def _unwrap_or_else(
        cls, moved: Moved[Result[T, E]], op: Callable[[E], T]
    ) -> T:
        """
        Returns the contained Ok value or computes it from a closure.
        """
        result = moved.take()
        match result:
            case Ok(val):
                detach(result, val)
                return cast(T, val)
            case Err(error):
                detach(result, error)
                return make_owned(to_fnonce(op)(error))
        _unsupported_type(type(result))

    @classmethod
    def _unwrap_unchecked(cls, moved: Moved[Result[T, E]]) -> T:
        """
        Returns the contained Ok value, consuming the self value, without checking
        that the value is not an Err.

        Calling this method on an Err is undefined behavior.
        """
        result = cast(Ok[T, E], moved.take())
        detach(result, result.val)
        return result.val

    @classmethod
    def _unwrap_err_unchecked(cls, moved: Moved[Result[T, E]]) -> E:
        """
        Returns the contained Err value, consuming the self value, without checking that the value is not an Ok.

        Calling this method on an Ok is undefined behavior.
        """
        result = cast(Err[T, E], moved.take())
        detach(result, result.error)
        return result.error

    @classmethod
    def _transpose[R: Borrowable[Any]](
        cls, moved: Moved[Result[Option[R], E]]
    ) -> Option[Result[R, E]]:
        """
        Transposes a Result of an Option into an Option of a Result.
        Ok(Empty) will be mapped to Empty. Ok(Some(_)) and Err(_) will be mapped to Some(Ok(_)) and Some(Err(_)).
        """
        result = moved.take()
        match result:
            case Ok(Some(val)):
                detach(result.val, val)
                return Some(Ok(val))
            case Ok(Empty()):
                return Empty()
            case Err(error):
                detach(result, error)
                return Some(Err(error))
        _unsupported_type(type(result))

    @classmethod
    def _flatten[R: Borrowable[Any]](
        cls, moved: Moved[Result[Result[R, E], E]]
    ) -> Result[R, E]:
        """
        Converts from Result[Result[R, E], E] to Result[R, E]
        """
        result = moved.take()
        match result:
            case Ok(inner):
                detach(result, inner)
                return cast(Result[R, E], inner)
            case Err(error):
                detach(result, error)
                return Err(error)
        _unsupported_type(type(result))

    is_ok_and = moves(_is_ok_and)
    is_err_and = moves(_is_err_and)
    ok = moves(_ok)
    err = moves(_err)
    map = moves(_map)
    map_or = moves(_map_or)
    map_or_else = moves(_map_or_else)
    map_err = moves(_map_err)
    inspect = moves(_inspect)
    inspect_err = moves(_inspect_err)
    expect = moves(_expect)
    unwrap = moves(_unwrap)
    expect_err = moves(_expect_err)
    unwrap_err = moves(_unwrap_err)
    and_ = moves(_and)
    and_then = moves(_and_then)
    or_ = moves(_or)
    or_else = moves(_or_else)
    unwrap_or = moves(_unwrap_or)
    unwrap_or_else = moves(_unwrap_or_else)
    unwrap_unchecked = moves(_unwrap_unchecked)
    unwrap_err_unchecked = moves(_unwrap_err_unchecked)
    transpose = moves(_transpose)
    flatten = moves(_flatten)

    @classmethod
    def ref_as_ref(
        cls, ref: ImmutableRef[Result[T, E]]
    ) -> Result[ImmutableRef[T], ImmutableRef[E]]:
        """
        Converts from &Result[T] to Result[&T].
        """
        return (~ref).as_ref()

    @classmethod
    def ref_as_mut(
        cls, ref: MutableRef[Result[T, E]]
    ) -> Result[MutableRef[T], MutableRef[E]]:
        """
        Converts from &mut Result[T] to Result[&mut T].
        """
        option = ~ref
        ref.release()
        return option.as_mut()


@final
class Ok[T: Borrowable[Any], E: Borrowable[Any]](Result[T, E]):
    __slots__ = "__val"
    __match_args__ = ("val",)

    def __init__(self, val: T) -> None:
        super().__init__(self)
        self.__val = make_owned(val)

    def __eq__(self, value: object, /) -> bool:
        if isinstance(value, Ok):
            return bool(self.__val == value.__val)
        return NotImplemented

    def __hash__(self) -> int:
        return hash((Ok, self.__val))

    @property
    def val(self) -> T:
        return self.__val


@final
class Err[T: Borrowable[Any], E: Borrowable[Any]](Result[T, E]):
    __slots__ = "__err"
    __match_args__ = ("error",)

    def __init__(self, error: E) -> None:
        super().__init__(self)
        self.__err = make_owned(error)

    def __eq__(self, value: object, /) -> bool:
        if isinstance(value, Err):
            return bool(self.__err == value.__err)
        return NotImplemented

    def __hash__(self) -> int:
        return hash((Err, self.__err))

    @property
    def error(self) -> E:
        return self.__err


class Option[T: Borrowable[Any]](Owned["Option[T]"]):
    __slots__ = ()

    @reads
    def is_some(self) -> bool:
        """
        Returns True if the option is a Some value.
        """
        return isinstance(self, Some)

    @classmethod
    def _is_some_and(
        cls, moved: Moved[Option[T]], pred: Callable[[T], bool]
    ) -> bool:
        """
        Returns True if the option is a Some and the value inside of it matches a predicate.
        """
        option = moved.take()
        if isinstance(option, Some):
            val = option.val
            detach(option, val)
            return to_fnonce(pred)(val)
        return False

    @reads
    def is_none(self) -> bool:
        """
        Returns True if the option is an Empty value.
        """
        return isinstance(self, Empty)

    @classmethod
    def _is_none_or(
        cls, moved: Moved[Option[T]], pred: Callable[[T], bool]
    ) -> bool:
        """
        Returns True if the option is an Empy or the value inside of it matches a predicate.
        """
        option = moved.take()
        if isinstance(option, Empty):
            return True
        if isinstance(option, Some):
            val = option.val
            detach(option, val)
            return to_fnonce(pred)(val)
        _unsupported_type(type(option))

    @reads
    def as_ref(
        self,
    ) -> Option[ImmutableRef[T]]:
        """
        Converts from Option[T] to Option[&T].
        """
        match self:
            case Some(val):
                return Some(borrow_wait(val))
            case _:
                return Empty()

    @mutates
    def as_mut(
        self,
    ) -> Option[MutableRef[T]]:
        """
        Converts from Option[T] to Option[&mut T].
        """
        match self:
            case Some(val):
                return Some(borrow_mut_wait(val))
            case _:
                return Empty()

    @classmethod
    def _expect(cls, moved: Moved[Option[T]], msg: str) -> T:
        """
        Returns the contained Some value, consuming the Option.
        Raises if the value is an Empty with a custom message provided by msg.
        """
        option: Option[T] = moved.take()
        match option:
            case Some(val):
                detach(option, val)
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
        or call unwrap_or or unwrap_or_else.
        """
        option = moved.take()
        match option:
            case Some(val):
                detach(option, val)
                result: T = val
                return result
            case _:
                _option_unwrap_failed()

    @classmethod
    def _unwrap_or(cls, moved: Moved[Option[T]], default: T) -> T:
        """
        Returns the contained Some value or a provided default.
        """
        option = moved.take()
        match option:
            case Some(val):
                detach(option, val)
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
                detach(option, val)
                result: T = val
                return result
            case _:
                return make_owned(to_fnonce(f)())

    @classmethod
    def _unwrap_unchecked(cls, moved: Moved[Option[T]]) -> T:
        """
        Returns the contained Some value, consuming the option, without checking that the value is not Empty.
        Calling this method on Empty is undefined behavior.
        """
        option = cast(Some[T], moved.take())
        detach(option, option.val)
        return option.val

    @classmethod
    def _map[U: Borrowable[Any]](
        cls, moved: Moved[Option[T]], f: Callable[[T], U]
    ) -> Option[U]:
        """
        Maps an Option[T] to Option[U] by applying a function to a contained value (if Some) or returns Empty (if Empty).
        """
        option = moved.take()
        match option:
            case Some(val):
                detach(option, val)
                return Some(to_fnonce(f)(val))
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
                    to_fnonce(f)(ref)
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
                detach(option, val)
                return make_owned(to_fnonce(f)(val))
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
                detach(option, val)
                return make_owned(to_fnonce(f)(val))
            case _:
                return make_owned(to_fnonce(default)())

    is_some_and = moves(_is_some_and)
    is_none_or = moves(_is_none_or)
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
        return isinstance(other, Empty)

    def __hash__(self) -> int:
        return hash(Empty)


def _expect_failed(msg: str) -> Never:
    panic_display(msg)


def _result_unwrap_failed() -> Never:
    panic_display("called `Result.unwrap()` on an `Err` value")


def _result_unwrap_err_failed() -> Never:
    panic_display("called `Result.unwrap_err()` on an `Ok` value")


def _option_unwrap_failed() -> Never:
    panic_display("called `Option.unwrap()` on an `Empty` value")
