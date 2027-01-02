import re

import pytest

from pyborrow.borrow import ImmutableRef
from pyborrow.borrow import MutableRef
from pyborrow.borrow import Owned
from pyborrow.types.result import Empty
from pyborrow.types.result import Err
from pyborrow.types.result import Ok
from pyborrow.types.result import Option
from pyborrow.types.result import Result
from pyborrow.types.result import Some
from tests.test_types.conftest import Box

# --- Construction and equality ---


class Error(Owned["Error"]):
    def __init__(self, exc: Box) -> None:
        super().__init__(self)
        self.exc = exc

    def __eq__(self, value: object, /) -> bool:
        if isinstance(value, Error):
            return self.exc == value.exc
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.exc)


def test_ok_construction() -> None:
    result: Result[Box, Error] = Ok(Box(42))
    assert isinstance(result, Ok)
    assert result.val == 42


def test_err_construction() -> None:
    result: Result[Box, Error] = Err(Error(Box(1)))
    assert isinstance(result, Err)
    assert result.error == Error(Box(1))


def test_ok_equality() -> None:
    assert Ok(Box(10)) == Ok(Box(10))
    assert Ok(Box(10)) != Ok(Box(20))


def test_err_equality() -> None:
    assert Err(Error(Box(len("a")))) == Err(Error(Box(len("a"))))
    assert Err(Error(Box(len("a")))) != Err(Error(Box(len("ab"))))


def test_ok_and_err_are_not_equal() -> None:
    assert Ok(Box(10)) != Err(Error(Box(len("failure"))))


def test_ok_hash() -> None:
    assert hash(Ok(Box(10))) == hash(Ok(Box(10)))


def test_err_hash() -> None:
    assert hash(Err(Error(Box(len("failure"))))) == hash(
        Err(Error(Box(len("failure"))))
    )


# --- Predicates ---


def test_is_ok() -> None:
    assert Ok(Box(10)).is_ok() is True
    assert Err(Error(Box(len("error")))).is_ok() is False


def test_is_err() -> None:
    assert Ok(Box(10)).is_err() is False
    assert Err(Error(Box(len("error")))).is_err() is True


def test_is_ok_and() -> None:
    assert Ok(Box(10)).is_ok_and(lambda x: x.value() > 5) is True
    assert Ok(Box(10)).is_ok_and(lambda x: x.value() < 5) is False
    assert Err(Error(Box(len("error")))).is_ok_and(lambda x: True) is False


def test_is_err_and() -> None:
    assert Err(Error(Box(1))).is_err_and(lambda x: x.exc == 1) is True
    assert Err(Error(Box(1))).is_err_and(lambda x: x.exc == 20) is False
    assert Ok[Box, Error](Box(10)).is_err_and(lambda x: True) is False


# --- Mapping ---


def test_map_on_ok() -> None:
    inner = Box(10)
    source: Result[Box, Error] = Ok(inner)
    source.map(lambda x: Box(x.value() * 2))

    with pytest.raises(RuntimeError, match="was moved"):
        source.unwrap()
    with pytest.raises(RuntimeError, match="was moved"):
        inner.value()


def test_closure_can_keep_what_it_was_given() -> None:
    stash: list[Box] = []

    def f(x: Box) -> Box:
        stash.append(x)
        return Box(0)

    Ok(Box(10)).map(f)
    assert stash[0].value() == 10


def test_map_on_err() -> None:
    result = Err(Error(Box(len("error")))).map(lambda x: Box(x.value() * 2))
    assert result == Err(Error(Box(len("error"))))


def test_map_or_on_ok() -> None:
    assert Ok(Box(10)).map_or(Box(0), lambda x: Box(x.value() * 2)) == 20


def test_map_or_on_err() -> None:
    assert (
        Err(Error(Box(len("error")))).map_or(
            Box(0), lambda x: Box(x.value() * 2)
        )
        == 0
    )


def test_map_or_else_on_ok() -> None:
    result = Ok[Box, Error](Box(10)).map_or_else(
        lambda e: Box(0), lambda x: Box(x.value() * 2)
    )
    assert result == 20


def test_map_or_else_on_err() -> None:
    result = Err(Error(Box(1))).map_or_else(
        lambda e: Box(2), lambda x: Box(x.value() * 2)
    )
    assert result == 2


def test_map_err_on_ok() -> None:
    result = Ok[Box, Error](Box(10)).map_err(lambda e: Box(len(str(e.exc))))
    assert result == Ok(Box(10))


def test_map_err_on_err() -> None:
    result: Result[Box, Box] = Err(Error(Box(1))).map_err(lambda e: Box(2))
    assert result == Err(Box(2))


# --- Inspection ---


def test_inspect_on_ok() -> None:
    inspected = []

    result: Result[Box, Error] = Ok(Box(10)).inspect(
        lambda ref: inspected.append((~ref).clone())
    )

    assert result == Ok(Box(10))
    assert len(inspected) == 1


def test_inspect_on_err() -> None:
    inspected = []

    result = Err[Box, Error](Error(Box(len("error")))).inspect(
        lambda ref: inspected.append((~ref).clone())
    )

    assert result == Err(Error(Box(len("error"))))
    assert inspected == []


def test_inspect_err_on_err() -> None:
    inspected = []

    result = Err[Box, Error](Error(Box(len("error")))).inspect_err(
        lambda ref: inspected.append((~ref).exc)
    )

    assert result == Err(Error(Box(len("error"))))
    assert len(inspected) == 1


def test_inspect_err_on_ok() -> None:
    inspected = []

    result = Ok[Box, Error](Box(10)).inspect_err(
        lambda ref: inspected.append((~ref).exc)
    )

    assert result == Ok(Box(10))
    assert inspected == []


# --- Extraction ---


def test_unwrap_ok() -> None:
    assert Ok(Box(42)).unwrap() == 42


def test_unwrap_err_panics() -> None:
    with pytest.raises(
        RuntimeError,
        match=re.escape("called `Result.unwrap()` on an `Err` value"),
    ):
        Err(Error(Box(len("failure")))).unwrap()


def test_expect_ok() -> None:
    assert Ok(Box(42)).expect("custom message") == 42


def test_expect_err_panics() -> None:
    with pytest.raises(RuntimeError, match="custom message"):
        Err(Error(Box(len("failure")))).expect("custom message")


def test_unwrap_err() -> None:
    assert Err(Error(Box(len("failure")))).unwrap_err() == Error(
        Box(len("failure"))
    )


def test_unwrap_err_on_ok_panics() -> None:
    with pytest.raises(
        RuntimeError,
        match=re.escape("called `Result.unwrap_err()` on an `Ok` value"),
    ):
        Ok(Box(42)).unwrap_err()


def test_expect_err_success() -> None:
    assert Err(Error(Box(len("failure")))).expect_err(
        "custom message"
    ) == Error(Box(len("failure")))


def test_expect_err_on_ok_panics() -> None:
    with pytest.raises(RuntimeError, match="custom message"):
        Ok(Box(42)).expect_err("custom message")


# --- Chaining ---


def test_and_with_ok() -> None:
    assert Ok(Box(1)).and_(Ok(Box(2))) == Ok(Box(2))


def test_and_with_err() -> None:
    assert Err(Error(Box(len("first")))).and_(Ok(Box(2))) == Err(
        Error(Box(len("first")))
    )


def test_and_then_with_ok() -> None:
    result: Result[Box, Error] = Ok(Box(10)).and_then(
        lambda x: Ok(Box(x.value() * 2))
    )
    assert result == Ok(Box(20))


def test_and_then_with_err() -> None:
    result = Err[Box, Error](Error(Box(len("failure")))).and_then(
        lambda x: Ok(Box(x.value() * 2))
    )
    assert result == Err(Error(Box(len("failure"))))


def test_or_with_ok() -> None:
    assert Ok(Box(10)).or_(Err(Error(Box(len("other"))))) == Ok(Box(10))


def test_or_with_err() -> None:
    assert Err[Box, Error](Error(Box(1))).or_(Ok[Box, Error](Box(20))) == Ok[
        Box, Error
    ](Box(20))


def test_or_else_with_ok() -> None:
    result: Result[Box, Error] = Ok(Box(10)).or_else(lambda e: Ok(Box(20)))
    assert result == Ok(Box(10))


def test_or_else_with_err() -> None:
    result: Result[Box, Box] = Err[Box, Error](Error(Box(1))).or_else(
        lambda e: Ok(Box(2))
    )
    assert result == Ok(Box(2))


# --- Fallbacks ---


def test_unwrap_or_ok() -> None:
    assert Ok(Box(10)).unwrap_or(Box(20)) == 10


def test_unwrap_or_err() -> None:
    assert Err[Box, Error](Error(Box(len("failure")))).unwrap_or(Box(20)) == 20


def test_unwrap_or_else_ok() -> None:
    assert (
        Ok[Box, Error](Box(10)).unwrap_or_else(lambda e: Box(len(str(e.exc))))
        == 10
    )


def test_unwrap_or_else_err() -> None:
    assert Err[Box, Error](Error(Box(1))).unwrap_or_else(lambda e: Box(2)) == 2


# --- Unsupported / unchecked ---


def test_unwrap_unchecked_ok() -> None:
    assert Ok(Box(42)).unwrap_unchecked() == 42


def test_unwrap_err_unchecked_err() -> None:
    assert Err(Error(Box(len("failure")))).unwrap_err_unchecked() == Error(
        Box(len("failure"))
    )


# --- ok / err ---


def test_ok_on_ok() -> None:
    assert Ok(Box(42)).ok() == Some(Box(42))


def test_ok_on_err() -> None:
    assert Err(Error(Box(1))).ok() == Empty()


def test_err_on_ok() -> None:
    assert Ok(Box(42)).err() == Empty()


def test_err_on_err() -> None:
    assert Err(Error(Box(1))).err() == Some(Error(Box(1)))


# --- as_ref / as_mut ---


def test_as_ref_on_ok() -> None:
    original: Result[Box, Error] = Ok(Box(42))

    result = original.as_ref()

    assert isinstance(result, Ok)
    with result.val as ref:
        assert isinstance(ref, ImmutableRef)
        assert ~ref == 42


def test_as_ref_on_err() -> None:
    original: Result[Box, Error] = Err(Error(Box(42)))

    result = original.as_ref()

    assert isinstance(result, Err)
    with result.error as ref:
        assert isinstance(ref, ImmutableRef)
        assert ~ref == Error(Box(42))


def test_reborrow_mut() -> None:
    original: Result[Box, Error] = Err(Error(Box(42)))

    result = original.as_mut()

    assert isinstance(result, Err)
    with result.error as ref:
        assert isinstance(ref, MutableRef)
        assert ~ref == Error(Box(42))
        (~ref).exc.add(1)
        (~ref).exc.add(1)


def test_can_read_inside_mut() -> None:
    original: Result[Box, Error] = Err(Error(Box(42)))

    result = original.as_mut()

    assert isinstance(result, Err)
    with result.error as ref:
        assert isinstance(ref, MutableRef)
        assert ~ref == Error(Box(42))
        (~ref).exc.value()


def test_cannot_mut_inside_immut_ref() -> None:
    original: Result[Box, Error] = Err(Error(Box(42)))

    result = original.as_ref()

    assert isinstance(result, Err)
    with result.error as ref:
        assert isinstance(ref, ImmutableRef)
        assert ~ref == Error(Box(42))
        with pytest.raises(RuntimeError, match="would deadlock"):
            (~ref).exc.add(1)


def test_as_mut_on_ok() -> None:
    original: Result[Box, Error] = Ok(Box(42))

    result = original.as_mut()

    assert isinstance(result, Ok)
    with result.val as ref:
        assert isinstance(ref, MutableRef)
        assert ~ref == 42
        with pytest.raises(RuntimeError, match="would deadlock"):
            (~ref).add(1)


def test_as_mut_on_err() -> None:
    original: Result[Box, Error] = Err(Error(Box(42)))

    result = original.as_mut()

    assert isinstance(result, Err)
    with result.error as ref:
        assert isinstance(ref, MutableRef)
        assert ~ref == Error(Box(42))
        (~ref).exc.add(1)
        assert ~ref == Error(Box(43))


# --- transpose ---


def test_transpose_ok_some() -> None:

    def option() -> Option[Box]:
        return Some(Box(42))

    x = Ok[Option[Box], Error](option())

    result: Option[Result[Box, Error]] = x.transpose()
    assert result == Some(Ok(Box(42)))


def test_transpose_ok_empty() -> None:

    def option() -> Option[Box]:
        return Empty()

    x = Ok[Option[Box], Error](option())
    result: Option[Result[Box, Error]] = x.transpose()
    assert result == Empty()


def test_transpose_err() -> None:
    x = Err[Option[Box], Error](Error(Box()))
    result: Option[Result[Box, Error]] = x.transpose()
    assert result == Some(Err(Error(Box())))


# --- flatten ---


def test_flatten_ok_ok() -> None:
    nested: Result[Result[Box, Error], Error] = Ok(Ok(Box(42)))
    result = nested.flatten()
    assert result == Ok(Box(42))
    with pytest.raises(RuntimeError, match="was moved"):
        nested.get()


def test_flatten_ok_err() -> None:
    nested: Result[Result[Box, Error], Error] = Ok(Err(Error(Box())))
    result = nested.flatten()
    assert result == Err(Error(Box()))


def test_flatten_err() -> None:
    nested: Result[Result[Box, Error], Error] = Err(Error(Box()))
    result = nested.flatten()
    assert result == Err(Error(Box()))
