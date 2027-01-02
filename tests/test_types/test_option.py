from typing import Any

import pytest

from pyborrow.borrow import MutableRef
from pyborrow.types.result import Empty
from pyborrow.types.result import Option
from pyborrow.types.result import Some
from tests.test_types.conftest import Box

# --- Construction and types ---


def test_some_construction() -> None:
    option: Option[Box] = Some(Box(42))

    assert isinstance(option, Option)
    assert isinstance(option, Some)
    assert option.val == 42


def test_empty_construction() -> None:
    option: Option[Box] = Empty[Box]()

    assert isinstance(option, Option)
    assert isinstance(option, Empty)


def test_some_preserves_value() -> None:
    value = Box(1)
    option = Some(value)

    assert option.val == Box(1)


# --- Predicates ---


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        (Some(Box(42)), True),
        (Empty[Box](), False),
    ],
)
def test_is_some(option: Option[Box], expected: bool) -> None:
    assert option.is_some() is expected


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        (Some(Box(42)), False),
        (Empty[Box](), True),
    ],
)
def test_is_none(option: Option[Box], expected: bool) -> None:
    assert option.is_none() is expected


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        (Some(Box(42)), True),
        (Empty[Box](), False),
    ],
)
def test_bool(option: Option[Box], expected: bool) -> None:
    assert bool(option) is expected


def test_is_some_and() -> None:
    assert Some(Box(42)).is_some_and(lambda x: x.value() > 40)
    assert not Some(Box(42)).is_some_and(lambda x: x.value() < 40)
    assert not Empty[Box]().is_some_and(lambda x: True)


def test_is_none_or() -> None:
    assert Empty[Box]().is_none_or(lambda x: False)
    assert Some(Box(42)).is_none_or(lambda x: x.value() > 40)
    assert not Some(Box(42)).is_none_or(lambda x: x.value() < 40)


# --- Equality and representation ---


def test_some_equality() -> None:
    assert Some(Box(42)) == Some(Box(42))
    assert Some(Box(42)) != Some(Box(43))


def test_some_equality_with_value() -> None:
    assert Some(Box(42)) != 42
    assert Some(Box(42)) != Box(42)


def test_empty_equality() -> None:
    assert Empty() == Empty()
    assert Empty() == None
    assert Empty() != Some(Box(42))


def test_empty_hash() -> None:
    assert hash(Empty[Box]()) == hash(None)


def test_empty_repr() -> None:
    assert repr(Empty[Box]()) == "None"


# --- Unwrapping ---


def test_unwrap() -> None:
    assert Some(Box(42)).unwrap() == 42


def test_unwrap_or() -> None:
    assert Some(Box(42)).unwrap_or(Box(100)) == 42
    assert Empty[Box]().unwrap_or(Box(100)) == 100


def test_unwrap_or_else() -> None:
    assert Some(Box(42)).unwrap_or_else(lambda: Box(100)) == 42
    assert Empty[Box]().unwrap_or_else(lambda: Box(100)) == 100


def test_unwrap_or_else_is_lazy() -> None:
    called = False

    def default() -> Box:
        nonlocal called
        called = True
        return Box(100)

    assert Some(Box(42)).unwrap_or_else(default) == 42
    assert not called

    assert Empty[Box]().unwrap_or_else(default) == 100
    assert called


# --- Transformations ---


def test_map() -> None:
    assert Some(Box(42)).map(lambda x: Box(x.value() * 2)) == Some(Box(84))
    assert isinstance(Empty[Box]().map(lambda x: Box(x.value() * 2)), Empty)


def test_map_does_not_execute_on_empty() -> None:
    called = False

    def transform(value: Box) -> Box:
        nonlocal called
        called = True
        return Box(value.value() * 2)

    result = Empty[Box]().map(transform)

    assert isinstance(result, Empty)
    assert not called


def test_map_or() -> None:
    assert Some(Box(42)).map_or(Box(100), lambda x: Box(x.value() * 2)) == 84
    assert Empty[Box]().map_or(Box(100), lambda x: Box(x.value() * 2)) == 100


def test_map_or_else() -> None:
    assert (
        Some(Box(42)).map_or_else(
            lambda: Box(100),
            lambda x: Box(x.value() * 2),
        )
        == 84
    )

    assert (
        Empty[Box]().map_or_else(
            lambda: Box(100),
            lambda x: Box(x.value() * 2),
        )
        == 100
    )


def test_map_or_else_is_lazy() -> None:
    called = False

    def default() -> Box:
        nonlocal called
        called = True
        return Box(100)

    assert (
        Some(Box(42)).map_or_else(default, lambda x: Box(x.value() * 2)) == 84
    )
    assert not called

    assert (
        Empty[Box]().map_or_else(default, lambda x: Box(x.value() * 2)) == 100
    )
    assert called


# --- as_ref / as_mut ---


def test_as_ref_some() -> None:
    option = Some(Box(42))
    result = option.as_ref()

    assert isinstance(result, Some)

    with result.unwrap() as ref:
        assert ~ref == 42


def test_as_ref_empty() -> None:
    result: Option[Any] = Empty().as_ref()

    assert isinstance(result, Empty)


def test_ref_as_ref_some() -> None:
    option = Some(Box(42))

    with option.borrow() as ref:
        result = Option.ref_as_ref(ref)

        assert isinstance(result, Some)

        with result.unwrap() as inner_ref:
            assert ~inner_ref == 42


def test_ref_as_ref_empty() -> None:
    option: Option[Any] = Empty()

    with option.borrow() as ref:
        result = Option.ref_as_ref(ref)

        assert isinstance(result, Empty)


def test_as_mut_some() -> None:
    option = Some(Box())
    result = option.as_mut()

    assert isinstance(result, Some)

    with result.unwrap() as ref:
        (~ref)._add(ref, 4)

    assert option.unwrap() == 4


def test_as_mut_empty() -> None:
    result: Option[Any] = Empty().as_mut()

    assert isinstance(result, Empty)


def test_ref_as_mut_some() -> None:
    option = Some(Box())

    with option.borrow_mut() as ref:
        result: Option[MutableRef[Box]] = Option.ref_as_mut(ref)

    assert isinstance(result, Some)

    with result.unwrap() as inner_ref:
        (~inner_ref)._add(inner_ref, 4)

    assert option.unwrap() == 4


def test_ref_as_mut_empty() -> None:
    option: Option[Any] = Empty()

    with option.borrow_mut() as ref:
        result = Option.ref_as_mut(ref)

    assert isinstance(result, Empty)


# --- Pattern matching ---


def test_some_pattern_matching() -> None:
    option: Option[Box] = Some(Box(42))

    match option:
        case Some(value):
            result = value
        case Empty():
            result = None

    assert result == 42


def test_empty_pattern_matching() -> None:
    option: Option[Box] = Empty()

    match option:
        case Some(value):
            result = value
        case Empty():
            result = None

    assert result is None


# --- Generic typing / subclass relationships   ---


def test_option_accepts_some() -> None:
    option: Option[Box] = Some(Box(42))

    assert isinstance(option, Option)


def test_option_accepts_empty() -> None:
    option: Option[Box] = Empty[Box]()

    assert isinstance(option, Option)


def test_some_is_option() -> None:
    assert issubclass(Some, Option)


def test_empty_is_option() -> None:
    assert issubclass(Empty, Option)
