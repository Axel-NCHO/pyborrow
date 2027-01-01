from collections.abc import Generator

import pytest

from pyborrow.borrow import Owned
from pyborrow.borrow import Ref
from pyborrow.types.iter import Iterator
from pyborrow.types.result import Some

# --- iteration, mapping, filtering ---


def values(iterator: Iterator[Owned[int]]) -> list[int]:
    return [~item for item in iterator]


def test_empty_iterator() -> None:
    it: Iterator[Owned[int]] = Iterator([])
    assert it.next().is_none()


def test_next() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3)])

    assert it.next() == Some(Owned(1))
    assert it.next() == Some(Owned(2))
    assert it.next() == Some(Owned(3))
    assert it.next().is_none()


def test_map() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3)])
    result = it.map(lambda x: Owned(~x * 2))
    assert values(result) == [2, 4, 6]


def test_filter() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3), Owned(4)])
    result = it.filter(lambda x: ~x % 2 == 0)
    assert values(result) == [2, 4]


def test_filter_all() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3)])
    result = it.filter(lambda x: False)
    assert values(result) == []


def test_filter_none() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3)])
    result = it.filter(lambda x: True)
    assert values(result) == [1, 2, 3]


def test_map_filter_chain() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3), Owned(4), Owned(5)])
    result = (
        it.filter(lambda x: ~x % 2 == 1)
        .map(lambda x: Owned(~x * 10))
        .filter(lambda x: ~x > 20)
    )
    assert values(result) == [30, 50]


def test_map_empty() -> None:
    it: Iterator[Owned[int]] = Iterator([])
    result = it.map(lambda x: Owned(~x * 2))
    assert values(result) == []


def test_single_element() -> None:
    it = Iterator([Owned(42)])
    assert values(it) == [42]


def test_from_iter() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3)])
    result = Iterator.from_iter(it.move())
    assert values(result) == [1, 2, 3]


def test_collect() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3), Owned(4)])
    result = (
        it.filter(lambda x: ~x % 2 == 0)
        .map(lambda x: Owned(~x * 10))
        .collect(Iterator.from_iter)
    )
    assert values(result) == [20, 40]


def test_iterable_source() -> None:
    it = Iterator(map(lambda x: Owned(x), range(5)))
    assert list(it) == [0, 1, 2, 3, 4]


def test_generator_source() -> None:

    def source() -> Generator[Owned[int]]:
        yield Owned(10)
        yield Owned(20)
        yield Owned(30)

    it = Iterator(source())
    assert values(it) == [10, 20, 30]


def test_map_preserves_order() -> None:
    it = Iterator([Owned(3), Owned(1), Owned(2)])
    result = it.map(lambda x: Owned(~x * 10))
    assert values(result) == [30, 10, 20]


def test_filter_preserves_order() -> None:
    it = Iterator([Owned(5), Owned(2), Owned(4), Owned(1)])
    result = it.filter(lambda x: ~x > 2)
    assert values(result) == [5, 4]


def test_predicate_exception() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3)])
    it.next()

    def predicate(x: Ref[int]) -> bool:
        if ~x == 2:
            raise ValueError("predicate failed")
        return True

    result = it.filter(predicate)
    with pytest.raises(ValueError, match="predicate failed"):
        result.next()


def test_mapper_exception() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3)])

    def mapper(x: Owned[int]) -> Owned[int]:
        if ~x == 2:
            raise ValueError("mapper failed")
        return Owned(~x * 2)

    result = it.map(mapper)
    assert result.next() == Some(Owned(2))

    with pytest.raises(ValueError, match="mapper failed"):
        result.next()


# --- borrowing ---


def test_iterator_generator_close() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3)])
    generator = iter(it)
    assert ~next(generator) == 1
    generator.close()


def test_iterator_generator_exception() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3)])

    def consume() -> None:
        for item in it:
            assert ~item == 1
            raise ValueError("consumer failed")

    with pytest.raises(ValueError, match="consumer failed"):
        consume()


def test_iterator_partial_consumption() -> None:
    it = Iterator([Owned(1), Owned(2), Owned(3)])
    generator = iter(it)
    assert ~next(generator) == 1
    assert ~next(generator) == 2
    generator.close()
