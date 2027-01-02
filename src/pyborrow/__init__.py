from pyborrow.borrow import Moved
from pyborrow.borrow import Owned
from pyborrow.borrow import moves
from pyborrow.borrow import mutates
from pyborrow.borrow import reads


class Counter(Owned["Counter"]):
    def __init__(self) -> None:
        super().__init__(self)
        self._val = 0

    @mutates
    def increment(self) -> None:
        self._val += 1

    @reads
    def get_value(self) -> int:
        return self._val

    @classmethod
    def _map(
        cls,
        moved: Moved[Counter],  # Python <3.14 needs __future__.annotation
        init: int,
    ) -> Counter:
        # the move has already invalidated the caller's handle
        # use a classmethod to use the new object
        counter = (
            moved.take()
        )  # take() returns the new object, can only be called once
        counter._val = init
        return counter

    map = moves(_map)


def main() -> None:
    counter = Counter()
    for _ in range(42):
        counter.increment()
    assert counter.get_value() == 42
    new_counter: Counter = counter.map(24)
    # counter.get_value()  # -- RuntimeError "value was moved"
    assert new_counter.get_value() == 24
    new_counter.forget()
    # new_counter.get_value()  # -- RuntimeError "value was moved"
