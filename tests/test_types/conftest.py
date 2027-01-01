from typing import Any
from typing import Callable
from typing import Self
from typing import override

from pyborrow.borrow import Clone
from pyborrow.borrow import ImmutableRef
from pyborrow.borrow import Moved
from pyborrow.borrow import MutableRef
from pyborrow.borrow import Owned
from pyborrow.borrow import Ref
from pyborrow.borrow import clone
from pyborrow.borrow import moves
from pyborrow.borrow import mutates
from pyborrow.borrow import reads


class Box(Owned["Box"], Clone):
    __slots__ = "val"

    def __init__(self, val: int = 0) -> None:
        super().__init__(self)
        self.val = val

    def __eq__(self, value: object, /) -> bool:
        if isinstance(value, Box):
            return self.val == value.val
        if isinstance(value, int):
            return self.val == value
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.val)

    @classmethod
    def _add(
        cls, ref: MutableRef[Self], amount: int = 1, *, times: int = 1
    ) -> None:
        (~ref).val += amount * times

    @classmethod
    def _value(cls, ref: ImmutableRef[Self]) -> int:
        return (~ref).val

    @classmethod
    def _fail(cls, ref: Ref[Self]) -> None:
        raise ValueError("boom")

    @classmethod
    def _call(cls, ref: Ref[Self], fn: Callable[..., Any]) -> Any:
        return fn()

    @classmethod
    def _into_box_add(
        cls, moved: Moved[Self], amount: int = 1, *, times: int = 1
    ) -> Self:
        owned = moved.take()
        owned.add(amount, times=times)
        return owned

    @classmethod
    def _ignore(cls, moved: Moved[Self]) -> None:
        pass

    @classmethod
    def _take_then_fail(cls, moved: Moved[Self]) -> None:
        moved.take()
        raise ValueError("boom")

    @override
    def _clone(self) -> Self:
        return type(self)(clone(self.val))

    add = mutates(_add)
    value = reads(_value)
    fail_read = reads(_fail)
    fail_write = mutates(_fail)
    while_reading = reads(_call)
    while_writing = mutates(_call)
    into_box_add = moves(_into_box_add)
    ignore = moves(_ignore)
    take_then_fail = moves(_take_then_fail)
