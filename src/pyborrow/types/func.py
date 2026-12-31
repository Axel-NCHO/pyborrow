import dis
import inspect
from collections.abc import Callable
from collections.abc import Generator
from contextlib import ExitStack
from contextlib import contextmanager
from types import CellType
from types import CodeType
from typing import Any

from pyborrow._display import panic_display
from pyborrow.borrow import IMMUTABLE
from pyborrow.borrow import BorrowFunc
from pyborrow.borrow import borrow_mut_wait
from pyborrow.borrow import borrow_wait


@contextmanager
def borrow_captures(
    fn: Callable[..., Any], borrow: BorrowFunc[CellType, ...]
) -> Generator[None]:
    cells = {id(c): c for c in fn.__closure__ or ()}
    with ExitStack() as stack:
        for key in sorted(cells):
            stack.enter_context(borrow(cells[key]))

        # Bindings can't be changed by other wrappers from here on
        values: dict[int, Any] = {}
        for cell in cells.values():
            value = cell.cell_contents
            if type(value) not in IMMUTABLE:
                values[id(value)] = value

        for key in sorted(values):
            stack.enter_context(borrow(values[key]))
        yield


def check_supported(fn: Callable[..., Any]) -> None:
    if not inspect.isfunction(fn):
        raise TypeError("expected a plain function or lambda")
    if (
        inspect.isgeneratorfunction(fn)
        or inspect.iscoroutinefunction(fn)
        or inspect.isasyncgenfunction(fn)
    ):
        raise TypeError("body would run after the borrows are released")


def rebinds(code: CodeType, names: set[str]) -> bool:
    return any(
        i.opname in ("STORE_DEREF", "DELETE_DEREF") and i.argval in names
        for i in dis.get_instructions(code)
    ) or any(
        rebinds(c, names & set(c.co_freevars))
        for c in code.co_consts
        if isinstance(c, CodeType)
    )


class FnMut[**P, O]:
    __slots__ = "__fn"

    def __init__(self, fn: Callable[P, O]) -> None:
        check_supported(fn)
        self.__fn = fn

    def __call__(self, *args: P.args, **kwds: P.kwargs) -> O:
        with borrow_captures(self.__fn, borrow_mut_wait):
            return self.__fn(*args, **kwds)


class Fn[**P, O]:
    __slots__ = "__fn"

    def __init__(self, fn: Callable[P, O]) -> None:
        check_supported(fn)
        if rebinds(fn.__code__, set(fn.__code__.co_freevars)):
            raise TypeError("Fn cannot rebind captures; use FnMut")
        self.__fn = fn

    def __call__(self, *args: P.args, **kwds: P.kwargs) -> O:
        with borrow_captures(self.__fn, borrow_wait):
            return self.__fn(*args, **kwds)


class FnOnce[**P, O]:
    __slots__ = "__slot"

    def __init__(self, fn: Callable[P, O]) -> None:
        check_supported(fn)
        self.__slot = [fn]

    def __call__(self, *args: P.args, **kwds: P.kwargs) -> O:
        try:
            fn = self.__slot.pop()
        except IndexError:
            panic_display("FnOnce has already been called")

        with borrow_captures(fn, borrow_mut_wait):
            # Classify before the call, while the cells hold their original values
            moved: list[CellType] = [
                cell
                for cell in fn.__closure__ or ()
                if type(cell.cell_contents) not in IMMUTABLE
            ]
            try:
                return fn(*args, **kwds)
            finally:
                for cell in moved:
                    del cell.cell_contents
