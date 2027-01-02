import dis
import inspect
from collections.abc import Callable
from collections.abc import Generator
from contextlib import ExitStack
from contextlib import contextmanager
from types import CellType
from types import CodeType
from types import FunctionType
from typing import Any

from pyborrow._display import panic_display
from pyborrow.borrow import IMMUTABLE
from pyborrow.borrow import Ref
from pyborrow.borrow import borrow_mut_wait
from pyborrow.borrow import borrow_wait
from pyborrow.borrow import check_exits_before_borrow_ends


def move_captures[**P, O](fn: Callable[P, O]) -> Callable[P, O]:
    """
    Give fn its own cells and unbind the non-IMMUTABLE originals.
    """
    # Exclusive borrow first, so nothing is moved out from under another borrow
    with borrow_captures(fn, borrow_mut_wait):
        outer = fn.__closure__ or ()
        moved = FunctionType(
            fn.__code__,
            fn.__globals__,
            fn.__name__,
            fn.__defaults__,
            tuple(CellType(cell.cell_contents) for cell in outer),
        )
        moved.__kwdefaults__ = fn.__kwdefaults__

        for cell in outer:
            if type(cell.cell_contents) not in IMMUTABLE:
                del cell.cell_contents
    return moved


@contextmanager
def borrow_captures(
    fn: Callable[..., Any], borrow: Callable[[object], Ref[Any]]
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
    """
    Check that it's a plain function or lambda that also satisfies
    borrowing requirements.
    """
    if not inspect.isfunction(fn):
        raise TypeError("expected a plain function or lambda")
    check_exits_before_borrow_ends(fn)


def rebinds(code: CodeType, names: set[str]) -> bool:
    """
    Check for closure-cell rebinded variables, including inside nested functions.
    """
    # rebinding is checked by inspecting the byte code for these
    # instructions:
    #
    # - STORE_DEREF: Assigns a value to a variable stored in a closure cell
    #       https://docs.python.org/3/library/dis.html#opcode-STORE_DEREF
    # - DELETE_DEREF: Deletes a variable stored in a closure cell
    #       https://docs.python.org/3/library/dis.html#opcode-DELETE_DEREF
    return any(
        i.opname in ("STORE_DEREF", "DELETE_DEREF") and i.argval in names
        for i in dis.get_instructions(code)
    ) or any(
        rebinds(c, names & set(c.co_freevars))
        for c in code.co_consts
        if isinstance(c, CodeType)
    )


class FnMut[**P, O]:
    """
    A closure that can be called repeatedly and may mutate state.
    """

    __slots__ = "__fn"

    def __init__(self, fn: Callable[P, O], *, move: bool = False) -> None:
        check_supported(fn)
        self.__fn = move_captures(fn) if move else fn

    def __call__(self, *args: P.args, **kwds: P.kwargs) -> O:
        with borrow_captures(self.__fn, borrow_mut_wait):
            return self.__fn(*args, **kwds)


def to_fnmut[**P, O](fn: Callable[P, O]) -> FnMut[P, O]:
    """
    Returns the same function if it's already an FnMut,
    or tries to create a new FnMut.

    Rejects Fn and FnOnce.
    """
    if isinstance(fn, (Fn, FnOnce)):
        panic_display("expected FnMut")
    return _to_fn(fn, FnMut)


class Fn[**P, O]:
    """
    A closure that can be called repeatedly and does mot mutate state.
    """

    __slots__ = "__fn"

    def __init__(self, fn: Callable[P, O], *, move: bool = False) -> None:
        check_supported(fn)
        # Reject before moving, so a failed constructor leaves captures intact
        if rebinds(fn.__code__, set(fn.__code__.co_freevars)):
            raise TypeError("Fn cannot rebind captures; use FnMut")
        self.__fn = move_captures(fn) if move else fn

    def __call__(self, *args: P.args, **kwds: P.kwargs) -> O:
        with borrow_captures(self.__fn, borrow_wait):
            return self.__fn(*args, **kwds)


def to_fn[**P, O](fn: Callable[P, O]) -> Fn[P, O]:
    """
    Returns the same function if it's already an Fn,
    or tries to create a new Fn.

    Rejects FnMut and FnOnce.
    """
    if isinstance(fn, (FnMut, FnOnce)):
        panic_display("expected Fn")
    return _to_fn(fn, Fn)


class FnOnce[**P, O]:
    """
    A closure that can be called only once and may mutate state.
    With move=True it takes its captures when created.
    """

    __slots__ = "__slot"

    def __init__(self, fn: Callable[P, O], *, move: bool = False) -> None:
        check_supported(fn)
        self.__slot = [move_captures(fn) if move else fn]

    def __call__(self, *args: P.args, **kwds: P.kwargs) -> O:
        try:
            fn = self.__slot.pop()
        except IndexError:
            panic_display("FnOnce has already been called")

        with borrow_captures(fn, borrow_mut_wait):
            return fn(*args, **kwds)


def to_fnonce[**P, O](fn: Callable[P, O]) -> FnOnce[P, O]:
    """
    Returns the same function if it's already an FnOnce,
    or tries to create a new FnOnce.

    Rejects FnMut and Fn.
    """
    if isinstance(fn, (Fn, FnMut)):
        panic_display("expected FnOnce")
    return _to_fn(fn, FnOnce)


def _to_fn[**P, O, F: Fn[..., Any] | FnMut[..., Any] | FnOnce[..., Any]](
    fn: Callable[P, O],
    fn_type: type[F],
) -> F:
    if isinstance(fn, fn_type):
        return fn
    return fn_type(fn)
