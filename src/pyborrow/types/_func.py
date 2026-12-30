from collections.abc import Callable
from contextlib import ExitStack

from pyborrow import borrow_mut_wait

_IMMUTABLE = (type(None), bool, int, float, str, bytes)


class FnMut[**P, O]:
    def __init__(self, fn: Callable[P, O]) -> None:
        self.__fn = fn

    def __call__(self, *args: P.args, **kwds: P.kwargs) -> O:
        targets = {}
        for cell in self.__fn.__closure__ or ():
            value = cell.cell_contents
            target = cell if type(value) in _IMMUTABLE else value
            targets[id(target)] = target

        with ExitStack() as stack:
            for key in sorted(targets):
                stack.enter_context(borrow_mut_wait(targets[key]))
            return self.__fn(*args, **kwds)
