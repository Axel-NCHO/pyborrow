from threading import Thread
from time import sleep
from typing import Self

from .ref import ImmutableRef
from .ref import MutableRef
from .ref import Ref


def borrow_mut[T](obj: T) -> MutableRef[T]:
    return MutableRef(obj)


def borrow[T](obj: T) -> Ref[T]:
    return ImmutableRef(obj)


def borrow_mut_wait[T](obj: T) -> MutableRef[T]:
    return MutableRef(obj, wait=True)


def borrow_wait[T](obj: T) -> Ref[T]:
    return ImmutableRef(obj, wait=True)


class X:
    _a: int

    def __init__(self, val: int) -> None:
        self._a = val

    def increment(self) -> None:
        with borrow_mut(self) as ref:
            self._increment_x(ref)

    def increment_twice(self) -> None:
        with borrow_mut(self) as ref:
            self._increment_x_twice(ref)

    def read(self) -> int:
        with borrow(self) as ref:
            return self._read_x(ref)

    @classmethod
    def _increment_x_twice(cls, self: MutableRef[Self]) -> None:
        # reborrowing as mutable
        cls._increment_x(self)
        cls._increment_x(self)

    @classmethod
    def _increment_x(cls, self: MutableRef[Self]) -> None:
        (~self)._a += 1

    @classmethod
    def _read_x(cls, self: Ref[Self]) -> int:
        return (~self)._a


def reader(name: str, x: X) -> None:
    print(f"{name}: requesting immutable borrow")

    with borrow_wait(x) as ref:
        print(f"{name}: acquired immutable borrow, value = {(~ref)._a}")
        sleep(1)

    print(f"{name}: released immutable borrow")


def writer(name: str, x: X) -> None:
    print(f"{name}: requesting mutable borrow")

    with borrow_mut_wait(x) as ref:
        print(f"{name}: acquired mutable borrow")
        (~ref)._a += 1
        sleep(2)

    print(f"{name}: released mutable borrow")


def main() -> None:
    concurrent_wait()
    print()
    nowait()


def concurrent_wait() -> None:
    print("### WAIT FOR LOCK RELEASE")
    x = X(42)

    t1 = Thread(target=reader, args=("Reader 1", x))
    t2 = Thread(target=reader, args=("Reader 2", x))
    t3 = Thread(target=writer, args=("Writer 1", x))
    t4 = Thread(target=reader, args=("Reader 3", x))

    t1.start()
    t2.start()

    sleep(0.2)

    t3.start()

    sleep(0.2)

    t4.start()

    for t in (t1, t2, t3, t4):
        t.join()

    print(f"Final value: {x.read()}")


def nowait() -> None:
    print("### NO WAIT ")
    x = X(42)

    try:
        with borrow(x):
            print("value = ", x.read())
            x.increment()  # illegal
    except RuntimeError as e:
        print(f"illegal: {e}")

    x.increment_twice()

    try:
        with borrow_mut(x) as ref:
            # passing a mut ref where a ref is expected is legal
            print("value = ", X._read_x(ref))
            print("value = ", x.read())  # illegal
    except RuntimeError as e:
        print(f"illegal: {e}")
