from threading import Thread
from time import sleep
from typing import Self

from .own import Moved
from .own import Owned
from .ref import MutableRef
from .ref import Ref
from .ref import borrow
from .ref import borrow_mut
from .ref import borrow_mut_wait
from .ref import borrow_wait


class Y:
    def __init__(self, val: int) -> None:
        self._a = val


class X:
    def __init__(self, val: int) -> None:
        self._a = val

    def increment(self) -> None:
        with borrow_mut(self) as ref:
            self._increment(ref)

    def increment_twice(self) -> None:
        with borrow_mut(self) as ref:
            self._increment_twice(ref)

    def read(self) -> int:
        with borrow(self) as ref:
            return self._read(ref)

    @classmethod
    def into_y(cls, moved: Moved[Self]) -> Owned[Y]:
        owned = moved.take()
        with owned.destroy():
            return Owned(Y(owned.get()._a))

    @classmethod
    def _increment_twice(cls, self: MutableRef[Self]) -> None:
        # reborrowing as mutable
        cls._increment(self)
        cls._increment(self)

    @classmethod
    def _increment(cls, self: MutableRef[Self]) -> None:
        (~self)._a += 1

    @classmethod
    def _read(cls, self: Ref[Self]) -> int:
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
    print()
    move()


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
            print("value = ", X._read(ref))
            print("value = ", x.read())  # illegal
    except RuntimeError as e:
        print(f"illegal: {e}")


def move() -> None:
    print("### MOVE")

    x = Owned(X(42))
    x.get().increment()
    print("value = ", x.get().read())

    y = X.into_y(x.move())

    try:
        x.get().increment()  # illegal, x was moved
    except RuntimeError as e:
        print(f"illegal: {e}")

    with y.borrow_mut():
        try:
            _ = y.move()
        except RuntimeError as e:
            print(f"illegal: {e}")

    print("value = ", y.get()._a)
