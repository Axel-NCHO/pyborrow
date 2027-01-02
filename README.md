# pyborrow

Runtime borrowing and ownership primitives for Python.

`pyborrow` brings Rust-inspired ownership and borrowing semantics to Python, with runtime enforcement and thread-aware (not asyncio-compatible) synchronization.

It provides:

- **Owned values:** Explicit ownership and ownership transfer.
- **Immutable borrowing:** Multiple simultaneous readers.
- **Mutable borrowing:** Exclusive mutable access.
- **Blocking borrows:** Wait for conflicting borrows to finish.
- **Writer preference:** Prevent late readers from starving waiting writers.
- **Runtime validation:** Reject invalid borrows and ownership transfers.

## Basic usage

```python
from pyborrow.own import Owned

value = Owned([1, 2, 3])

# Immutable borrow
with value.borrow() as ref:
    print(~ref)

# Mutable borrow
with value.borrow_mut() as ref:
    (~ref).append(4)

# Transfer ownership
moved = value.move()
new_owner = moved.take()
```

## Borrowing rules

An object can have any number of simultaneous immutable borrows, or one mutable borrow.

`borrow()` and `borrow_mut()` raise `RuntimeError` if the borrow isn't available. `borrow_wait()` and `borrow_mut_wait()` block until it is.

While a writer is waiting, new readers must queue behind it. A thread that already holds a read can take another.

A blocking call that would wait on the thread's own borrow of the same object, such as upgrading a read to a write, raises `RuntimeError`. Deadlocks across multiple objects are not detected.

## Ownership transfer

`Owned.move()` invalidates the original owner and returns a `Moved` handle. Calling `take()` transfers the new owner out of that handle.

```python
owner = Owned([1, 2, 3])
new_owner = owner.move().take()

owner.get()  # RuntimeError
```

## Integrating pyborrow with custom types

Custom types can be made "borrowable" by adapting their API to define operations based of the kind of reference needed: `Ref` vs `MutableRef`. However, note access to values is only enforced by the library where provided 
guards are used. One could still mutate data incorrectly if they wanted to.

Example: 
```python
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
    def decrement(self) -> None:
        self._val -= 1

    @mutates
    def increment(self) -> None:
        """
        Inefficiently increment by 1
        """
        self._val += 2
        # you can call other @mutates methods of the same instance inside
        # a @mutates method
        self.decrement()

    @reads
    def get_value(self) -> int:
        # you cannot call a @muates method of the same instance inside 
        # a @reads method -- RuntimeError "would deadlock"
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

```

## Limitations

`pyborrow` enforces borrowing rules at runtime. It does not provide compile-time borrow checking, automatic lifetime analysis, or protection against retaining and using raw Python references outside their borrowing scope.  
`Owned.get()` and `~owned` return the raw object without borrowing it.
