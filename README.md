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

Custom types can be made "borrowable" by adapting their API to define operations based of the kind of reference needed: `Ref` vs `MutableRef`. However, note that mutating values or not isn't actually enforced by the library, it's left to the developer. 

Example: 
```python
from dataclasses import dataclass
from typing import Self

from pyborrow import Moved
from pyborrow import MutableRef
from pyborrow import Owned
from pyborrow import Ref
from pyborrow.own import moves
from pyborrow.own import mutates_wait
from pyborrow.own import reads_wait

# the class defines which borrow is needed for each operation
@dataclass
class Counter:
    val: int

    @classmethod
    def increment(cls, ref: MutableRef[Self]) -> None:
        (~ref).val += 1

    @classmethod
    def get_value(cls, ref: Ref[Self]) -> int:
        return (~ref).val

    @classmethod
    def forget(cls, moved: Moved[OwnedCounter]) -> None:  # Python <3.14 needs __future__.annotation
        # the move has already invalidated the caller's handle
        pass


# a wrapper hides borrow constraints
class OwnedCounter(Owned[Counter]):
    increment = mutates_wait(Counter.increment) # mutable borrow + blocking
    get_value = reads_wait(Counter.get_value)   # immutable borrow + blocking
    forget = moves(Counter.forget)              # moves

    def __init__(self, val: int) -> None:
        super().__init__(Counter(val))


def main() -> None:
    counter = OwnedCounter(0)
    for _ in range(42):
        counter.increment()
    print(counter.get_value())
    moved_counter: OwnedCounter = counter.move().take()
    # counter.get_value() -- RuntimeError "value was moved"
    print(moved_counter.get_value())
    moved_counter.forget()
    # moved_counter.get_value() -- RuntimeError "value was moved"
```

## Limitations

`pyborrow` enforces borrowing rules at runtime. It does not provide compile-time borrow checking, automatic lifetime analysis, or protection against retaining and using raw Python references outside their borrowing scope.  
`Owned.get()` and `~owned` return the raw object without borrowing it.
