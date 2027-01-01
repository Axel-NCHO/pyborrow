from typing import Protocol
from typing import Self


class Default(Protocol):
    @classmethod
    def default(cls) -> Self: ...
