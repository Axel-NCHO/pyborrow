from typing import Never


def panic_display(msg: str) -> Never:
    raise RuntimeError(msg)
