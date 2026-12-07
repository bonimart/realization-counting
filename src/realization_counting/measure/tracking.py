import functools
import typing
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType
from unittest.mock import patch


class Stats(typing.Protocol):
    def reset(self) -> None: ...
    def update(self, *args: typing.Any, **kwargs: typing.Any) -> None: ...
    def export(self) -> dict[str, typing.Any]: ...


@dataclass
class CallCount:
    calls: int = 0

    def reset(self) -> None:
        self.calls = 0

    def update(self, *args, **kwargs) -> None:
        self.calls += 1

    def export(self) -> dict:
        return {"calls": self.calls}


class TrackedFunction[S: Stats, **P, R](typing.Protocol):
    """Typing helper for functions wrapped inside `track_recursion` decorator."""

    stats: S

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...


def track_recursion[S: Stats, **P, R](
    stats: S,
) -> typing.Callable[[typing.Callable[P, R]], TrackedFunction[S, P, R]]:
    """Update of Stats before calling the internal function"""

    def decorator(func: typing.Callable[P, R]) -> TrackedFunction[S, P, R]:

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            stats.update(*args, **kwargs)
            return func(*args, **kwargs)

        wrapper.stats = stats  # ty: ignore[missing-attribute]
        return typing.cast(TrackedFunction[S, P, R], wrapper)

    return decorator


@contextmanager
def patched[F: typing.Callable[..., typing.Any]](
    module: ModuleType, name: str, decorator: typing.Callable[[F], F]
) -> typing.Generator[F]:
    """Replace `module.name` with `decorator(module.name)` so recursive calls go through it too."""
    func = decorator(getattr(module, name))
    with patch.object(module, name, func):
        yield func


@contextmanager
def tracked[S: Stats](module: ModuleType, name: str, stats: S) -> typing.Generator[S]:
    """Patch `module.name` with track_recursion and yield the stats of the decorator."""
    with patched(module, name, track_recursion(stats)) as func:
        yield func.stats
