import sys

import pytest

from realization_counting.measure.tracking import CallCount, track_recursion, tracked


@track_recursion(CallCount())
def factorial(n):
    if n in [0, 1]:
        return 1
    return n * factorial(n - 1)


@pytest.mark.parametrize(
    "n, calls",
    [[1, 1], [2, 2], [3, 3]],
)
def test_track_recursion(n, calls):
    factorial.stats.reset()
    factorial(n)
    assert factorial.stats.calls == calls


def fib(n):
    if n in [0, 1]:
        return 1
    return fib(n - 1) + fib(n - 2)


@pytest.mark.parametrize(
    "n, calls",
    [[1, 1], [2, 3], [3, 5]],
)
def test_tracked(n, calls):
    with tracked(sys.modules[__name__], "fib", CallCount()) as stats:
        fib(n)
    assert stats.calls == calls
