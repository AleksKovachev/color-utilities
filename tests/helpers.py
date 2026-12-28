"""Contains the functions several test modules use"""
import math
from collections.abc import Sequence


def all_close(result: Sequence, expected: Sequence, abs_tol: float) -> bool:
    """Checks if result has the same length as expected and every value is within abs_tol of it"""
    return len(result) == len(expected) and all(
        math.isclose(i, j, abs_tol=abs_tol) for i, j in zip(result, expected))
