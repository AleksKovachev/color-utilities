"""Type aliases used throughout the library, and the named tuple of a LUT"""
# pylint: disable=invalid-name
from collections.abc import Sequence
from typing import NamedTuple

from numpy import ndarray

__all__ = ["Triplet", "TupleTriplet", "HueTriplet", "YxyTriplet", "CMYKColor", "AnyColor",
    "NumericColor", "ColorSeq", "HexOrTuple", "LUT"]

# 3 values of one kind in a tuple or a list. A type with one argument has no fixed length:
# tuple[int, ...] is a tuple of any number of ints, while tuple[int] is a tuple of exactly one.
Triplet = Sequence[int] | Sequence[float]
TupleTriplet = tuple[int, ...] | tuple[float, ...]
# HALF_NORMALIZED gives an int hue with floats for the other two
HueTriplet = TupleTriplet | tuple[int, float, float]
# ROUND rounds only Y
YxyTriplet = tuple[int, float, float] | tuple[float, ...]
CMYKColor = tuple[int, ...] | tuple[float, ...]

# An array is 1-D for a single color. Most functions also take arrays of many colors, which have two
# or more axes, with the values of each color on the last one.
AnyColor = str | int | float | Triplet | ndarray
NumericColor = int | float | Triplet | ndarray
ColorSeq = str | Triplet | ndarray
HexOrTuple = str | TupleTriplet


class LUT(NamedTuple):
    """### The tables of a LUT. It can have a 1D table, a 3D table or both, and then the 1D one comes first.

    ### Fields:
        `table_1D` (ndarray | None): A curve for each of R, G and B, in an array of the shape (steps, 3)
        `table_3D` (ndarray | None): The new R, G, B for evenly spaced colors, in an array of the shape \
            (steps, steps, steps, 3). `table_3D[r, g, b]` is the result for the color at the steps r, g and b.
        `range_1D` (tuple): The R, G, B at the first and at the last step of the 1D table: ((0, 0, 0), (1, 1, 1))
        `range_3D` (tuple): The same for the 3D table
        `title` (str): The title, or "" for none
    """
    table_1D: ndarray | None = None
    table_3D: ndarray | None = None
    range_1D: tuple[Sequence[float], Sequence[float]] = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    range_3D: tuple[Sequence[float], Sequence[float]] = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    title: str = ""
