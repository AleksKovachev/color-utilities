"""Type aliases used throughout the library"""

from collections.abc import Sequence

from numpy import ndarray

__all__ = ["Triplet", "TupleTriplet", "HueTriplet", "YxyTriplet", "CMYKColor", "AnyColor",
    "NumericColor", "ColorSeq", "HexOrTuple"]

# 3 values of one kind in a tuple or a list. A type with one argument has no fixed length:
# tuple[int, ...] is a tuple of any number of ints, while tuple[int] is a tuple of exactly one.
Triplet = Sequence[int] | Sequence[float]
TupleTriplet = tuple[int, ...] | tuple[float, ...]
# HALF_NORMALIZED gives an int hue with floats for the other two
HueTriplet = TupleTriplet | tuple[int, float, float]
# ROUND rounds only Y
YxyTriplet = tuple[int, float, float] | tuple[float, ...]
CMYKColor = tuple[int, ...] | tuple[float, ...]

# An array is 1-D for a single color. The functions of `rgb`, `hue_models`, `cmyk` and `transfer_functions`,
# and most functions of `colorimetry`, also take arrays of many colors, which have two or more
# axes, with the values of each color on the last one.
AnyColor = str | int | float | Triplet | ndarray
NumericColor = int | float | Triplet | ndarray
ColorSeq = str | Triplet | ndarray
HexOrTuple = str | TupleTriplet
