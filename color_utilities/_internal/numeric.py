"""The matrix product and the clipping, polar form, hue angle, rounding and search helpers"""
# pylint: disable=invalid-name
from collections.abc import Sequence
from math import atan2, cos, degrees, floor, radians, sin, sqrt
from typing import Final

import numpy
from numpy import ndarray

from .arrays import ArrayValueError
from ..options import HueInterpolation
from ..types import Triplet, TupleTriplet

# How far below a half still rounds up: float noise moves exact halves, like the hue 123.5 of
# (0, 120, 7), a hair below .5. The noise grows with the value (about 5e-13 for hues and 3e-6 for
# 32-bit code values), so the margin is the value times MARGIN_SCALE, at least MIN_MARGIN and at
# most MAX_MARGIN, its size at 32-bit code values. A hue or saturation from int code values that
# isn't a half is farther from one than the margin up to about 35 bits.
MIN_MARGIN:   Final[float] = 1e-11
MARGIN_SCALE: Final[float] = 2 ** -46
MAX_MARGIN:   Final[float] = 2 ** -14

# Two hues closer than this part of a full turn are the same hue
SAME_HUE_MARGIN: Final[float] = 1e-9


def apply_matrix(matrix: Sequence, values: Triplet) -> TupleTriplet:
    """### Multiplies a 3x3 matrix by 3 values, taken as a column

    ### Args:
        `matrix` (Sequence): 3 rows of 3 coefficients: tuples, lists or a numpy array
        `values` (Triplet): The 3 values

    ### Returns:
        TupleTriplet: The 3 new values
    """
    # Written out, since numpy's product and sum() are slower for 3 values. From Python 3.12 on, sum()
    # also adds floats more precisely, which would make the last digits depend on the Python version.
    first, second, third = values
    return tuple([row[0] * first + row[1] * second + row[2] * third for row in matrix])


def clip_RGB(RGB: Triplet) -> TupleTriplet:
    """### Clips each of R, G and B to range 0-1, as `Gamut.CLIP` does

    ### Args:
        `RGB` (Triplet): R, G, B on the 0-1 scale, possibly outside it, or one array for each of them

    ### Returns:
        TupleTriplet: R, G, B in range 0-1
    """
    R, G, B = RGB
    if isinstance(R, ndarray):
        return numpy.clip(R, 0.0, 1.0), numpy.clip(G, 0.0, 1.0), numpy.clip(B, 0.0, 1.0)
    return min(max(R, 0.0), 1.0), min(max(G, 0.0), 1.0), min(max(B, 0.0), 1.0)


def rectangular_to_polar(A: float, B: float, powerless_chroma: float) -> tuple[float, float]:
    """### Returns the chroma and the hue angle of the two color axes of a color space, such as a* and b*

    ### Args:
        `A` (float): The value on the axis of the hue 0
        `B` (float): The value on the axis of the hue 90
        `powerless_chroma` (float): The largest chroma that has no hue. The hue is 0 there.

    ### Returns:
        tuple[float, float]: The chroma, 0 or more, and the hue in degrees (0-360, 360 excluded)
    """
    # C = (a^2 + b^2)^(1/2) and h = arctan(b/a), where atan2 picks the quadrant from the signs of a and b
    if isinstance(A, ndarray):
        C = numpy.sqrt(A ** 2.0 + B ** 2.0)
        H = wrap_hue_array(numpy.degrees(numpy.arctan2(B, A)))
        return C, numpy.where(C > powerless_chroma, H, 0.0)
    C = sqrt(A ** 2 + B ** 2)
    return C, wrap_hue(degrees(atan2(B, A))) if C > powerless_chroma else 0.0


def polar_to_rectangular(C: float, H: float) -> tuple[float, float]:
    """### Returns the values on the two color axes of a color space, the inverse of `rectangular_to_polar`

    ### Args:
        `C` (float): The chroma
        `H` (float): The hue in degrees, any angle

    ### Returns:
        tuple[float, float]: The values on the axes of the hues 0 and 90
    """
    # a = C * cos(h) and b = C * sin(h)
    if isinstance(C, ndarray):
        H = numpy.radians(H)
        return C * numpy.cos(H), C * numpy.sin(H)
    H = radians(H)
    return C * cos(H), C * sin(H)


def wrap_hue(H: int | float, full_turn: int | float = 360) -> int | float:
    """### Wraps a hue of any angle to [0, `full_turn`): 360 and 720 give 0, 400 gives 40, -30 gives 330

    Hues are angles, so any angle is a hue. Joblove & Greenberg (SIGGRAPH 1978, eq. 2) give the \
        hue "in revolutions modulo 1". CSS Color 4, 4.3 normalizes any hue to [0, 360).

    ### Args:
        `H` (int | float): The hue
        `full_turn` (int | float, optional): One full turn: 360 for degrees, 1 for normalized hues. Defaults to 360.

    ### References:
        - Joblove & Greenberg, SIGGRAPH 1978, eq. 2: https://doi.org/10.1145/965139.807362
        - CSS Color 4, 4.3: https://www.w3.org/TR/css-color-4/#hue-syntax
    """
    H %= full_turn
    # A tiny negative float wraps to full_turn itself (-1e-17 % 360 is 360.0), which is 0
    return H if H < full_turn else H - full_turn


def wrap_hue_array(H: ndarray, full_turn: int | float = 360) -> ndarray:
    """### Wraps the hues of an array, as `wrap_hue` does"""
    H = H % full_turn
    return numpy.where(H < full_turn, H, H - full_turn)


def fix_hues(
    H1: float | ndarray,
    H2: float | ndarray,
    method: HueInterpolation,
    full_turn: int | float = 360) -> tuple[float | ndarray, float | ndarray]:
    """### Adds full turns to two hues, so the straight way from one to the other is the arc `method` picks

    The hues between them can then be calculated like any other value. They can be above a full turn.

    ### Args:
        `H1, H2` (float | ndarray): The hues in range 0-`full_turn`, or arrays of them
        `method` (HueInterpolation): Which arc between the hues to take, see `HueInterpolation`
        `full_turn` (int | float, optional): One full turn: 360 for degrees, 1 for normalized hues. Defaults to 360.

    ### Raises:
        TypeError: If `method` isn't a HueInterpolation member

    ### Returns:
        tuple[float | ndarray, float | ndarray]: The two hues, each one up to a full turn larger

    ### References:
        - CSS Color 4, 13.6: https://www.w3.org/TR/css-color-4/#hue-interpolation
    """
    # Two shades of one color have the same hue, except for float noise (up to about 3e-12 degrees). Without this, the
    # noise would decide whether `INCREASING` and `DECREASING` stay at the hue or go around the whole wheel.
    distance = abs(H2 - H1)
    is_same = (distance < full_turn * SAME_HUE_MARGIN) | (distance > full_turn * (1 - SAME_HUE_MARGIN))
    H2 = numpy.where(is_same, H1, H2) if isinstance(is_same, ndarray) else H1 if is_same else H2

    # The rules of 13.6.1 to 13.6.4. A condition counts as 1 where it's met and as 0 elsewhere.
    difference, half_turn = H2 - H1, full_turn / 2
    match method:
        case HueInterpolation.SHORTER: # if h2 - h1 > 180, h1 += 360; if h2 - h1 < -180, h2 += 360.
            return H1 + full_turn * (difference > half_turn), H2 + full_turn * (difference < -half_turn)
        case HueInterpolation.LONGER: # if 0 < h2 - h1 < 180, h1 += 360; if -180 < h2 - h1 <= 0, h2 += 360.
            return (H1 + full_turn * ((difference > 0) & (difference < half_turn)),
                    H2 + full_turn * ((difference > -half_turn) & (difference <= 0)))
        case HueInterpolation.INCREASING: # if h2 < h1, h2 += 360
            return H1, H2 + full_turn * (difference < 0)
        case HueInterpolation.DECREASING: # if h1 < h2, h1 += 360
            return H1 + full_turn * (difference > 0), H2
        case _:
            raise TypeError("hue_method must be a HueInterpolation member!")


def round_half_up(value: int | float) -> int:
    """### Rounds to the nearest integer, with halves towards +infinity: 2.5 gives 3 and -2.5 gives -2

    CSS Color 4 rounds a color component that can't keep its precision "towards +∞" (5.1), and so does \
        every serialization of color values (16). Python's round() gives halves to the even integer (2.5 gives 2). \
        A value a hair below a half, an exact half moved by float noise, also rounds up.

    ### Args:
        `value` (int | float): The number to round

    ### References:
        - CSS Color 4, 5.1: https://www.w3.org/TR/css-color-4/#rgb-functions
        - CSS Color 4, 16: https://www.w3.org/TR/css-color-4/#serializing-color-values
    """
    whole = floor(value)
    fraction = value - whole
    if fraction >= 0.5:
        return whole + 1
    # 0.4999 is below 0.5 minus the largest margin, so most values skip the margin
    if fraction < 0.4999:
        return whole

    margin = min(max(abs(value) * MARGIN_SCALE, MIN_MARGIN), MAX_MARGIN)
    return whole + 1 if fraction >= 0.5 - margin else whole


def round_half_up_array(values: ndarray) -> ndarray:
    """### Rounds the values of an array to int64, as `round_half_up` does

    ### Raises:
        ArrayValueError: If int64 can't hold a value, or a value is NaN
    """
    fits = numpy.abs(values) < 2.0 ** 63
    if not fits.all():
        raise ArrayValueError("The values of a color are too large to round!", int(fits.argmin()))
    whole = numpy.floor(values)
    margin = numpy.clip(numpy.abs(values) * MARGIN_SCALE, MIN_MARGIN, MAX_MARGIN)
    return (whole + (values - whole >= 0.5 - margin)).astype(numpy.int64)


def bisect_largest(fits) -> float:
    """### Returns the largest value in range 0-1 for which `fits(value)` is True, assuming `fits(0)` is True

    ### Args:
        `fits` (Callable[[float], bool]): True for the values up to the one searched for, False above it. It can \
            also give an array with one bool for each of many searches, which then gets an array of values.
    """
    smaller, larger = 0.0, 1.0
    for _ in range(60):
        middle = (smaller + larger) / 2
        is_fitting = fits(middle)
        if isinstance(is_fitting, ndarray):
            smaller, larger = numpy.where(is_fitting, middle, smaller), numpy.where(is_fitting, larger, middle)
        else:
            smaller, larger = (middle, larger) if is_fitting else (smaller, middle)
    return smaller
