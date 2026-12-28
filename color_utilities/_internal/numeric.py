"""The hue angle, rounding and search helpers"""
# pylint: disable=invalid-name
from math import floor

from ..constants import HueInterpolation


def wrap_hue(H: int | float, full_turn: int | float = 360) -> int | float:
    """### Wraps a hue of any angle to [0, `full_turn`): 360 and 720 give 0, 400 gives 40, -30 gives 330

    Hues are angles, so any angle is a hue. Joblove & Greenberg (SIGGRAPH 1978, eq. 2) give the hue "in \
        revolutions modulo 1". CSS Color 4, 4.3 normalizes any hue to [0, 360).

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


def interpolate_hue(H1: float, H2: float, factor: float, method: HueInterpolation) -> float:
    """### Interpolates between two hues (in turns, 0-1) the way `method` says, CSS Color 4, 13.6

    ### Args:
        `H1, H2` (float): The hues in range 0-1
        `factor` (float): How far from H1 to H2, in range 0-1
        `method` (HueInterpolation): Which arc between the hues to take, see `HueInterpolation`

    ### Raises:
        TypeError: If `method` isn't a HueInterpolation member

    ### Returns:
        float: The hue in range 0-1

    ### References:
        - CSS Color 4, 13.6: https://www.w3.org/TR/css-color-4/#hue-interpolation
    """
    if not isinstance(method, HueInterpolation):
        raise TypeError("hue_method must be a HueInterpolation member!")
    # The rules of 13.6.1 to 13.6.4, with half a turn for 180 degrees
    difference = H2 - H1
    match method:
        case HueInterpolation.SHORTER: # if h2 - h1 > 180, h1 += 360; if h2 - h1 < -180, h2 += 360.
            if difference > 0.5:
                H1 += 1
            elif difference < -0.5:
                H2 += 1
        case HueInterpolation.LONGER: # if 0 < h2 - h1 < 180, h1 += 360; if -180 < h2 - h1 <= 0, h2 += 360.
            if 0 < difference < 0.5:
                H1 += 1
            elif -0.5 < difference <= 0:
                H2 += 1
        case HueInterpolation.INCREASING: # if h2 < h1, h2 += 360
            if H2 < H1:
                H2 += 1
        case HueInterpolation.DECREASING: # if h1 < h2, h1 += 360
            if H1 < H2:
                H1 += 1
    return wrap_hue(H1 + factor * (H2 - H1), 1)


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

    # How far below a half still rounds up: float noise moves exact halves, like the hue 123.5 of
    # (0, 120, 7), a hair below .5. The noise grows with the value (about 5e-13 for hues and 3e-6 for
    # 32-bit code values), so the margin is the value times margin_scale, at least min_margin and at
    # most max_margin, its size at 32-bit code values. A hue or saturation from int code values that
    # isn't a half is farther from one than the margin up to about 35 bits.
    min_margin, margin_scale, max_margin = 1e-11, 2 ** -46, 2 ** -14
    margin = min(max(abs(value) * margin_scale, min_margin), max_margin)
    return whole + 1 if fraction >= 0.5 - margin else whole


def bisect_largest(fits) -> float:
    """### Returns the largest value in range 0-1 for which `fits(value)` is True, assuming `fits(0)` is True

    ### Args:
        `fits` (Callable[[float], bool]): True for the values up to the one searched for, False above it
    """
    smaller, larger = 0.0, 1.0
    for _ in range(60):
        middle = (smaller + larger) / 2
        smaller, larger = (middle, larger) if fits(middle) else (smaller, middle)
    return smaller
