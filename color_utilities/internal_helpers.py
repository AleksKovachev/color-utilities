"""A collection of useful reusable internal functions"""
# pylint: disable=invalid-name
from bisect import bisect_left
from collections.abc import Sequence
from fractions import Fraction
from functools import cache, cached_property
from math import atan2, copysign, cos, dist, floor, inf, isfinite, lcm, pi, radians, sin, sqrt
from numbers import Integral, Real
from numpy import array, bool_, ndarray, roots
from numpy.linalg import inv

from . import converters as co
from . import transfer_functions as tf
from . import xyz_helpers as xh
from ._kernels import hue_models as hue_kernels
from .color_spaces import COLOR_SPACES as CS
from .constants import (RGBOut, HueOut, ScaleOut, LStarOut, ColorModel, Gamut, GamutMapping, HueInterpolation, MixSpace,
                        Adaptation, ColorSpace, Illuminant, MatrixSource, Negatives, Observer, YCbCrStandard,
                        YCBCR_WEIGHTS)
from .settings import settings
from .types import ColorSeq, Triplet, TupleTriplet, HueTriplet, HexOrTuple
from .xyz_data import ILLUMINANTS, OKLAB_MATRICES

MATRIX_RGB_TO_YC1C2 = array((
    (0.2126, 0.7152, 0.0722),
    (1, -0.5, -0.5),
    (0, -sqrt(3) / 2, sqrt(3) / 2)))
MATRIX_YC1C2_TO_RGB = inv(MATRIX_RGB_TO_YC1C2)


def check_depth(depth: int, allowed: tuple | None = None) -> int:
    """### Checks a bit depth and returns it as an int (10.0 gives 10)

    ### Args:
        `depth` (int | float): The bit depth: a whole number, 1 or more. There is no highest depth.
        `allowed` (tuple | None, optional): The only depths a function supports, or None for any. Defaults to None.

    ### Raises:
        TypeError: If the depth isn't a number, or is a bool
        ValueError: If the depth isn't whole, is below 1, or isn't in `allowed`
    """
    if isinstance(depth, (bool, bool_)) or not isinstance(depth, Real):
        raise TypeError(f"The bit depth must be a whole number, got {depth!r}!")
    if not isfinite(depth) or depth % 1 != 0 or depth < 1:
        raise ValueError(f"The bit depth must be a whole number of 1 or more, got {depth}!")
    depth = int(depth)
    if allowed is not None and depth not in allowed:
        raise ValueError(f"The bit depth must be one of {', '.join(str(i) for i in allowed)}, got {depth}!")
    return depth


def check_numbers(values, count: int, name: str) -> tuple:
    """### Checks the values of a color and returns them as a tuple of Python ints and floats

    The values come as `count` separate values or as one sequence (a tuple, a list or a 1-D numpy array) of \
        `count` values. Integral numbers (Python and numpy ints) become ints, the other real numbers (Python \
        and numpy floats) become floats.

    ### Args:
        `values` (tuple | list): The values as a function received them
        `count` (int): How many values the color has
        `name` (str): The names of the values for the error messages, "R, G, B"

    ### Raises:
        TypeError: If the input isn't a sequence of numbers, or a value is a bool
        ValueError: If there aren't `count` values, or a value is NaN or infinite
    """
    if isinstance(values, (tuple, list)) and len(values) == 1 and isinstance(values[0], (Sequence, ndarray)):
        values = values[0]
    if isinstance(values, ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be a 1-D array, got the shape {values.shape}!")
        values = values.tolist()
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be {count} numbers or a tuple/list of them, got {type(values).__name__}!")
    if len(values) != count:
        raise ValueError(f"{name} must be {count} values, got {len(values)}!")

    for value in values:
        if isinstance(value, (bool, bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be ints or floats, got {value!r}!")
        if not isinstance(value, Integral) and not isfinite(value):
            raise ValueError(f"{name} can't be NaN or infinite, got {float(value)}!")
    return tuple(int(value) if isinstance(value, Integral) else float(value) for value in values)


def check_limits(values: tuple, limits: tuple, names: tuple) -> None:
    """### Raises a ValueError for the first value outside its limits

    ### Args:
        `values` (tuple): The values
        `limits` (tuple): One (lowest, highest) pair for each value. -inf or inf leaves an end open.
        `names` (tuple): The name of each value, for the error message

    ### Raises:
        ValueError: "S = 120 is outside 0-100!"
    """
    for value, (lowest, highest), name in zip(values, limits, names):
        if not lowest <= value <= highest:
            if highest == inf:
                raise ValueError(f"{name} = {value} must be {lowest} or more!")
            if lowest == -inf:
                raise ValueError(f"{name} = {value} must be {highest} or less!")
            raise ValueError(f"{name} = {value} is outside {lowest}-{highest}!")


def parse_Hex(color: str, depth: int = 8) -> list[int]:
    """### Reads a hex color and returns its R, G, B code values
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (str): A hex color in the form "dec0de" or "#0ff1ce"
        `depth` (int): The bit depth of the code values, already checked. Defaults to 8-bit (range 0-255)

    ### Raises:
        ValueError: If the string isn't 3 hex numbers of the depth's length

    ### Returns:
        list[int]: Red, Green, Blue as ints in range 0-255
    """
    max_value = (2 ** depth) - 1   # The largest code value per channel for the given bit depth
    # The hex digits per channel: as many as the largest code value has
    digits = len(f"{max_value:x}")

    color = color.strip().strip("#").strip()
    if len(color) != digits * 3:    # 3 channels (R, G, B)
        raise ValueError(f"Input color should be of length {digits * 3} for {depth}-bit color")

    try:
        return [int(color[i:i+digits], 16) for i in range(0, digits * 3, digits)]
    except ValueError as error:
        raise ValueError(f"{color!r} isn't a valid hex color!") from error


def format_Hex(codes: tuple[int, ...], depth: int = 8, pound: bool = True) -> str:
    """### Writes R, G, B code values as a hex color
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `codes` (tuple[int, ...]): Red, Green, Blue as ints in range 0-255
        `depth` (int): The bit depth of the code values, already checked. Defaults to 8-bit (range 0-255)
        `pound` (bool): Whether to return the result with a pound sign prefix "#c0ffed" instead of just "dec1de"

    ### Returns:
        str: Hex string in either `add1c7` | `#effec7` form
    """
    max_value = (2 ** depth) - 1   # The largest code value per channel for the given bit depth
    # The hex digits per channel: as many as the largest code value has
    digits = len(f"{max_value:x}")
    hexed = ''.join(f"{i:0{digits}x}" for i in codes)

    pound_sign = "#" if pound else ""
    return f"{pound_sign}{hexed}"


def check_color(
    color: ColorSeq,
    depth: int = 8,
    normalized: bool | None = False,
    limits: tuple | None = (0, 1)) -> TupleTriplet:
    """### Checks the type of the color input and returns R, G, B values
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    Ints (Python or numpy) are code values in range 0-255, and floats (Python or numpy) are in range 0-1. \
        All three must be of one kind. Nothing is rounded.

    ### Args:
        `color` (ColorSeq): String "c0ffee", "#decaff", or a tuple/list/1-D numpy array (R, G, B) \
            where the values should be either int in range 0-255 or float in range 0-1.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255).
        `normalized` (bool | None, optional): True returns R, G, B as floats in range 0-1. False returns them \
            in range 0-255: ints for int and hex input, unrounded floats for float input. None returns them \
            as given (ints for int and hex input, floats in range 0-1 for float input). Defaults to False.
        `limits` (tuple | None, optional): The lowest and the highest allowed value on the 0-1 scale \
            ((0, 1) allows 0-255 for ints), or None for no range check. Defaults to (0, 1).

    ### Raises:
        TypeError: If the color isn't a hex string or 3 numbers, a value is a bool, or ints and floats are mixed
        ValueError: If a hex string isn't 3 hex numbers of the depth's length, there aren't 3 values, \
            or a value is NaN, infinite or outside `limits`

    ### Returns:
        tuple(R, G, B): R, G, B in the form `normalized` asks for
    """
    depth = check_depth(depth)
    max_value = (2 ** depth) - 1

    if isinstance(color, (tuple, list)) and len(color) == 1 and isinstance(color[0], str):
        color = color[0]
    if isinstance(color, str):
        R, G, B = parse_Hex(color, depth=depth)
    else:
        R, G, B = check_numbers(color, 3, "R, G, B")

    # Integral first: 1 and 1.0 are both real numbers, but only the int is a code value
    if all(isinstance(i, int) for i in (R, G, B)):
        if limits is not None:
            code_limits = (limits[0] * max_value, limits[1] * max_value)
            check_limits((R, G, B), (code_limits,) * 3, ("R", "G", "B"))
        if normalized:
            return R / max_value, G / max_value, B / max_value
        return R, G, B

    if all(isinstance(i, float) for i in (R, G, B)):
        if limits is not None:
            check_limits((R, G, B), (limits,) * 3, ("R", "G", "B"))
        if normalized or normalized is None:
            return R, G, B
        return R * max_value, G * max_value, B * max_value

    raise TypeError(f"R, G and B must all be ints (code values) or all floats (range 0-1), got {(R, G, B)}!")


def check_RGBA(color: ColorSeq, depth: int = 8) -> tuple[float, float, float, float]:
    """### Checks a color with an alpha and returns R, G, B and the alpha as floats in range 0-1
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    The alpha is the 4th value, in the same form as R, G and B: as many more hex digits as each of R, G and B \
        has ("ff800080" at 8 bits), an int in range 0-255 or a float in range 0-1. A color without one is \
        fully opaque, as in CSS Color 4, 5.2.

    ### Args:
        `color` (ColorSeq): String "c0ffee", "#decaff80", or a tuple/list/1-D numpy array (R, G, B) or \
            (R, G, B, A), as `check_color` takes it
        `depth` (int | float): The bit depth of the input values. Defaults to 8-bit (range 0-255).

    ### Raises:
        TypeError: As `check_color`, or if the alpha and R, G, B aren't all ints or all floats
        ValueError: As `check_color`, or if the alpha is outside 0-255 or 0-1

    ### Returns:
        tuple(R, G, B, A): The 4 values as floats in range 0-1

    ### References:
        - CSS Color 4, 5.2: https://www.w3.org/TR/css-color-4/#hex-notation
    """
    depth = check_depth(depth)
    max_value = (2 ** depth) - 1

    if isinstance(color, str):
        # As many digits as one of R, G and B has at this depth
        digits = len(f"{max_value:x}")
        hex_digits = color.strip().strip("#").strip()
        if len(hex_digits) == 4 * digits:
            try:
                color = tuple(int(hex_digits[i:i + digits], 16) for i in range(0, 4 * digits, digits))
            except ValueError as error:
                raise ValueError(f"{color!r} isn't a valid hex color!") from error

    if not isinstance(color, (Sequence, ndarray)) or isinstance(color, str) or len(color) != 4:
        return (*check_color(color, depth=depth, normalized=True), 1.0)

    R, G, B, A = check_numbers(color, 4, "R, G, B, A")
    RGB = check_color((R, G, B), depth=depth, normalized=True)
    # The alpha has the same form as R, G and B
    if isinstance(A, int) != isinstance(R, int):
        raise TypeError(f"R, G, B and A must all be ints (code values) or all floats (range 0-1), got {(R, G, B, A)}!")
    check_limits((A,), ((0, max_value if isinstance(A, int) else 1),), ("A",))
    return (*RGB, A / max_value if isinstance(A, int) else A)


def sRGB_to_space(RGB: Triplet, space: MixSpace, depth: int = 8) -> TupleTriplet:
    """### Converts sRGB values to the space a MixSpace member names: encoded sRGB, linear sRGB, CIE L*a*b* or Oklab

    ### Args:
        `RGB` (Triplet): R, G, B in range 0-(2^depth - 1), as `check_color` gives them with `normalized=False`
        `space` (MixSpace): SRGB keeps the values, SRGB_LINEAR decodes them to linear light (range 0-1), LAB \
            converts them to CIE L*a*b* with the CSS D50 white, adapted from sRGB's D65 with Bradford as CSS \
            Color 4 does, and OKLAB to Oklab
        `depth` (int | float): The bit depth of the R, G, B values. Defaults to 8-bit (range 0-255).

    ### Raises:
        TypeError: If `space` isn't a MixSpace member

    ### Returns:
        TupleTriplet: The 3 values in `space`, as floats (or the input values for SRGB)

    ### References:
        - CSS Color 4, the conversion from sRGB to Lab: https://www.w3.org/TR/css-color-4/#predefined-to-lab
    """
    if not isinstance(space, MixSpace):
        raise TypeError("space must be a MixSpace member!")
    if space == MixSpace.SRGB:
        return tuple(RGB)

    max_value = (2 ** depth) - 1
    normalized = tuple(float(i / max_value) for i in RGB)
    if space == MixSpace.SRGB_LINEAR:
        return tf.sRGB(normalized, depth=depth, decode=True, negatives=Negatives.MIRROR)
    white = {"observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
    css_d50, css_d65, srgb, direct = Illuminant.CSS_D50, Illuminant.CSS_D65, ColorSpace.SRGB, ScaleOut.DIRECT
    if space == MixSpace.OKLAB:
        XYZ = co.RGB_to_XYZ(normalized, illuminant=css_d65, color_space=srgb, output=direct, **white)
        return co.XYZ_to_Oklab(XYZ, xyz_illuminant=css_d65, adaptation=Adaptation.BRADFORD)
    XYZ = co.RGB_to_XYZ(normalized, illuminant=css_d50, color_space=ColorSpace.SRGB, output=direct, **white)
    LAB = co.XYZ_to_Lab(XYZ, xyz_illuminant=css_d50, lab_illuminant=css_d50, output=LStarOut.DIRECT, **white)
    return tuple(float(i) for i in LAB)


def space_to_sRGB(values: Triplet, space: MixSpace, depth: int = 8) -> TupleTriplet:
    """### Converts values from `sRGB_to_space` (or a mix of them) back to sRGB

    ### Args:
        `values` (Triplet): The 3 values in `space`
        `space` (MixSpace): The space of the values
        `depth` (int | float): The bit depth of the result. Defaults to 8-bit (range 0-255).

    ### Raises:
        TypeError: If `space` isn't a MixSpace member

    ### Returns:
        TupleTriplet: R, G, B as floats in range 0-(2^depth - 1), unrounded, the same form `sRGB_to_space` takes. \
            Encoded sRGB values come back as they are, so exact halves stay exact for `return_RGB`. \
            Lab and Oklab values outside the sRGB gamut are clamped (`XYZ_to_RGB` clamps them).
    """
    match space:
        case MixSpace.SRGB:
            return tuple(values)
        case MixSpace.SRGB_LINEAR:
            RGB = tf.sRGB(tuple(values), depth=depth, negatives=Negatives.MIRROR, output=RGBOut.NORMALIZED)
        case MixSpace.LAB:
            white = {"observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
            css_d50 = Illuminant.CSS_D50
            XYZ = co.Lab_to_XYZ(tuple(values), lab_illuminant=css_d50, xyz_illuminant=css_d50, **white)
            RGB = co.XYZ_to_RGB(XYZ, illuminant=css_d50, color_space=ColorSpace.SRGB, gamut=Gamut.CLIP,
                                output=RGBOut.NORMALIZED, **white)
        case MixSpace.OKLAB:
            white = {"observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
            css_d65 = Illuminant.CSS_D65
            XYZ = co.Oklab_to_XYZ(tuple(values), xyz_illuminant=css_d65, adaptation=Adaptation.BRADFORD)
            RGB = co.XYZ_to_RGB(XYZ, illuminant=css_d65, color_space=ColorSpace.SRGB, gamut=Gamut.CLIP,
                                output=RGBOut.NORMALIZED, **white)
        case _:
            raise TypeError("space must be a MixSpace member!")
    max_value = (2 ** depth) - 1
    # float(): XYZ_to_RGB gives numpy floats
    return tuple(float(i) * max_value for i in RGB)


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


def check_HSW(vals: tuple | list, output = HueOut.ROUND) -> HueTriplet:
    """### Checks if 3-element values HSW (W-wildcard, could be Lightness, Value, etc.) have correct type of elements

    The hue can be any angle: it wraps to 0-360 degrees (0-1 for a float hue), so 360 is 0 and 400 is 40.

    ### Args:
        `vals` (tuple | list): Tuple/list of 3 values or tuple/list containing 1 tuple/list with 3 values: \
            all ints (H in degrees, S and W in range 0-100), all floats in range 0-1, or an int H in degrees \
            with S and W as floats in range 0-1
        `output` (HueOut, optional): The ranges of the returned values, see `HueOut`. Nothing is rounded, \
            so `ROUND` returns the same as `DIRECT`.

    ### Raises:
        TypeError: If a value isn't a number, or the kinds of the values are none of the three above
        ValueError: If there aren't 3 values, or S or W is out of range

    ### Returns:
        tuple[H, S, W]
    """
    H, S, W = check_numbers(vals, 3, "H, S, W")  # Hue, Saturation, Wildcard (Value, Lightness, Intensity, etc)
    if not isinstance(output, HueOut):
        raise TypeError("Wrong output type!")

    if all(isinstance(i, int) for i in (H, S, W)):
        check_limits((S, W), ((0, 100),) * 2, ("S", "W"))
        H = wrap_hue(H)
        match output:
            case HueOut.NORMALIZED:
                return H / 360, S / 100, W / 100
            case HueOut.HALF_NORMALIZED:
                return H, S / 100, W / 100
            case _:
                return H, S, W

    if isinstance(S, float) and isinstance(W, float):
        check_limits((S, W), ((0, 1),) * 2, ("S", "W"))
        # An int H is in degrees, a float H in revolutions (0-1)
        if isinstance(H, int):
            degrees_ = wrap_hue(H)
            H = degrees_ / 360
        else:
            H = wrap_hue(H, 1)
            degrees_ = H * 360
        match output:
            case HueOut.NORMALIZED:
                return H, S, W
            case HueOut.HALF_NORMALIZED:
                return degrees_, S, W
            case _:
                return degrees_, S * 100, W * 100

    raise TypeError(f"H, S and W must be all ints, all floats, or an int H with float S and W, got {(H, S, W)}!")


def check_HCL(HCL: tuple | list, big_float: bool, depth: int) -> TupleTriplet:
    """### Checks an HCL color and returns H in radians, in range (-pi, pi], and C and L on the scale of \
        RGB in range 0-1

    ### Args:
        `HCL` (tuple | list): Hue, Chroma, Luminance. Int C and L are on the scale of RGB in range \
            0-(2^depth - 1), and so are float C and L with `big_float`. An int H is in degrees.
        `big_float` (bool): Whether float C and L are on the scale of RGB in range 0-(2^depth - 1) (and a \
            float H in degrees) rather than in range 0-1 (H too, when it's a float)
        `depth` (int): The bit depth that sets the scale of int (and big float) C and L

    ### Raises:
        TypeError: If H, C and L aren't all ints, all floats, or an int H with float C and L

    ### Returns:
        TupleTriplet: H, C, L
    """
    H, C, L = check_numbers(HCL, 3, "H, C, L")
    max_value = (2 ** depth) - 1
    if isinstance(H, int) and isinstance(C, int) and isinstance(L, int):
        C /= max_value
        L /= max_value
    elif isinstance(H, int) and isinstance(C, float) and isinstance(L, float):
        if big_float:
            C /= max_value
            L /= max_value
    elif isinstance(H, float) and isinstance(C, float) and isinstance(L, float):
        if big_float:
            C /= max_value
            L /= max_value
        else:
            H *= 360
    else:
        raise TypeError(f"H, C and L must be all ints, all floats, or an int H with float C and L, got {HCL}!")
    # C and L have no upper limit: they grow with gamma / Y0 (with the defaults and 8 bits,
    # C is up to 170 and L up to about 135)
    # The hue can be any angle (see wrap_hue). In degrees (0-360, red at 0) to radians in (-pi, pi],
    # the range of the HCL equations.
    H = wrap_hue(H)
    H = radians(H - 360 if H > 180 else H)
    return H, C, L


def add_to_triplets(triplets: list, element: int | float) -> None:
    """### Adds one of the consecutive R, G, B values passed to a function to a list of (R, G, B) triplets
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `triplets` (list): A list of lists of up to 3 integers or floats. The last one may have fewer than 3.
        `element` (int | float): An RGB element. Integer in range 0-255 or float in range 0-1
    """
    # Put the element as the first one in the first RGB triplet
    if not triplets:
        triplets.append([element])
    else:
        # Add to the triplet with less than 3 values or create a new one
        for count, lst in enumerate(triplets):
            if len(lst) != 3:
                lst.append(element)
                break
            if count == len(triplets) - 1:
            #* if not len(triplets[-1]) % 3: # Alternative
                triplets.append([element])
                break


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


def get_max_brightness(H: float, S: float, model: ColorModel) -> float:
    """### Returns the highest lightness, value, perceived brightness or intensity a hue and saturation can \
        have inside the RGB range

    In HSL and HSV every value up to 1 fits. In HSP and HSI the R, G and B values grow in proportion to \
        the brightness at a fixed hue and saturation, and the largest of them reaches 1 before the brightness does.

    ### Args:
        `H` (float): The hue in range 0-1
        `S` (float): The saturation of the model in range 0-1
        `model` (ColorModel): HSL, HSV, HSP or HSI

    ### Returns:
        float: The highest brightness in range 0-1
    """
    match model:
        case ColorModel.HSP:
            # HSP's hue and saturation are those of HSV, so the brightest color is the one with V = 1
            brightest = co.HSV_to_RGB(H, float(S), 1.0, output=RGBOut.NORMALIZED)
            return co.RGB_to_HSP(brightest, output=HueOut.NORMALIZED)[2]
        case ColorModel.HSI:
            # From HSI_to_RGB: the largest channel is I x (1 + S x (2 - Z) / (1 + Z)), and it must be at most 1
            Z = 1 - abs((H * 6) % 2 - 1)
            return (1 + Z) / (1 + Z + S * (2 - Z))
    return 1.0


def get_max_saturation(H: float, W: float, model: ColorModel) -> float:
    """### Returns the highest saturation a hue and brightness (L, V, P or I) can have inside the RGB range

    ### Args:
        `H` (float): The hue in range 0-1
        `W` (float): The lightness, value, perceived brightness or intensity in range 0-1
        `model` (ColorModel): HSL, HSV, HSP or HSI

    ### Returns:
        float: The highest saturation in range 0-1
    """
    match model:
        case ColorModel.HSP:
            # The brightest P falls as S rises, so search for the S where it reaches W
            if get_max_brightness(H, 1.0, model) >= W:
                return 1.0
            return bisect_largest(lambda saturation: get_max_brightness(H, saturation, model) >= W)
        case ColorModel.HSI:
            # The inverse of get_max_brightness: I x (1 + S x (2 - Z) / (1 + Z)) = 1, solved for S
            if W == 0:
                return 1.0
            Z = 1 - abs((H * 6) % 2 - 1)
            return min((1 / W - 1) * (1 + Z) / (2 - Z), 1.0)
    return 1.0


def apply_color_matrix(RGB: Triplet, matrix: tuple) -> TupleTriplet:
    """### Multiplies normalized R, G, B by a 3x3 matrix and clamps the result to range 0-1

    Filter Effects clamps the result of every filter primitive to the allowed range.

    ### Args:
        `RGB` (Triplet): R, G, B in range 0-1
        `matrix` (tuple): 3 rows of 3 coefficients

    ### Returns:
        TupleTriplet: The new R, G, B as floats in range 0-1

    ### References:
        - Filter Effects 1, the filter primitives overview: \
            https://www.w3.org/TR/filter-effects-1/#FilterPrimitivesOverviewIntro
    """
    return tuple(min(max(sum(coefficient * channel for coefficient, channel in zip(row, RGB)), 0.0), 1.0)
                 for row in matrix)


def get_saturate_matrix(amount: float) -> tuple:
    """### The feColorMatrix "saturate" matrix of Filter Effects Level 1

    The coefficients 0.213, 0.715 and 0.072 are luminance weights. Each row adds up to 1, so greys stay grey.

    ### Args:
        `amount` (float): 0 gives grey, 1 leaves the color as it is and values above 1 oversaturate it

    ### Returns:
        tuple: 3 rows of 3 coefficients

    ### References:
        - Filter Effects 1, feColorMatrix "saturate": \
            https://www.w3.org/TR/filter-effects-1/#attr-valuedef-type-saturate
    """
    return ((0.213 + 0.787 * amount, 0.715 - 0.715 * amount, 0.072 - 0.072 * amount),
            (0.213 - 0.213 * amount, 0.715 + 0.285 * amount, 0.072 - 0.072 * amount),
            (0.213 - 0.213 * amount, 0.715 - 0.715 * amount, 0.072 + 0.928 * amount))


def get_hue_rotate_matrix(degrees: float) -> tuple:
    """### The feColorMatrix "hueRotate" matrix of Filter Effects Level 1

    It rotates the color around the grey axis while keeping its luminance. Each row adds up to 1, so greys \
        stay grey.

    ### Args:
        `degrees` (float): The rotation angle

    ### Returns:
        tuple: 3 rows of 3 coefficients

    ### References:
        - Filter Effects 1, feColorMatrix "hueRotate": \
            https://www.w3.org/TR/filter-effects-1/#attr-valuedef-type-huerotate
    """
    cos_angle, sin_angle = cos(radians(degrees)), sin(radians(degrees))
    luminance = (0.213, 0.715, 0.072)
    cos_part = ((0.787, -0.715, -0.072), (-0.213, 0.285, -0.072), (-0.213, -0.715, 0.928))
    sin_part = ((-0.213, -0.715, 0.928), (0.143, 0.140, -0.283), (-0.787, 0.715, 0.072))
    return tuple(tuple(base + cos_angle * cos_value + sin_angle * sin_value
                       for base, cos_value, sin_value in zip(luminance, cos_row, sin_row))
                 for cos_row, sin_row in zip(cos_part, sin_part))


def get_model_converters(model: ColorModel) -> tuple:
    """### Returns the RGB-to-model and model-to-RGB converters of a hue model (HSL, HSV, HSP or HSI)

    ### Args:
        `model` (ColorModel): HSL, HSV, HSP or HSI

    ### Raises:
        ValueError: If `model` is RGB
    """
    # A function rather than a module-level table: converters imports this module, so its functions may not
    # exist yet while this module loads.
    match model:
        case ColorModel.HSL:
            return co.RGB_to_HSL, co.HSL_to_RGB
        case ColorModel.HSV:
            return co.RGB_to_HSV, co.HSV_to_RGB
        case ColorModel.HSP:
            return co.RGB_to_HSP, co.HSP_to_RGB
        case ColorModel.HSI:
            return co.RGB_to_HSI, co.HSI_to_RGB
    raise ValueError(f"{model.name} isn't a hue model!")


def make_scheme_color(
    RGB: Triplet, H: float, saturation: float, lightness: float, model: ColorModel, depth: int) -> TupleTriplet:
    """### Makes one color of a monochrome or analogous scheme, as normalized R, G, B

    ### Args:
        `RGB` (Triplet): The normalized color the scheme starts from
        `H` (float): The hue in range 0-1. Not used in RGB mode.
        `saturation, lightness` (float): In range 0-1
        `model` (ColorModel): The model the saturation and lightness belong to
        `depth` (int): The bit depth

    ### Returns:
        TupleTriplet: R, G, B as floats in range 0-1

    ### References:
        - CSS Color 4, 4.4.1: https://www.w3.org/TR/css-color-4/#powerless
    """
    if model == ColorModel.RGB:
        # Tints, tones and shades: mixing a color with a grey keeps its hue. `saturation` is how much of the
        # color is kept, and `lightness` is the lightness of the grey.
        return tuple(i * saturation + lightness * (1 - saturation) for i in RGB)
    # A grey has no hue, so it gets no saturation: with hue 0 it would turn red. CSS Color 4, 4.4.1.
    if max(RGB) == min(RGB):
        saturation = 0.0
    # HSP and HSI can describe colors brighter than R, G and B allow. Clamping R, G or B would
    # change the hue, so the brightness is lowered to the most the hue and saturation allow.
    lightness = min(lightness, get_max_brightness(H, saturation, model))
    return get_model_converters(model)[1](H, saturation, lightness, depth=depth, output=RGBOut.NORMALIZED)


def check_percent_range(value_range, name: str) -> tuple[int, int]:
    """### Checks a (lowest, highest) range of percentages and returns it

    ### Args:
        `value_range` (tuple | list): Two ints in range 0-100, the lowest first. Both ends are included.
        `name` (str): The argument's name, for the error messages

    ### Raises:
        TypeError: If the range isn't two ints
        ValueError: If a value is outside 0-100 or the lowest is above the highest
    """
    low, high = check_numbers((value_range,), 2, name)
    if not (isinstance(low, int) and isinstance(high, int)):
        raise TypeError(f"{name} must be two ints in range 0-100, got {value_range}!")
    check_limits((low, high), ((0, 100),) * 2, (f"The lowest of {name}", f"The highest of {name}"))
    if low > high:
        raise ValueError(f"{name} must be (lowest, highest), got {value_range}!")
    return low, high


def pick_random_values(rng, value_range: tuple[int, int], count: int, threshold: int) -> list[int]:
    """### Picks `count` different random values from a range, making the ones below `threshold` rarer

    The values are sampled without repeats. Then each value below `threshold` has a 7 in 10 chance \
        (`randint(0, 9) > 2`) to be replaced by an unused value from `threshold` (or the range's lowest, \
        when it's higher) to the range's highest. A range that stays below `threshold` is kept as sampled.

    ### Args:
        `rng` (random.Random): The random generator
        `value_range` (tuple[int, int]): The lowest and the highest value, both included
        `count` (int): How many values, at most the size of the range
        `threshold` (int): The values below it are made rarer

    ### Returns:
        list[int]: The values
    """
    low, high = value_range
    values = rng.sample(range(low, high + 1), count)
    for ind, val in enumerate(values):
        change_chance = rng.randint(0, 9)
        if val < threshold <= high and change_chance > 2:
            unused = [i for i in range(max(threshold, low), high + 1) if i not in values]
            if unused:
                values[ind] = rng.choice(unused)
    return values


def pick_scheme_lightness(
    start: float,
    count: int,
    step: float,
    growth: float,
    step_variation: float,
    lightness_range: tuple,
    rng) -> list[float]:
    """### Returns the lightness of `count` colors spaced around `start`, for color_utils.make_monochrome_scheme_alt

    The gaps on each side of `start` begin at `step` and grow by `growth`. With `step_variation`, each gap \
        is random, up to +/- `step_variation` from that size, but no smaller than 0.02 (or than the gap \
        itself, when it is smaller). The `count` points nearest to `start` inside `lightness_range` \
        are kept. When fewer fit, the part of each gap above 0.02 shrinks by the same factor \
        until enough fit. Only when gaps of 0.02 don't fit either do all the gaps shrink further.

    ### Args:
        `start` (float): The lightness the gaps start from, inside `lightness_range`
        `count` (int): How many colors
        `step` (float): The first gap on each side
        `growth` (float): Each further gap is `growth` times the one before it
        `step_variation` (float): The random change of each gap, 0 for none
        `lightness_range` (tuple): The lowest and the highest lightness
        `rng` (random.Random): The generator of the random gaps

    ### Returns:
        list[float]: The lightness of each color, going up from `start`, then from the bottom of the range up
    """
    # The smallest random gap (or the gap itself, when it is smaller),
    # unless the range is too narrow to hold the colors with gaps this large
    minimum_gap = 0.02
    low, high = lightness_range
    gaps, distances = {}, {}
    for side in (1, -1):
        gaps[side] = []
        for number in range(1, count + 1):
            # Gap k on each side is step * growth ** (k - 1)
            gap = step * growth ** (number - 1)
            if step_variation:
                smallest = max(gap - step_variation, min(minimum_gap, gap))
                gap = rng.uniform(smallest, gap + step_variation)
            gaps[side].append(gap)
        if step_variation:
            distances[side] = [sum(gaps[side][:number]) for number in range(1, count + 1)]
        else:
            # Without variation the distances are exact multiples of the step (a geometric series with growth)
            distances[side] = [step * (number if growth == 1 else (growth ** number - 1) / (growth - 1))
                               for number in range(1, count + 1)]

    # The tolerance keeps a lightness that lands on an end of the range by float error
    tolerance = 1e-9
    room = {1: high - start + tolerance, -1: start - low + tolerance}

    def get_fitting_lightness(scale: float = 1.0, floor_scale: float = 1.0) -> list[float]:
        """### The lightness of the points inside the range when the part of every gap above its floor \
            is multiplied by `scale`, and the floor by `floor_scale`

        ### Args:
            `scale` (float, optional): The factor of the part of each gap above its floor. Defaults to 1.
            `floor_scale` (float, optional): The factor of each gap's floor. Defaults to 1.
        """
        lightness = []
        for side in (1, -1):
            if scale == 1 and floor_scale == 1:
                side_distances = distances[side]
            else:
                total, side_distances = 0.0, []
                for gap in gaps[side]:
                    floor_ = min(minimum_gap, gap)
                    total += floor_ * floor_scale + (gap - floor_) * scale
                    side_distances.append(total)
            lightness += [start + side * distance for distance in side_distances if distance <= room[side]]
        return lightness

    lightness = get_fitting_lightness()
    if len(lightness) < count:
        if len(get_fitting_lightness(scale=0.0)) >= count:
            scale = bisect_largest(lambda value: len(get_fitting_lightness(scale=value)) >= count)
            lightness = get_fitting_lightness(scale=scale)
        else:
            floor_scale = bisect_largest(lambda value: len(get_fitting_lightness(scale=0.0, floor_scale=value)) >= count)
            lightness = get_fitting_lightness(scale=0.0, floor_scale=floor_scale)
    nearest = sorted(lightness, key=lambda value: (abs(value - start), value))[:count]
    return sorted(nearest, key=lambda value: (value < start, value))


def check_percent(value: int | float) -> float:
    """### Checks a percentage (an alpha, a mix weight, etc.) and returns it as a float in range 0-1

    ### Args:
        `value` (int | float): An int in range 0-100 or a float in range 0-1

    ### Raises:
        TypeError: If the value isn't an int or a float
        ValueError: If the value is NaN, infinite or out of range

    ### Returns:
        float: The value in range 0-1
    """
    value, = check_numbers((value,), 1, "A percentage")
    if isinstance(value, int):
        check_limits((value,), ((0, 100),), ("The percentage",))
        return value / 100
    check_limits((value,), ((0, 1),), ("The percentage (use an int for range 0-100)",))
    return value


def check_XYZ(XYZ, normalized: bool = False, big_float: bool = True) -> TupleTriplet:
    """### Checks XYZ values for errors and returns the requested type

    #### Y is 100 (or 1) at the white. It can go above it, for colors brighter than white \
        (e.g. HDR). X and Z depend on the illuminant and the color space, (e.g. the white of \
        illuminant A has X = 109.85 and D75 has Z = 122.61 (CIE 015:2018, Table 9.1)). \
        None of the three has a limit. Negative values are colors outside the spectral locus, which RGB \
        spaces with imaginary primaries (ACES2065-1, ProPhoto RGB, ...), Oklab and L*a*b* values can give. \
        They raise while `settings.allow_imaginary_colors` is False.

    ### Args:
        `XYZ` (tuple | list): X, Y, Z as 3 values or a tuple/list containing 1 tuple/list with the same, \
            all ints (on the 0-100 scale) or all floats
        `normalized` (bool, optional): Whether to return the result on the 0-1 scale rather than the default 0-100
        `big_float` (bool, optional): Whether the input XYZ values are floats on the 0-100 scale

    ### Raises:
        TypeError: If a value isn't a number, or ints and floats are mixed
        ValueError: If there aren't 3 values, a value is NaN or infinite, or a value is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        tuple: X, Y, Z as floats

    ### References:
        - CIE 015:2018, Table 9.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    X, Y, Z = check_numbers(XYZ, 3, "X, Y, Z")
    if not settings.allow_imaginary_colors:
        check_limits((X, Y, Z), ((0, inf),) * 3, ("X", "Y", "Z"))
    if all(isinstance(i, int) for i in (X, Y, Z)) or (all(isinstance(i, float) for i in (X, Y, Z)) and big_float):
        scale = 100
    elif all(isinstance(i, float) for i in (X, Y, Z)):
        scale = 1
    else:
        raise TypeError(f"X, Y and Z must be all ints or all floats, got {(X, Y, Z)}!")

    if normalized:
        return X / scale, Y / scale, Z / scale
    factor = 100 / scale
    return X * factor, Y * factor, Z * factor


def check_Lab(LAB) -> TupleTriplet:
    """### Checks CIE L*a*b* values for errors and returns them as floats

    L* is 100 at the white and can go above it for colors brighter than the white (Y above 1), and below 0 \
        only for imaginary colors (Y below 0). a* and b* have no fixed range in CIELAB (CIE 015:2018, 8.2.1). \
        Lab has no normalized form, so ints and floats are on the same scale and can be mixed.

    ### Args:
        `LAB` (tuple | list): L*, a*, b* as 3 values or a tuple/list containing 1 tuple/list with the same

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet: L*, a*, b* as floats

    ### References:
        - CIE 015:2018, 8.2.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    L, A, B = check_numbers(LAB, 3, "L*, a*, b*")
    if not settings.allow_imaginary_colors:
        check_limits((L,), ((0, inf),), ("L*",))
    return float(L), float(A), float(B)


def get_UCS_chromaticity(X: float, Y: float, Z: float) -> tuple[float, float]:
    """### Returns the CIE 1976 UCS chromaticity u', v' of X, Y, Z (CIE 015:2018, 8.1)

    Black has no chromaticity and gives (0, 0): CIELUV multiplies it by L*, which is 0 there.

    ### References:
        - CIE 015:2018, 8.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    # u' = 4X / (X + 15Y + 3Z) and v' = 9Y / (X + 15Y + 3Z)
    denominator = X + 15 * Y + 3 * Z
    if denominator == 0:
        return 0.0, 0.0
    return 4 * X / denominator, 9 * Y / denominator


def check_Yxy(Yxy, big_float: bool = True) -> TupleTriplet:
    """### Checks Yxy values for errors and returns them with Y on the 0-1 scale

    ### Args:
        `Yxy` (tuple | list): Y as an int or a float on the 0-100 scale or a float on the 0-1 scale (100 or 1 \
            at the white, and higher for colors brighter than it), and x, y as chromaticity coordinates in \
            range 0-1, or a tuple/list containing 1 tuple/list with the same. Imaginary colors can have Y below \
            0, x and y outside 0-1, and x + y above 1.
        `big_float` (bool, optional): Whether a float Y is on the 0-100 scale (an int Y always is). Defaults to True.

    ### Raises:
        TypeError: If a value isn't an int or a float
        ValueError: If there aren't 3 values, y = 0 for a color that isn't black (it would divide by 0), or, \
            while `settings.allow_imaginary_colors` is False, Y is negative, x or y is outside 0-1, or x + y > 1

    ### Returns:
        TupleTriplet: Y, x, y as floats, Y on the 0-1 scale
    """
    Y, x, y = check_numbers(Yxy, 3, "Y, x, y")
    if isinstance(Y, int) or big_float:
        Y /= 100
    if not settings.allow_imaginary_colors and not (0 <= Y and 0 <= x <= 1 and 0 <= y <= 1 and x + y <= 1):
        raise ValueError("Y must be 0 or more, x and y in range 0-1 with x + y <= 1 (imaginary colors are "
                         "off in settings.allow_imaginary_colors)")
    if y == 0 and Y != 0:
        raise ValueError("y can only be 0 for black (Y = 0)")

    return Y, x, y


def check_YCbCr_standard(standard: YCbCrStandard) -> tuple[float, float]:
    """### Returns the luma weights (Kr, Kb) of a Y'CbCr standard from constants.YCBCR_WEIGHTS

    ### Args:
        `standard` (YCbCrStandard): The standard

    ### Raises:
        TypeError: If the standard isn't a YCbCrStandard member
    """
    if not isinstance(standard, YCbCrStandard):
        raise TypeError(f"Standard must be a YCbCrStandard member, one of: {[i.name for i in YCbCrStandard]}")
    return YCBCR_WEIGHTS[standard]


@cache
def get_YCbCr_integer_weights(standard: YCbCrStandard) -> tuple[int, int, int]:
    """### Returns the luma weights of a Y'CbCr standard as integers kr, kb over a common denominator

    The weights are read as the decimals the standards print (0.2126 = 1063/5000), not as binary floats.

    ### Args:
        `standard` (YCbCrStandard): The standard

    ### Raises:
        TypeError: If the standard isn't a YCbCrStandard member

    ### Returns:
        tuple[int, int, int]: kr, kb and the denominator, with Kr = kr / denominator and Kb = kb / denominator
    """
    Kr, Kb = (Fraction(repr(k)) for k in check_YCbCr_standard(standard))
    denom = lcm(Kr.denominator, Kb.denominator)
    return Kr.numerator * (denom // Kr.denominator), Kb.numerator * (denom // Kb.denominator), denom


def check_YCbCr(YCbCr, depth: int = 8, legal: bool = True) -> TupleTriplet:
    """### Checks Y'CbCr values for errors and returns them as the normalized signals E'Y, E'CB, E'CR

    ### Args:
        `YCbCr` (tuple | list): Y', Cb, Cr either as int code values of `depth` bits (legal range: Y' in range \
            16-235 and Cb, Cr in range 16-240 at 8 bits; full range: 0-255), or as floats E'Y in range 0-1 and \
            E'CB, E'CR in range -0.5 to 0.5, or a tuple/list containing 1 tuple/list with the same
        `depth` (int, optional): The bit depth of int code values. Defaults to 8.
        `legal` (bool, optional): Whether int code values are legal (narrow) range or full range. Defaults to True.

    ### Raises:
        TypeError: If the values aren't all ints or all floats
        ValueError: If there aren't 3 values or a value is out of range

    ### Returns:
        TupleTriplet: E'Y in range 0-1, E'CB and E'CR in range -0.5 to 0.5 (code values in the foot- and headroom \
            give values slightly outside these ranges)
    """
    depth = check_depth(depth)
    Y, Cb, Cr = check_numbers(YCbCr, 3, "Y', Cb, Cr")
    if all(isinstance(i, int) for i in (Y, Cb, Cr)):
        max_value = (2 ** depth) - 1
        if not all(0 <= i <= max_value for i in (Y, Cb, Cr)):
            raise ValueError(f"Int Y'CbCr values are {depth}-bit code values in range 0-{max_value}")
        # Undo the quantization of ITU-T H.273 8.3 (legal range: eq. 30 to 32, full range: eq. 36 to 38)
        if legal:
            scale = 2 ** (depth - 8)
            return (Y / scale - 16) / 219, (Cb / scale - 128) / 224, (Cr / scale - 128) / 224
        mid = 2 ** (depth - 1)
        return Y / max_value, (Cb - mid) / max_value, (Cr - mid) / max_value
    if all(isinstance(i, float) for i in (Y, Cb, Cr)):
        if not (0 <= Y <= 1 and -0.5 <= Cb <= 0.5 and -0.5 <= Cr <= 0.5):
            raise ValueError("Float Y'CbCr values must be E'Y in range 0-1 and E'CB, E'CR in range -0.5 to 0.5")
        return Y, Cb, Cr
    raise TypeError("All Y'CbCr values must be the same type: int (code values) or float (normalized)")


def check_colorimetry(
    *,
    illuminant: Illuminant | None = None,
    observer: Observer | None = None,
    color_space: ColorSpace | None = None,
    adaptation: Adaptation | None = None) -> tuple:
    """### Checks that the arguments are members of their enums, and that the illuminant has values \
        for the observer

    ### Args:
        `illuminant` (Illuminant): The illuminant
        `observer` (Observer): The observer
        `color_space` (ColorSpace): The color space
        `adaptation` (Adaptation): The adaptation method

    ### All arguments default to None so the function can be used for any combination of them

    ### Raises:
        TypeError: If an argument isn't a member of its enum
        ValueError: If the illuminant has no values for the observer

    ### Returns:
        tuple: Always 5 values: (illuminant, observer, color_space, adaptation, rgb_illum), where rgb_illum is \
            the illuminant of the chosen color_space. With the 10° observer, ICC_D50 and CSS_D50 become D50, \
            and CSS_D65 becomes D65. Arguments that weren't given (and rgb_illum without a color_space) are None.
    """
    if illuminant is not None and not isinstance(illuminant, Illuminant):
        raise TypeError(f"Illuminant must be an Illuminant member, one of: {[i.name for i in Illuminant]}")
    if observer is not None and not isinstance(observer, Observer):
        raise TypeError(f"Observer must be an Observer member, one of: {[i.name for i in Observer]}")
    if adaptation is not None and not isinstance(adaptation, Adaptation):
        raise TypeError(f"Adaptation must be an Adaptation member, one of: {[i.name for i in Adaptation]}")
    if color_space is not None and not isinstance(color_space, ColorSpace):
        raise TypeError("Color space must be a ColorSpace member!")

    if illuminant is not None:
        # ICC_D50, CSS_D50 and CSS_D65 are D50 and D65 rounded for the 2° observer. For 10°,
        # use the 10° values of D50 and D65.
        if observer is Observer.DEG_10 and illuminant in (Illuminant.ICC_D50, Illuminant.CSS_D50):
            illuminant = Illuminant.D50
        if observer is Observer.DEG_10 and illuminant is Illuminant.CSS_D65:
            illuminant = Illuminant.D65
        # Not every illuminant has values for the 10° observer. Without an observer, any illuminant
        # passes (the 2° table has them all).
        if illuminant not in ILLUMINANTS[observer or Observer.DEG_2]:
            raise ValueError(f"Illuminant {illuminant.name} has no {observer.value}° values! "
                             f"Please choose from:\n{[i.name for i in ILLUMINANTS[observer]]}")

    rgb_illum = None if color_space is None else CS[color_space]["illuminant"]
    return illuminant, observer, color_space, adaptation, rgb_illum


def return_RGB(
    RGB: Triplet, output: RGBOut, depth: int = 8, clamp: bool = True, normalized_input: bool = False) -> HexOrTuple:
    """### Returns R, G, B values in the output format `output` asks for
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `RGB` (Triplet): The input color
        `output` (RGBOut): The output format, see `RGBOut`
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `clamp` (bool, optional): Clamps the values in valid range. Ex. -1 to 0, 262 to 255 for range 0-255. Defaults to True.
        `normalized_input` (bool): Whether the R, G, B values are in range 0-1 or the default range 0-255

    ### Raises:
        ValueError: If `output` is hex/hexp and a value is outside the depth's range (only possible without `clamp`)

    ### Returns:
        HexOrTuple: A hex string, or a tuple (R, G, B): ints for `ROUND`, Python floats for the others
    """
    depth = check_depth(depth)

    max_value = (2 ** depth) - 1   # The largest code value per channel for the given bit depth
    R, G, B = RGB
    # Int code values stay ints, since floats hold every int only up to 53 bits. The other values become
    # Python floats, numpy floats (from the matrix functions) included
    if normalized_input or not (isinstance(R, int) and isinstance(G, int) and isinstance(B, int)):
        R, G, B = float(R), float(G), float(B)

    # Clamp the values to a valid range.
    if clamp:
        top = 1.0 if normalized_input else max_value
        R, G, B = (max(min(i, top), 0.0) for i in (R, G, B))

    # Return desired output type based on input
    match output:
        case RGBOut.HEX | RGBOut.HEXP:
            # Hex digits hold whole numbers, so normalized and DIRECT (float 0-255) values are rounded
            scale = max_value if normalized_input else 1
            R, G, B = (round_half_up(i * scale) for i in (R, G, B))
            # Hex digits can't hold values outside the depth's range
            if not all(0 <= i <= max_value for i in (R, G, B)):
                raise ValueError(f"{R, G, B} is outside the {depth}-bit range 0-{max_value} and can't be written as hex!")

            # Return new color in hex color format
            pound_sign = output == RGBOut.HEXP
            return format_Hex((R, G, B), depth=depth, pound=pound_sign)
        case RGBOut.ROUND:
            scale = max_value if normalized_input else 1
            return tuple(round_half_up(i * scale) for i in (R, G, B))
        case RGBOut.NORMALIZED:
            return (R, G, B) if normalized_input else (R / max_value, G / max_value, B / max_value)
        case RGBOut.DIRECT:
            return (R * max_value, G * max_value, B * max_value) if normalized_input else (float(R), float(G), float(B))
        case _:
            raise TypeError("Wrong output type!")


def apply_gamut(RGB: Triplet, gamut: Gamut, output: RGBOut, depth: int = 8) -> TupleTriplet:
    """### Applies a `Gamut` member to normalized R, G, B values before `return_RGB` (with `clamp=False`)

    ### Args:
        `RGB` (Triplet): R, G, B on the 0-1 scale, possibly outside it
        `gamut` (Gamut): `CLIP` clips each value to 0-1, `KEEP` keeps them. `MAP` clips like \
            `CLIP`, for values `map_gamut` has mapped.
        `output` (RGBOut): The output format the values go to
        `depth` (int | float): The bit depth of the output. Defaults to 8-bit (range 0-255).

    With `KEEP` and a `HEX`, `HEXP` or `ROUND` output, a value that rounds to a code inside the range is \
        clipped instead of raising: a D65 white comes out of the sRGB matrix with G = 1.0000097, which is \
        255.0025 at 8 bits and rounds to 255.

    ### Raises:
        TypeError: If `gamut` isn't a Gamut member
        ValueError: With `KEEP`, if `output` is `HEX`, `HEXP` or `ROUND` and a value rounds to a code outside \
            0-(2^depth - 1)

    ### Returns:
        TupleTriplet: R, G, B as Python floats
    """
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    RGB = tuple(float(i) for i in RGB)
    # MAP: map_gamut has already mapped the values, so this only removes float noise at 0 and 1
    if gamut in (Gamut.CLIP, Gamut.MAP):
        return tuple(min(max(i, 0.0), 1.0) for i in RGB)
    if output in (RGBOut.HEX, RGBOut.HEXP, RGBOut.ROUND):
        max_value = (2 ** check_depth(depth)) - 1
        # Halves round up, so -0.5 rounds to 0 and max_value + 0.5 to max_value + 1
        if not all(-0.5 <= i * max_value < max_value + 0.5 for i in RGB):
            raise ValueError(f"{RGB} is outside the RGB range 0-1, so it can't be given as {output.name}. "
                             "Use Gamut.CLIP, or the NORMALIZED or DIRECT output.")
        return tuple(min(max(i, 0.0), 1.0) for i in RGB)
    return RGB


class RGBGamut:
    """### The gamut of an RGB color space, as `Gamut.CLIP` sees it, and the OkLCh conversions the gamut \
        mapping works in

    Get one with `get_RGB_gamut`, which keeps them, so the matrices and the EdgeSeeker table are built once.

    ### Args:
        `color_space` (ColorSpace): The color space
        `adaptation` (Adaptation): The adaptation method from the white of `color_space` to Oklab's white
        `options` (tuple): The options of the color space's transfer function, as (name, value) pairs

    ### References:
        - CSS Color 4, 14.1.1, clipping: https://www.w3.org/TR/css-color-4/#GM-clip
        - CSS Color 4, 14.2: https://www.w3.org/TR/css-color-4/#css-gamut-mapping
    """

    def __init__(self, color_space: ColorSpace, adaptation: Adaptation, options: tuple) -> None:
        self.color_space = color_space
        self.transfer = CS[color_space]["transfer function"]
        self.options = dict(options)
        # Oklab's white is CSS_D65, so the white of the space becomes L = 1, a = b = 0. RGB values
        # define 2° colorimetry, whatever the observer of the XYZ values they came from.
        self.to_xyz = xh.get_working_space_matrix(color_space, Illuminant.CSS_D65, Observer.DEG_2, adaptation, to_xyz=True)
        self.from_xyz = xh.get_working_space_matrix(
            color_space, Illuminant.CSS_D65, Observer.DEG_2, adaptation, to_xyz=False)
        self.lowest = CS[color_space].get("linear minimum", 0.0)
        # The gamut is a cube in linear light, from encoded 0 to encoded 1. Log curves decode 0 a
        # little below the lowest linear value, so the cube starts at the higher of the two.
        self.cube = (max(self.lowest, self.decode((0.0, 0.0, 0.0))[0]), self.decode((1.0, 1.0, 1.0))[0])
        # The white is the space's brightest gray. It's L = 1 for display spaces, and more for the
        # scene-referred ones, where CSS's L >= 1 would lose the highlights.
        self.white_lightness = self.to_Oklab(self.decode((1.0, 1.0, 1.0)))[0]

    def encode(self, linear: Triplet) -> TupleTriplet:
        """Encodes linear values with the transfer function of the color space"""
        return tuple(self.transfer(linear, output=RGBOut.NORMALIZED, **self.options))

    def decode(self, encoded: Triplet) -> TupleTriplet:
        """Decodes encoded values with the transfer function of the color space"""
        return tuple(float(i) for i in self.transfer(encoded, decode=True, **self.options))

    def to_Oklab(self, linear: Triplet) -> TupleTriplet:
        """Converts linear values to Oklab L, a, b"""
        XYZ = [row[0] * linear[0] + row[1] * linear[1] + row[2] * linear[2] for row in self.to_xyz]
        # The cube roots keep the sign, as in XYZ_to_Oklab
        LMS = [row[0] * XYZ[0] + row[1] * XYZ[1] + row[2] * XYZ[2] for row in OKLAB_MATRICES["XYZ to LMS"]]
        LMS = [copysign(abs(i) ** (1 / 3), i) for i in LMS]
        return tuple(float(row[0] * LMS[0] + row[1] * LMS[1] + row[2] * LMS[2])
                     for row in OKLAB_MATRICES["LMS to Lab"])

    def to_OkLCh(self, linear: Triplet) -> TupleTriplet:
        """Converts linear values to OkLCh L, C, h, with the hue in radians"""
        L, A, B = self.to_Oklab(linear)
        return L, sqrt(A ** 2 + B ** 2), atan2(B, A)

    def to_linear(self, oklch: Triplet) -> TupleTriplet:
        """Converts OkLCh L, C, h, with the hue in radians, to linear values"""
        # a = C * cos(h) and b = C * sin(h), then the inverse of to_Oklab
        L, C, H = oklch
        LMS = [row[0] * L + row[1] * C * cos(H) + row[2] * C * sin(H) for row in OKLAB_MATRICES["Lab to LMS"]]
        LMS = [i ** 3 for i in LMS]
        XYZ = [row[0] * LMS[0] + row[1] * LMS[1] + row[2] * LMS[2] for row in OKLAB_MATRICES["LMS to XYZ"]]
        return tuple(float(row[0] * XYZ[0] + row[1] * XYZ[1] + row[2] * XYZ[2]) for row in self.from_xyz)

    def is_in_gamut(self, linear: Triplet) -> bool:
        """Whether linear values are inside the gamut"""
        # As Gamut.CLIP sees it: linear values from the lowest one up, encoded inside 0-1. The tolerance lets
        # the float noise of the matrices through: R = 1.0000000000000004 is in the gamut. Below the lowest
        # value it's checked in linear light, since a power curve turns 4e-17 below 0 into 5e-7 below 0.
        if not all(i >= self.lowest - 1e-12 for i in linear):
            return False
        return all(-1e-12 <= i <= 1 + 1e-12 for i in self.encode(tuple(max(i, self.lowest) for i in linear)))

    def clip(self, linear: Triplet) -> TupleTriplet:
        """Clips linear values as `Gamut.CLIP` does and returns them encoded"""
        # Gamut.CLIP's steps: linear values raised to the lowest one, then encoded values clipped to 0-1
        encoded = self.encode(tuple(max(i, self.lowest) for i in linear))
        return tuple(min(max(i, 0.0), 1.0) for i in encoded)

    def get_delta(self, encoded: Triplet, oklch: Triplet) -> float:
        """Returns the deltaEOK between encoded values and an OkLCh color with the hue in radians"""
        # deltaEOK: the Euclidean distance in Oklab
        L, C, H = oklch
        return dist(self.to_Oklab(self.decode(encoded)), (L, C * cos(H), C * sin(H)))

    def find_edge_chroma(self, L: float, H: float) -> float:
        """Finds the largest chroma inside the gamut at an OkLCh lightness and hue (in radians), exactly. \
            Near some hues, a few chromas below it are outside the gamut.

        ### References:
            - Ottosson, "sRGB gamut clipping", 2021, the gamut edges as cubic polynomials: \
                https://bottosson.github.io/posts/gamutclipping/
        """
        # At a fixed L and h, LMS = L * column 0 + C * (cos(h) * column 1 + sin(h) * column 2) of "Lab to LMS".
        # The cubes of LMS go through a 3x3 matrix to linear RGB, so each linear value is a cubic in C. The
        # chroma leaves or enters the gamut where one of them crosses the low or the high end of the cube.
        starts = [row[0] * L for row in OKLAB_MATRICES["Lab to LMS"]]
        steps = [row[1] * cos(H) + row[2] * sin(H) for row in OKLAB_MATRICES["Lab to LMS"]]
        # (start + step * C) ** 3, as the coefficients of C^3, C^2, C and 1
        cubes = array([(step ** 3, 3 * start * step ** 2, 3 * start ** 2 * step, start ** 3)
                       for start, step in zip(starts, steps)])
        lms_to_linear = array(self.from_xyz) @ array(OKLAB_MATRICES["LMS to XYZ"])
        crossings = {0.0}
        for row in lms_to_linear:
            polynomial = row @ cubes
            for end in self.cube:
                for root in roots(polynomial - (0.0, 0.0, 0.0, end)):
                    if abs(root.imag) < 1e-9 and root.real > 0:
                        crossings.add(float(root.real))
        crossings = sorted(crossings)
        # The edge is the end of the last stretch between two crossings that's inside the gamut
        for low, high in reversed(list(zip(crossings, crossings[1:]))):
            if self.is_in_gamut(self.to_linear((L, (low + high) / 2, H))):
                return high
        return 0.0

    @cached_property
    def get_edge_seeker_lut(self) -> tuple[tuple, tuple]:
        """The EdgeSeeker lookup table, built on first use: the cusps (the most colorful color of each hue) as \
            (lightness, chroma, hue, curvature), sorted by hue from 0° to 360°, and a tuple of their hues alone. \
            Raises a ValueError for a color space it can't be built for.

        ### References:
            - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
        """
        # CSS Color 4, 14.2.4: the cusps are HSL (h, 100%, 50%) and the curve points
        # HSL (h, 100%, 75%), for 400 hues in each 60° region, both ends included. HSL gives encoded
        # values of the space, which are kept inside the cube, since log curves decode 0 below it.
        cusps, curve = [], []
        try:
            for region in range(6):
                region_cusps, region_curve = [], []
                for step in range(400):
                    hue = region * 60 + step * 60 / 399
                    for lightness, colors in ((0.5, region_cusps), (0.75, region_curve)):
                        encoded = hue_kernels.HSL_to_RGB(hue % 360 / 360, 1.0, lightness)
                        linear = tuple(min(max(i, self.cube[0]), self.cube[1]) for i in self.decode(encoded))
                        L, C, H = self.to_OkLCh(linear)
                        # The table's hues are in degrees
                        colors.append((L, C, (H * 180 / pi) % 360))
                # The last color of a region is the first of the next one
                cusps += remove_hue_folds(region_cusps)[:-1]
                curve += remove_hue_folds(region_curve)[:-1]
        except ValueError as error:
            raise ValueError(f"GamutMapping.EDGE_SEEKER can't map into {self.color_space.name}: its primaries are "
                             "too far outside the real colors. Use BINARY_SEARCH or RAY_TRACE.") from error
        cusps, curve = complete_hue_circle(cusps), complete_hue_circle(curve)

        curve_hues = [curve_point[2] for curve_point in curve]
        lut = []
        for cusp in cusps:
            # The curve point at the cusp's hue, between the two curve points around it
            index = bisect_left(curve_hues, cusp[2])
            curve_point = interpolate_by_hue(curve[max(index - 1, 0)], curve[index], cusp[2])
            lut.append((*cusp, find_curvature(cusp, curve_point, self.white_lightness)))

        # The edge needs every cusp between black and white, and arcs less curved than a half circle
        if not all(0 < L < self.white_lightness and abs(curvature) < 1 for L, _, _, curvature in lut):
            raise ValueError(f"GamutMapping.EDGE_SEEKER can't map into {self.color_space.name}: its primaries are "
                             "too far outside the real colors. Use BINARY_SEARCH or RAY_TRACE.")
        return tuple(lut), tuple(cusp[2] for cusp in lut)


def get_RGB_gamut(color_space: ColorSpace, adaptation: Adaptation, options: tuple = ()) -> RGBGamut:
    """### Returns the `RGBGamut` of a color space. Each one is built on first use and kept, once for each \
        `settings.matrix_source`, since the gamut is built from the matrices.

    ### Args:
        `color_space` (ColorSpace): The color space
        `adaptation` (Adaptation): The adaptation method from the white of `color_space` to Oklab's white
        `options` (tuple): The options of the color space's transfer function, as sorted (name, value) pairs

    ### Returns:
        RGBGamut: The gamut
    """
    return _get_RGB_gamut(color_space, adaptation, options, settings.matrix_source)


@cache
def _get_RGB_gamut(
    color_space: ColorSpace,
    adaptation: Adaptation,
    options: tuple,
    matrix_source: MatrixSource) -> RGBGamut:  # pylint: disable=unused-argument
    """Builds the gamut for `get_RGB_gamut`. `matrix_source` is only part of the cache key: \
        `RGBGamut` reads the same setting through `get_working_space_matrix`. The matrix source is \
        used so that the cache stores one gamut for each matrix source"""
    return RGBGamut(color_space, adaptation, options)


def interpolate_by_hue(color1: tuple, color2: tuple, target_hue: float) -> tuple:
    """### Interpolates the lightness and chroma of two OkLCh colors at a hue between theirs

    #### The `target_hue` between the two colors' hues sets the interpolation factor used to \
        calculate the lightness and chroma that go along with it.

    ### Args:
        `color1` (tuple): The (lightness, chroma, hue) of one color
        `color2` (tuple): The (lightness, chroma, hue) of the other color
        `target_hue` (float): The hue of the result, in degrees. A hue outside the two colors' \
            hues gives the nearer color's lightness and chroma.

    ### Returns:
        tuple: (lightness, chroma, `target_hue`)

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    # The fraction of the way from color1's hue to color2's hue, kept inside 0-1. It's 0 for equal hues.
    factor = 0.0 if color2[2] == color1[2] else min(max((target_hue - color1[2]) / (color2[2] - color1[2]), 0.0), 1.0)
    return color1[0] + factor * (color2[0] - color1[0]), color1[1] + factor * (color2[1] - color1[1]), target_hue


def remove_hue_folds(colors: list[tuple]) -> list[tuple]:
    """### Removes the hue folds from OkLCh colors taken in order of growing HSL hue

    Growing HSL hues don't always give growing OkLCh hues: the edge of the gamut can fold back on itself. \
        The overshoot before a fold is removed, and the colors go on from the end of the backward run.

    ### Args:
        `colors` (list[tuple]): The colors, one (lightness, chroma, hue) tuple each, with the hues in degrees

    ### Raises:
        ValueError: If a fold has no color before it, as with primaries far outside the real colors

    ### Returns:
        list[tuple]: The colors without the folds, in the same form

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    def is_forward(start: float, end: float) -> bool:
        # A step forward is half a turn or less, counted up from start
        return (end - start) % 360 <= 180

    kept = [colors[0]]
    index = 1
    while index < len(colors):
        if is_forward(colors[index - 1][2], colors[index][2]):
            kept.append(colors[index])
            index += 1
            continue
        # The end of the backward run, where the colors go on
        end = index
        while end < len(colors) - 1 and not is_forward(colors[end][2], colors[end + 1][2]):
            end += 1
        resume = colors[end]
        # The first kept color past the hue where the colors go on. A bridge just before that hue joins
        # the kept colors to it.
        first = next((i for i, color in enumerate(kept) if not is_forward(color[2], resume[2])), 0)
        if first < 1:
            raise ValueError("A hue fold has no color before it!")
        bridge = interpolate_by_hue(kept[first - 1], kept[first], resume[2] - 0.0001)
        del kept[first:]
        # With some color counts a kept color is already within 0.0001° of resume, and the bridge isn't needed
        if is_forward(kept[-1][2], bridge[2]) and bridge[2] != kept[-1][2]:
            kept.append(bridge)
        kept.append(resume)
        index = end + 1
    return kept


def complete_hue_circle(colors: list[tuple]) -> list[tuple]:
    """### Sorts OkLCh colors by hue and adds colors at 0° and 360°

    ### Args:
        `colors` (list[tuple]): The colors, one (lightness, chroma, hue) tuple each, with the hues in degrees

    ### Returns:
        list[tuple]: The sorted colors, in the same form, from 0° to 360°

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    colors = sorted(colors, key=lambda color: color[2])
    # The color at 360° is interpolated between the last color and the first one, a turn later
    last, first = colors[-1], colors[0]
    end = interpolate_by_hue(last, (first[0], first[1], first[2] + 360), 360.0)
    return [(end[0], end[1], 0.0), *colors, end]


def find_curvature(cusp: tuple, curve_point: tuple, white_lightness: float) -> float:
    """### Finds the curvature of the edge of the gamut between white and the cusp of a hue

    ### Args:
        `cusp` (tuple): The (lightness, chroma) of the most colorful color of the hue
        `curve_point` (tuple): The (lightness, chroma) of a lighter color on the edge, at the same hue
        `white_lightness` (float): The Oklab lightness of the space's white

    ### Returns:
        float: The signed curvature. A section it can't describe gives infinity.

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    if cusp[1] <= 0 or not curve_point[0] < white_lightness or cusp[0] >= white_lightness:
        return inf
    # The section is normalized into a unit square, where (0, 0) is white and (1, 1) the cusp.
    # The curvature is that of the circle through those two points and the normalized curve point.
    # x = the curve point's normalized position, y = its normalized chroma
    x =(white_lightness - curve_point[0]) / (white_lightness - cusp[0])
    y = curve_point[1] / cusp[1]
    if x == y:
        return 0.0
    if y == 0:
        return inf
    # The slopes and the midpoints of the perpendicular bisectors from (0, 0) to (x, y) and to (1, 1).
    # The center of the circle is where they cross.
    slope1, slope2 = -1 / (y / x), -1.0
    mid1, mid2 = (x / 2, y / 2), (0.5, 0.5)
    center_x = (slope1 * mid1[0] - slope2 * mid2[0] + mid2[1] - mid1[1]) / (slope1 - slope2)
    center_y = slope1 * (center_x - mid1[0]) + mid1[1]
    curvature = 1 / sqrt(center_x ** 2 + center_y ** 2)
    return -curvature if center_x < center_y else curvature


def find_arc_chroma(position: float, curvature: float) -> float:
    """### Finds the normalized chroma on the upper edge of the gamut, between white and the cusp

    ### Args:
        `position` (float): The normalized position along the lightness: 0 at white, 1 at the cusp
        `curvature` (float): The curvature of the edge, between -1 and 1

    ### Returns:
        float: The normalized chroma: 0 at white, 1 at the cusp

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    # The edge is an arc of the circle through (0, 0) (white) and (1, 1) (the cusp) with this curvature.
    # The circle's equation, multiplied by the curvature, becomes a quadratic in the chroma:
    #     curvature * chroma^2 + linear_coefficient * chroma - constant_term = 0
    # That avoids the far center of a nearly straight arc, where the curvature is near 0.
    # CSS's names: t=center_term, b=linear_coefficient, d=constant_term, disc=discriminant.
    # center_term: sqrt(2 - curvature^2), the curvature times twice the center's offset from the
    # midpoint of the chord, on each axis
    center_term = sqrt(2 - curvature ** 2)
    linear_coefficient = center_term - curvature
    constant_term = position * (center_term + curvature * (1 - position))
    discriminant = max(0.0, linear_coefficient ** 2 + 4 * curvature * constant_term)
    # The root of the quadratic in the form that stays exact for a curvature of 0, where the usual
    # (-b + sqrt(disc)) / (2 * curvature) divides by 0
    return 2 * constant_term / (linear_coefficient + sqrt(discriminant))


def find_max_chroma(lut: tuple[tuple, tuple], L: float, hue: float, white_lightness: float) -> float:
    """### Finds the largest chroma inside the gamut at an OkLCh lightness and hue, from an EdgeSeeker table

    ### Args:
        `lut` (tuple[tuple, tuple]): The table and its hues, from `RGBGamut.get_edge_seeker_lut`
        `L` (float): The OkLCh lightness
        `hue` (float): The OkLCh hue in degrees
        `white_lightness` (float): The Oklab lightness of the space's white

    ### Returns:
        float: The chroma. Black, white and anything outside them give 0.

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    if not 0 < L < white_lightness:
        return 0.0
    cusps, hues = lut
    hue %= 360
    # The two cusps around the hue, and the hue's place between them
    index = bisect_left(hues, hue)
    upper = cusps[index]
    lower = cusps[index - 1] if index and hues[index] != hue else upper
    factor = 0.0 if upper[2] == lower[2] else (hue - lower[2]) / (upper[2] - lower[2])
    cusp_lightness = lower[0] + factor * (upper[0] - lower[0])
    cusp_chroma = lower[1] + factor * (upper[1] - lower[1])
    curvature = lower[3] + factor * (upper[3] - lower[3])
    # Below the cusp, the edge is a straight line to black. Above it, an arc to white.
    if L <= cusp_lightness:
        return L / cusp_lightness * cusp_chroma
    return cusp_chroma * find_arc_chroma((white_lightness - L) / (white_lightness - cusp_lightness), curvature)


def intersect_ray_with_cube(start: Triplet, end: Triplet, low: float, high: float) -> TupleTriplet | None:
    """### Finds where a ray from `start` toward `end` meets the surface of a cube, with the slab method

    ### Args:
        `start` (Triplet): The start of the ray, inside the cube
        `end` (Triplet): A point the ray goes through
        `low` (float): The lowest value of the cube on each axis
        `high` (float): The highest value of the cube on each axis

    ### Returns:
        TupleTriplet | None: The intersection, or None if the ray misses the cube or is too short

    ### References:
        - CSS Color 4, 14.2.6: https://www.w3.org/TR/css-color-4/#pseudo-raytrace
    """
    near, far = -inf, inf
    direction = tuple(b - a for a, b in zip(start, end))
    # The longest step and the largest value tell a ray from rounding error
    length = max(abs(i) for i in direction)
    magnitude = max(abs(i) for i in (*start, *end))
    for origin, step in zip(start, direction):
        if step != 0:
            # Where the ray crosses the two faces of this axis
            first, second = (low - origin) / step, (high - origin) / step
            near, far = max(min(first, second), near), min(max(first, second), far)
        # Only a step of exactly 0 is parallel to the faces
        elif not low <= origin <= high:
            return None
    # 1e-12 is for 64-bit floats: closer endpoints differ by no more than their rounding
    if length <= magnitude * 1e-12 or near > far or far < 0:
        return None
    # The first intersection in the direction start -> end
    if near < 0:
        near = far
    if not isfinite(near):
        return None
    return tuple(origin + step * near for origin, step in zip(start, direction))


def map_by_binary_search(space: RGBGamut, L: float, C: float, H: float) -> TupleTriplet:
    """### Maps an OkLCh color outside the gamut with CSS Color 4's binary search, see \
        `GamutMapping.BINARY_SEARCH`

    ### Args:
        `space` (RGBGamut): The gamut to map into
        `L`, `C`, `H` (float): The OkLCh color, with the hue in radians and L between black's and white's

    ### Returns:
        TupleTriplet: The encoded R, G, B on the 0-1 scale

    ### References:
        - CSS Color 4, 14.2.2: https://www.w3.org/TR/css-color-4/#pseudo-binsearch
    """
    jnd, epsilon = 0.02, 0.0001
    current = (L, C, H)
    clipped = space.clip(space.to_linear(current))
    if space.get_delta(clipped, current) < jnd:
        return clipped

    # The binary search on the chroma, CSS Color 4, 14.2.2, steps 15-19
    low, high, low_in_gamut = 0.0, C, True
    while high - low > epsilon:
        chroma = (low + high) / 2
        current = (L, chroma, H)
        if low_in_gamut and space.is_in_gamut(space.to_linear(current)):
            low = chroma
            continue
        clipped = space.clip(space.to_linear(current))
        difference = space.get_delta(clipped, current)
        if difference < jnd:
            # Close enough to the JND: the clipped color is the answer
            if jnd - difference < epsilon:
                return clipped
            low_in_gamut = False
            low = chroma
        else:
            high = chroma
    return clipped


def map_by_edge_seeker(space: RGBGamut, lut: tuple[tuple, tuple], L: float, C: float, H: float) -> TupleTriplet:
    """### Maps an OkLCh color outside the gamut with CSS Color 4's EdgeSeeker, see `GamutMapping.EDGE_SEEKER`

    ### Args:
        `space` (RGBGamut): The gamut to map into
        `lut` (tuple[tuple, tuple]): The space's table, from `RGBGamut.get_edge_seeker_lut`
        `L`, `C`, `H` (float): The OkLCh color, with the hue in radians and L between black's and white's

    ### Returns:
        TupleTriplet: The encoded R, G, B on the 0-1 scale

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    # The table's hues are in degrees
    max_chroma = find_max_chroma(lut, L, H * 180 / pi, space.white_lightness)
    # The table is an approximation, so the clipping removes what's left outside the gamut
    return space.clip(space.to_linear((L, min(C, max_chroma), H)))


def map_by_ray_trace(space: RGBGamut, L: float, C: float, H: float) -> TupleTriplet:
    """### Maps an OkLCh color outside the gamut with CSS Color 4's Ray Trace, see `GamutMapping.RAY_TRACE`

    ### Args:
        `space` (RGBGamut): The gamut to map into
        `L`, `C`, `H` (float): The OkLCh color, with the hue in radians and L between black's and white's

    ### Returns:
        TupleTriplet: The encoded R, G, B on the 0-1 scale

    ### References:
        - CSS Color 4, 14.2.6: https://www.w3.org/TR/css-color-4/#pseudo-raytrace
    """
    low, high = space.cube
    # The anchor is the gray of the same lightness and hue. Rounding can leave it a little outside the cube.
    anchor = tuple(min(max(i, low), high) for i in space.to_linear((L, 0.0, H)))
    linear = last = space.to_linear((L, C, H))
    for attempt in range(4):
        if attempt:
            # Puts the color back on the line of the original lightness and hue
            linear = space.to_linear((L, space.to_OkLCh(linear)[1], H))
        intersection = intersect_ray_with_cube(anchor, linear, low, high)
        # No intersection: the ray got too short, so the last one is kept
        if intersection is None:
            linear = last
            break
        # A corrected color inside the cube is a closer anchor. The 1e-12 (for 64-bit floats) keeps the ray
        # from getting too short.
        if attempt and all(low + 1e-12 < i < high - 1e-12 for i in linear):
            anchor = linear
        linear = last = intersection
    # The clipping removes the float noise
    return space.clip(linear)


def map_gamut(
    RGB: Triplet,
    color_space: ColorSpace,
    adaptation: Adaptation,
    mapping: GamutMapping,
    **kwargs) -> TupleTriplet:
    """### Maps linear R, G, B into the gamut of their color space, as `Gamut.MAP` describes, and encodes them

    The chroma is lowered in OkLCh, at the same lightness and hue, with the algorithm `mapping` picks. \
        A color inside the gamut is only encoded. A color at least as light as the white of the space \
        (encoded 1, 1, 1) gives that white, and one of Oklab lightness 0 or less gives black (linear 0, 0, 0).

    ### Args:
        `RGB` (Triplet): Linear R, G, B of `color_space`, possibly outside its gamut
        `color_space` (ColorSpace): The color space of the values
        `adaptation` (Adaptation): The adaptation method from the white of `color_space` to Oklab's white
        `mapping` (GamutMapping): The algorithm, see `GamutMapping`
        `kwargs`: The options of the color space's transfer function

    ### Raises:
        ValueError: With `EDGE_SEEKER`, for a color space its table can't be built for

    ### Returns:
        TupleTriplet: The encoded R, G, B on the 0-1 scale

    ### References:
        - CSS Color 4, 14.2: https://www.w3.org/TR/css-color-4/#css-gamut-mapping
    """
    space = get_RGB_gamut(color_space, adaptation, tuple(sorted(kwargs.items())))
    # EdgeSeeker's table is found or built first, so a color space it can't map into raises for every color
    lut = space.get_edge_seeker_lut if mapping == GamutMapping.EDGE_SEEKER else None

    linear = tuple(float(i) for i in RGB)
    # CSS checks the lightness first, but colors inside the gamut must not change (Color.js checks them first
    # too). Near white, Oklab L can be a little above the white's.
    if space.is_in_gamut(linear):
        return space.encode(tuple(max(i, space.lowest) for i in linear))
    L, C, H = space.to_OkLCh(linear)
    if L >= space.white_lightness:
        return 1.0, 1.0, 1.0
    if L <= 0:
        return space.encode((0.0, 0.0, 0.0))

    if mapping == GamutMapping.EDGE_SEEKER:
        return map_by_edge_seeker(space, lut, L, C, H)
    if mapping == GamutMapping.RAY_TRACE:
        return map_by_ray_trace(space, L, C, H)
    return map_by_binary_search(space, L, C, H)


def encode_linear_RGB(
    RGB: Triplet,
    color_space: ColorSpace,
    gamut: Gamut,
    mapping: GamutMapping,
    adaptation: Adaptation,
    **kwargs) -> TupleTriplet:
    """### Encodes linear R, G, B with the transfer function of their color space. `Gamut.MAP` maps them into \
        its gamut first (see `map_gamut`).

    ### Args:
        `RGB` (Triplet): Linear R, G, B of `color_space`, possibly outside its gamut
        `color_space` (ColorSpace): The color space of the values
        `gamut` (Gamut): Only `MAP` changes anything here. `CLIP` and `KEEP` are applied by the caller.
        `mapping` (GamutMapping): The algorithm of `MAP`
        `adaptation` (Adaptation): The adaptation method from the white of `color_space` to Oklab's white, for `MAP`
        `kwargs`: The options of the color space's transfer function

    ### Returns:
        TupleTriplet: The encoded R, G, B on the 0-1 scale
    """
    if gamut == Gamut.MAP:
        return map_gamut(RGB, color_space, adaptation, mapping, **kwargs)
    return tuple(CS[color_space]["transfer function"](RGB, output=RGBOut.NORMALIZED, **kwargs))


def map_encoded_sRGB(RGB: Triplet, mapping: GamutMapping) -> TupleTriplet:
    """### Maps encoded sRGB values outside 0-1 into the sRGB gamut, as `Gamut.MAP` describes

    The values are decoded and mapped in linear light. Values inside 0-1 come back as they are, so they stay exact.

    ### Args:
        `RGB` (Triplet): Encoded R, G, B on the 0-1 scale, possibly outside it
        `mapping` (GamutMapping): The algorithm, see `GamutMapping`

    ### Returns:
        TupleTriplet: R, G, B on the 0-1 scale
    """
    RGB = tuple(float(i) for i in RGB)
    if all(0 <= i <= 1 for i in RGB):
        return RGB
    linear = tf.sRGB(RGB, decode=True, negatives=Negatives.MIRROR)
    return map_gamut(linear, ColorSpace.SRGB, Adaptation.BRADFORD, mapping, negatives=Negatives.MIRROR)


def apply_curve(values: Triplet, curve, negatives: Negatives, linear_segment: bool = True) -> TupleTriplet:
    """### Applies a transfer curve to values of any sign

    ### Args:
        `values` (Triplet): The values on the 0-1 scale, possibly outside it
        `curve` (Callable[[float], float]): The curve's formula for one value, as the standard writes it \
            for 0 and up
        `negatives` (Negatives): What values below 0 get, see `Negatives`
        `linear_segment` (bool, optional): Whether the formula has a linear segment near 0. Without one, \
            `LINEAR` mirrors. Defaults to True.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member

    ### Returns:
        TupleTriplet: The values the curve gives
    """
    if not isinstance(negatives, Negatives):
        raise TypeError("negatives must be a Negatives member!")
    mirror = negatives == Negatives.MIRROR or (negatives == Negatives.LINEAR and not linear_segment)

    def apply(value: float) -> float:
        if value >= 0:
            return curve(value)
        if negatives == Negatives.CLAMP:
            return curve(0.0)
        return -curve(-value) if mirror else curve(value)

    return tuple(apply(value) for value in values)


def apply_BT1886(
    values: Triplet, negatives: Negatives, decode: bool, LW: int | float = 1, LB: int | float = 0) -> TupleTriplet:
    """### Applies the reference display EOTF of ITU-R BT.1886 (Annex 1), or its inverse, to values of any sign

    The signal 0 gives the luminance `LB` and 1 gives `LW`.

    ### Args:
        `values` (Triplet): The normalized signal V (decoding) or the luminance L on the scale of `LW` (encoding)
        `negatives` (Negatives): What values below 0 get, see `Negatives`. The curve has no linear segment, \
            so `LINEAR` mirrors. With `LB` above 0, V = 0 gives LB, so `MIRROR` gives -LB just below 0.
        `decode` (bool): Apply the EOTF (V to L) or, if False, its inverse (L to V)
        `LW` (int | float, optional): The screen luminance for white. Defaults to 1.
        `LB` (int | float, optional): The screen luminance for black, 0 or more and below `LW`. Defaults to 0.

    ### Raises:
        TypeError: If `LW` or `LB` isn't a number, or `negatives` isn't a Negatives member
        ValueError: If `LB` is below 0 or `LW` isn't above it

    ### Returns:
        TupleTriplet: L (decoding) or V (encoding) for each value

    ### References:
        - BT.1886, Annex 1: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1886-0-201103-I!!PDF-E.pdf
    """
    LW, LB = check_numbers((LW, LB), 2, "LW, LB")
    check_limits((LB,), ((0, inf),), ("LB",))
    if LW <= LB:
        raise ValueError(f"LW = {LW} must be above LB = {LB}!")
    gamma = 2.4
    # L = a * max(V + b, 0) ** 2.4, with a = (LW^(1/2.4) - LB^(1/2.4)) ** 2.4 and
    # b = LB^(1/2.4) / (LW^(1/2.4) - LB^(1/2.4)), so that V = 0 gives LB and V = 1 gives LW.
    # a is the user gain (legacy "contrast") and b the black level lift (legacy "brightness")
    a = (LW ** (1 / gamma) - LB ** (1 / gamma)) ** gamma
    b = LB ** (1 / gamma) / (LW ** (1 / gamma) - LB ** (1 / gamma))
    if decode:
        return apply_curve(values, lambda V: a * max(V + b, 0) ** gamma, negatives, False)
    return apply_curve(values, lambda L: (L / a) ** (1 / gamma) - b, negatives, False)


def return_RGBA(RGBA: tuple | list, output: RGBOut, depth: int = 8) -> HexOrTuple:
    """### Returns R, G, B and the alpha in the output format `output` asks for, the alpha in the same form \
        as each of R, G and B
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. If you want \
        to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `RGBA` (tuple | list): R, G, B and the alpha in range 0-1. Values outside it are clamped.
        `output` (RGBOut): The output format, see `RGBOut`. `HEX` and `HEXP` add the alpha's hex digits at \
            the end, "ff800080". The others give a tuple of 4 values, the alpha in range 0-255 for `ROUND` \
            and `DIRECT` and 0-1 for `NORMALIZED`.
        `depth` (int | float): The bit depth of the output. Defaults to 8-bit (range 0-255)

    ### Raises:
        TypeError: If `output` is not an RGBOut member

    ### Returns:
        HexOrTuple: A hex string, or a tuple (R, G, B, A): ints for `ROUND`, Python floats for the others
    """
    depth = check_depth(depth)
    max_value = (2 ** depth) - 1
    color = return_RGB(RGBA[:3], output, depth=depth, normalized_input=True)
    alpha = max(min(float(RGBA[3]), 1.0), 0.0)

    match output:
        case RGBOut.HEX | RGBOut.HEXP:
            # As many digits as one of R, G and B has at this depth
            digits = len(f"{max_value:x}")
            return f"{color}{round_half_up(alpha * max_value):0{digits}x}"
        case RGBOut.ROUND:
            return (*color, round_half_up(alpha * max_value))
        case RGBOut.NORMALIZED:
            return (*color, alpha)
        case RGBOut.DIRECT:
            return (*color, alpha * max_value)
        case _:
            raise TypeError("Wrong output type!")


def return_HSW(HSW: tuple | list, output: HueOut, normalized_input: bool = False) -> HueTriplet:
    """### Returns H, S, W values in the output format `output` asks for

    ### Args:
        `HSW` (tuple | list): Hue, Saturation, Wildcard (Either Value, Lightness or Intensity)
        `output` (HueOut): The output format, see `HueOut`
        `normalized_input` (bool): Whether the H, S, W values are in range 0-1 or the default range 0-100

    ### Returns:
        tuple[H, S, W]: ints for `ROUND` (and the hue of `HALF_NORMALIZED`), Python floats for the rest

    ### References:
        - CSS Color 4, 4.3: https://www.w3.org/TR/css-color-4/#hue-syntax
    """
    H, S, W = (float(i) for i in HSW)
    if not normalized_input:
        H, S, W = H / 360, S / 100, W / 100
    # The hue wraps to [0, 360) in every output: 359.6 rounds to 360, which is 0 (red), not 359. CSS Color 4, 4.3.
    H = wrap_hue(H, 1)
    # Float noise can put S or W a hair above 1
    S, W = min(S, 1.0), min(W, 1.0)
    match output:
        case HueOut.ROUND:
            return round_half_up(H * 360) % 360, round_half_up(S * 100), round_half_up(W * 100)
        case HueOut.NORMALIZED:
            return H, S, W
        case HueOut.HALF_NORMALIZED:
            return round_half_up(H * 360) % 360, S, W
        case HueOut.DIRECT:
            return H * 360, S * 100, W * 100
        case _:
            raise TypeError("Wrong output type!")


def return_scale(
    values: tuple | list,
    output: ScaleOut,
    scales: int | float | tuple = 100,
    rounded: bool | tuple = True) -> tuple:
    """### Returns normalized values on their scales, in the output format `output` asks for

    ### Args:
        `values` (tuple | list): The values, each divided by its scale (XYZ in range 0-1 for a 0-100 scale)
        `output` (ScaleOut): The output format, see `ScaleOut`. `NORMALIZED` returns the values as \
            they are, `DIRECT` multiplies them by their scale and `ROUND` also rounds them (halves up).
        `scales` (int | float | tuple, optional): What a normalized 1 becomes in the `DIRECT` and \
            `ROUND` output, for each value or one for all. The values are multiplied by it, so \
            values above 1 give more than it. Defaults to 100.
        `rounded` (bool | tuple, optional): Whether `ROUND` rounds each value, or one setting for \
            all. A value that isn't rounded comes back as `DIRECT` gives it. Defaults to True.

    ### Raises:
        TypeError: If `output` is not a ScaleOut member

    ### Returns:
        tuple: The values: ints where `ROUND` rounds, Python floats elsewhere
    """
    if not isinstance(output, ScaleOut):
        raise TypeError("Wrong output type!")
    count = len(values)
    scales = scales if isinstance(scales, tuple) else (scales,) * count
    rounded = rounded if isinstance(rounded, tuple) else (rounded,) * count

    if output == ScaleOut.NORMALIZED:
        return tuple(float(value) for value in values)
    scaled = (float(value) * scale for value, scale in zip(values, scales))
    return tuple(round_half_up(value) if output == ScaleOut.ROUND and rounds else value
                 for value, rounds in zip(scaled, rounded))
