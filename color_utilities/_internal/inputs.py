"""The helpers that check and read the inputs of the public functions"""
# pylint: disable=invalid-name
from collections.abc import Sequence
from math import inf, isfinite, radians
from numbers import Integral, Real
from os import PathLike
from string import hexdigits
from typing import Final

import numpy
from numpy import bool_, ndarray

from . import numeric
from .arrays import ArrayValueError, Channels
from .icc_profiles import CHANNELS, check_ICC_profile, get_ICC_profile
from ..options import ColorModel, ColorSpace, HueOut, IndependentSpace
from ..settings import settings
from ..types import CMYKColor, ColorSeq, HueTriplet, Triplet, TupleTriplet

_HEX_DIGITS: Final[frozenset[str]] = frozenset(hexdigits)
# The number that each of the first 128 characters holds as a hex digit, or -1
_HEX_VALUES: Final[ndarray] = numpy.array(
    [int(chr(i), 16) if chr(i) in _HEX_DIGITS else -1 for i in range(128)], numpy.int64)

# The highest bit depth of an array of many colors. A float64 holds every whole number up to this many bits.
MAX_ARRAY_DEPTH: Final[int] = 53

# The names of the values in the spaces with a lightness, for the error messages
_LIGHTNESS_SPACES: Final[dict[IndependentSpace, tuple[str, str, str]]] = {
    IndependentSpace.LAB:   ("L*", "a*", "b*"),
    IndependentSpace.LCHAB: ("L*", "C*", "h"),
    IndependentSpace.LUV:   ("L*", "u*", "v*"),
    IndependentSpace.LCHUV: ("L*", "C*", "h"),
    IndependentSpace.OKLAB: ("L",  "a",  "b"),
    IndependentSpace.OKLCH: ("L",  "C",  "h")
}


def check_mode(mode: ColorModel) -> None:
    """### Checks the color model a function works in

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member
        ValueError: If `mode` is a model that only `convert` takes
    """
    if not isinstance(mode, ColorModel):
        raise TypeError("mode must be a ColorModel member!")
    supported = (ColorModel.RGB, ColorModel.HSL, ColorModel.HSV, ColorModel.HSP, ColorModel.HSI)
    if mode not in supported:
        raise ValueError(f"mode must be one of {', '.join(i.name for i in supported)}, got {mode.name}!")


def check_depth(depth: int, allowed: tuple | None = None) -> int:
    """### Checks a bit depth and returns it as an int (10.0 gives 10)

    ### Args:
        `depth` (int): The bit depth: a whole number, 1 or more. There is no highest depth.
        `allowed` (tuple | None, optional): The only depths a function supports, or None for any. Defaults to None.

    ### Raises:
        TypeError: If the depth isn't a number, or is a bool
        ValueError: If the depth isn't whole, is below 1, or isn't in `allowed`
    """
    # A plain int, the usual depth, skips the slower checks. A bool isn't one: its type is bool.
    if type(depth) is int and depth >= 1 and allowed is None:  # pylint: disable=unidiomatic-typecheck
        return depth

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

    The values come as `count` separate values or as one sequence (a tuple, a list or a 1-D numpy \
        array) of `count` values. Integral numbers (Python and numpy ints) become ints, the other \
        real numbers (Python and numpy floats) become floats.

    ### Args:
        `values` (tuple | list): The values as a function received them, or the `Channels` of many \
            colors, which come back as one int64 or float64 array for each value
        `count` (int): How many values the color has
        `name` (str): The names of the values for the error messages, "R, G, B"

    ### Raises:
        TypeError: If the input isn't a sequence of numbers, or a value is a bool
        ValueError: If there aren't `count` values, or a value is NaN or infinite
    """
    # Finite Python ints and floats, the usual input, are returned as they are. Real and Integral are
    # abstract classes, and checking against them takes longer than the math of a simple conversion.
    # Everything else (numpy numbers, bools, NaN, wrong types) goes through the checks below.
    # pylint: disable=unidiomatic-typecheck
    sequence = values[0] if type(values) is tuple and len(values) == 1 else values
    if type(sequence) in (tuple, list) and len(sequence) == count:
        for value in sequence:
            if type(value) is not int and (type(value) is not float or not isfinite(value)):
                break
        else:
            return tuple(sequence)

    if isinstance(sequence, Channels):
        return _check_channels(sequence, count, name)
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


def _check_channels(channels: Channels, count: int, name: str) -> tuple[ndarray, ...]:
    """Returns the values of many colors as one int64 or float64 array for each value, for `check_numbers`"""
    if len(channels) != count:
        raise ValueError(f"The last axis of the array must hold {count} values, {name}, got {len(channels)}!")
    kind = channels[0].dtype.kind
    if kind not in "iuf":
        raise TypeError(f"{name} must be ints or floats, got an array of {channels[0].dtype}!")
    return tuple(values.astype(numpy.float64 if kind == "f" else numpy.int64) for values in channels)


def check_window_size(rows: int, columns: int | None) -> tuple[int, int]:
    """### Checks the height and the width of a window of pixels and returns them

    ### Args:
        `rows` (int): The height
        `columns` (int | None): The width, or None for the same as the height

    ### Raises:
        TypeError: If one isn't an int
        ValueError: If one isn't odd or is below 1
    """
    size = check_numbers((rows, rows if columns is None else columns), 2, "rows, columns")
    for name, count in zip(("rows", "columns"), size):
        if not isinstance(count, int):
            raise TypeError(f"{name} must be an int, got {count}!")
        if count < 1 or count % 2 == 0:
            raise ValueError(f"{name} must be odd and 1 or more, got {count}!")
    return size


def check_array_depth(depth: int) -> None:
    """### Raises a ValueError if a bit depth is too high for the code values of an array of many colors"""
    if depth > MAX_ARRAY_DEPTH:
        raise ValueError(f"An array of colors can have up to {MAX_ARRAY_DEPTH} bits, got {depth}!")


def check_array_limits(values: Sequence[ndarray], limits: tuple, names: tuple) -> None:
    """### Raises an ArrayValueError for the first color with a value outside its limits, as `check_limits` does \
        for a single color

    ### Args:
        `values` (Sequence[ndarray]): One array for each value of a color
        `limits` (tuple): One (lowest, highest) pair for each value. -inf or inf leaves an end open.
        `names` (tuple): The name of each value, for the error message
    """
    found = []
    for value, (lowest, highest), name in zip(values, limits, names):
        is_outside = (value < lowest) | (value > highest)
        if is_outside.any():
            index = int(is_outside.argmax())
            found.append((index, _describe_limits(name, value[index], lowest, highest)))
    if found:
        index, message = min(found, key=lambda item: item[0])
        raise ArrayValueError(message, index)


def check_limits(values: tuple, limits: tuple, names: tuple) -> None:
    """### Raises a ValueError for the first value outside its limits

    ### Args:
        `values` (tuple): The values, or one array for each of them
        `limits` (tuple): One (lowest, highest) pair for each value. -inf or inf leaves an end open.
        `names` (tuple): The name of each value, for the error message

    ### Raises:
        ValueError: "S = 120 is outside 0-100!"
    """
    if isinstance(values[0], ndarray):
        check_array_limits(values, limits, names)
    else:
        _check_color_limits(values, limits, names)


def _check_color_limits(values: tuple, limits: tuple, names: tuple) -> None:
    """Checks the limits of a single color. The checks of R, G, B and of the hue models call it \
        directly, since they already know that they have one."""
    for value, (lowest, highest), name in zip(values, limits, names):
        if not lowest <= value <= highest:
            raise ValueError(_describe_limits(name, value, lowest, highest))


def _describe_limits(name: str, value: float, lowest: float, highest: float) -> str:
    """Returns the error message for a value outside its limits"""
    if highest == inf:
        return f"{name} = {value} must be {lowest} or more!"
    if lowest == -inf:
        return f"{name} = {value} must be {highest} or less!"
    return f"{name} = {value} is outside {lowest}-{highest}!"


def read_Hex_digits(hex_digits: str, digits: int) -> list[int]:
    """### Returns the numbers that hex digits hold, without a pound sign or spaces around them

    ### Args:
        `hex_digits` (str): The hex digits of all the numbers, "dec0de"
        `digits` (int): How many of them each number has

    ### Raises:
        ValueError: If a character isn't a hex digit: 0-9, a-f or A-F
    """
    # int() alone also takes signs, underscores, spaces and the digits of other scripts: int("+1", 16) is 1
    if not _HEX_DIGITS.issuperset(hex_digits):
        raise ValueError(f"{hex_digits!r} isn't a valid hex color!")
    return [int(hex_digits[i:i + digits], 16) for i in range(0, len(hex_digits), digits)]


def parse_Hex(color: str, depth: int = 8) -> list[int]:
    """### Reads a hex color and returns its R, G, B code values

    ### Args:
        `color` (str): A hex color in the form "dec0de" or "#0ff1ce"
        `depth` (int): The bit depth of the code values (range 0-(2^depth - 1)), already checked. \
            Defaults to 8-bit (range 0-255)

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
        raise ValueError(f"Input color should be of length {digits * 3} for {depth}-bit color!")

    return read_Hex_digits(color, digits)


def parse_Hex_array(colors: ndarray, depth: int = 8) -> tuple[ndarray, ndarray, ndarray]:
    """### Reads a 1-D array of hex colors and returns one int64 array for each of R, G and B, as `parse_Hex` does

    ### Raises:
        TypeError: If the array doesn't hold strings
        ValueError: If the depth is too high for an array, or a string isn't 3 hex numbers of the depth's length
    """
    if colors.dtype.kind != "U":
        raise TypeError(f"Hex colors must be strings, got an array of {colors.dtype}!")
    check_array_depth(depth)
    digits = len(f"{(2 ** depth) - 1:x}")
    length = digits * 3     # 3 channels (R, G, B)

    colors = numpy.char.strip(numpy.char.strip(numpy.char.strip(colors), "#"))
    is_wrong = numpy.char.str_len(colors) != length
    if is_wrong.any():
        raise ArrayValueError(
            f"Input color should be of length {length} for {depth}-bit color!", int(is_wrong.argmax()))

    # numpy stores every character as a 32-bit number. Those above 127 count as 127, which isn't a hex digit either.
    characters = colors.astype(f"U{length}").view(numpy.uint32).reshape(len(colors), length)
    values = _HEX_VALUES[numpy.minimum(characters, 127)]
    is_wrong = (values < 0).any(axis=1)
    if is_wrong.any():
        index = int(is_wrong.argmax())
        raise ArrayValueError(f"{str(colors[index])!r} isn't a valid hex color!", index)
    codes = values.reshape(len(colors), 3, digits) @ (16 ** numpy.arange(digits - 1, -1, -1, dtype=numpy.int64))
    return tuple(codes.T)


def check_color(
    color: ColorSeq,
    depth: int = 8,
    normalized: bool | None = False,
    limits: tuple | None = (0, 1)) -> TupleTriplet:
    """### Checks the type of the color input and returns R, G, B values

    Ints (Python or numpy) are code values in range 0-255, and floats (Python or numpy) are in range 0-1. \
        All three must be of one kind. Nothing is rounded.

    ### Args:
        `color` (ColorSeq): String "c0ffee", "#decaff", or a tuple/list/1-D numpy array (R, G, B) \
            where the values should be either int in range 0-255 or float in range 0-1. The `Channels` of many \
            colors come back as one array for each of R, G and B.
        `depth` (int): The bit depth of the input RGB values, with ints in range 0-(2^depth - 1). \
            Defaults to 8-bit (range 0-255).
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
    if isinstance(R, int) and isinstance(G, int) and isinstance(B, int):
        if limits is not None:
            code_limits = (limits[0] * max_value, limits[1] * max_value)
            _check_color_limits((R, G, B), (code_limits,) * 3, ("R", "G", "B"))
        if normalized:
            return R / max_value, G / max_value, B / max_value
        return R, G, B

    if isinstance(R, float) and isinstance(G, float) and isinstance(B, float):
        if limits is not None:
            _check_color_limits((R, G, B), (limits,) * 3, ("R", "G", "B"))
        if normalized or normalized is None:
            return R, G, B
        return R * max_value, G * max_value, B * max_value

    if isinstance(R, ndarray):
        return _read_RGB_arrays((R, G, B), depth, normalized, limits)
    raise TypeError(f"R, G and B must all be ints (code values) or all floats (range 0-1), got {(R, G, B)}!")


def _read_RGB_arrays(
    RGB: tuple[ndarray, ...], depth: int, normalized: bool | None, limits: tuple | None) -> tuple[ndarray, ...]:
    """Returns the R, G, B of many colors in the form `normalized` asks for, for `check_color`"""
    check_array_depth(depth)
    max_value = (2 ** depth) - 1
    is_int = RGB[0].dtype.kind == "i"
    if limits is not None:
        scale = max_value if is_int else 1
        check_array_limits(RGB, ((limits[0] * scale, limits[1] * scale),) * 3, ("R", "G", "B"))
    if is_int:
        return tuple(i / max_value for i in RGB) if normalized else RGB
    return tuple(i * max_value for i in RGB) if normalized is False else RGB


def check_RGBA(color: ColorSeq, depth: int = 8) -> tuple[float, float, float, float]:
    """### Checks a color with an alpha and returns R, G, B and the alpha as floats in range 0-1

    The alpha is the 4th value, in the same form as R, G and B: as many more hex digits as each of \
        R, G and B has ("ff800080" at 8 bits), an int in range 0-255 or a float in range 0-1. \
        A color without one is fully opaque, as in CSS Color 4, 5.2.

    ### Args:
        `color` (ColorSeq): String "c0ffee", "#decaff80", or a tuple/list/1-D numpy array (R, G, B) \
            or (R, G, B, A), as `check_color` takes it. The `Channels` of many colors come back as \
            one array for each value, but the alpha is the number 1 if they have none.
        `depth` (int): The bit depth of the input values, with ints in range 0-(2^depth - 1). \
            Defaults to 8-bit (range 0-255).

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
            color = read_Hex_digits(hex_digits, digits)

    if not isinstance(color, (Sequence, ndarray)) or isinstance(color, str) or len(color) != 4:
        return (*check_color(color, depth=depth, normalized=True), 1.0)

    R, G, B, A = check_numbers(color, 4, "R, G, B, A")
    if isinstance(R, ndarray):
        scale = max_value if R.dtype.kind == "i" else 1
        check_array_limits((A,), ((0, scale),), ("A",))
        return (*check_color(Channels((R, G, B)), depth=depth, normalized=True), A / scale)
    RGB = check_color((R, G, B), depth=depth, normalized=True)
    # The alpha has the same form as R, G and B
    if isinstance(A, int) != isinstance(R, int):
        raise TypeError(f"R, G, B and A must all be ints (code values) or all floats (range 0-1), got {(R, G, B, A)}!")
    check_limits((A,), ((0, max_value if isinstance(A, int) else 1),), ("A",))
    return (*RGB, A / max_value if isinstance(A, int) else A)


def check_HSW(vals: tuple | list, output = HueOut.ROUND) -> HueTriplet:
    """### Checks if 3-element values HSW (W-wildcard, could be Lightness, Value, etc.) have correct type of elements

    The hue can be any angle: it wraps to 0-360 degrees (0-1 for a float hue), so 360 is 0 and 400 is 40.

    ### Args:
        `vals` (tuple | list): Tuple/list of 3 values or tuple/list containing 1 tuple/list with 3 values: \
            all ints (H in degrees, S and W in range 0-100), all floats in range 0-1, or an int H in degrees \
            with S and W as floats in range 0-1. The `Channels` of many colors are all ints or all floats, and \
            work only with the output `NORMALIZED`.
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
        _check_color_limits((S, W), ((0, 100),) * 2, ("S", "W"))
        H = numeric.wrap_hue(H)
        match output:
            case HueOut.NORMALIZED:
                return H / 360, S / 100, W / 100
            case HueOut.HALF_NORMALIZED:
                return H, S / 100, W / 100
            case _:
                return H, S, W

    if isinstance(S, float) and isinstance(W, float):
        _check_color_limits((S, W), ((0, 1),) * 2, ("S", "W"))
        # An int H is in degrees, a float H in revolutions (0-1)
        if isinstance(H, int):
            degrees_ = numeric.wrap_hue(H)
            H = degrees_ / 360
        else:
            H = numeric.wrap_hue(H, 1)
            degrees_ = H * 360
        match output:
            case HueOut.NORMALIZED:
                return H, S, W
            case HueOut.HALF_NORMALIZED:
                return degrees_, S, W
            case _:
                return degrees_, S * 100, W * 100

    if isinstance(H, ndarray) and output in (HueOut.NORMALIZED, HueOut.HALF_NORMALIZED):
        return _read_HSW_arrays(H, S, W, output)
    raise TypeError(f"H, S and W must be all ints, all floats, or an int H with float S and W, got {(H, S, W)}!")


def _read_HSW_arrays(
    H: ndarray, S: ndarray, W: ndarray, output: HueOut) -> tuple[ndarray, ndarray, ndarray]:
    """Returns the H, S, W of many colors in range 0-1, or H in degrees for `HALF_NORMALIZED`, for `check_HSW`"""
    in_degrees = output == HueOut.HALF_NORMALIZED
    if H.dtype.kind == "i":
        check_array_limits((S, W), ((0, 100),) * 2, ("S", "W"))
        H = numeric.wrap_hue_array(H)
        return H if in_degrees else H / 360, S / 100, W / 100
    check_array_limits((S, W), ((0, 1),) * 2, ("S", "W"))
    H = numeric.wrap_hue_array(H, 1)
    return H * 360 if in_degrees else H, S, W


def check_CMYK(CMYK: tuple | list) -> CMYKColor:
    """### Checks a CMYK color and returns C, M, Y, K as floats in range 0-1

    ### Args:
        `CMYK` (tuple | list): 4 values or a tuple/list containing 1 tuple/list with the same: all ints in range \
            0-100 or all floats in range 0-1

    ### Raises:
        TypeError: If the values aren't all ints or all floats
        ValueError: If there aren't 4 values or a value is out of range
    """
    return check_percentages(CMYK, 4, "C, M, Y, K", "CMYK")


def check_percentages(values: tuple | list, count: int, names: str, space: str) -> tuple[float, ...]:
    """### Checks a color whose values are percentages, such as inks, and returns them as floats in range 0-1

    ### Args:
        `values` (tuple | list): The values or a tuple/list containing 1 tuple/list with the same: all ints in range \
            0-100 or all floats in range 0-1. The `Channels` of many colors come back as one array for each value.
        `count` (int): How many values the color has
        `names` (str): The names of the values for the error messages, "C, M, Y, K"
        `space` (str): The name of the color space for the error messages

    ### Raises:
        TypeError: If the values aren't all ints or all floats
        ValueError: If there aren't `count` values or a value is out of range
    """
    values = check_numbers(values, count, names)
    if isinstance(values[0], ndarray):
        values = tuple(i / 100 for i in values) if values[0].dtype.kind == "i" else values
        is_outside = numpy.any([(i < 0) | (i > 1) for i in values], axis=0)
        if is_outside.any():
            raise ArrayValueError(
                f"{space} values must be in range 0-100 (int) or 0-1 (float)!", int(is_outside.argmax()))
        return values

    # Normalized values: ints are percentages (0-100), floats are already normalized (0-1)
    if all(isinstance(i, int) for i in values):
        values = tuple(i / 100 for i in values)
    elif not all(isinstance(i, float) for i in values):
        raise TypeError("All elements should be the same type: int (0-100) or float (0-1)!")
    if not all(0 <= i <= 1 for i in values):
        raise ValueError(f"{space} values must be in range 0-100 (int) or 0-1 (float)!")
    return values


def check_ICC_side(
    side: str | PathLike | bytes | ColorSpace | IndependentSpace, name: str,
    ) -> tuple[str | bytes | ColorSpace | IndependentSpace, str]:
    """### Checks what a color is converted from or to with ICC profiles

    ### Args:
        `side` (str | PathLike | bytes | ColorSpace | IndependentSpace): The path of a profile or its contents, an RGB \
            color space, or `IndependentSpace.LAB`
        `name` (str): The name of the argument for the error messages

    ### Raises:
        TypeError: If `side` is none of them
        OSError: If the file can't be read
        ValueError: If the profile can't be used, see `check_ICC_profile`

    ### Returns:
        tuple: What identifies the side, for `get_ICC_conversion`, and the color space of its values, a key of `CHANNELS`
    """
    if isinstance(side, ColorSpace):
        return side, "RGB"
    if side is IndependentSpace.LAB:
        return side, "Lab"
    if not isinstance(side, (str, PathLike, bytes)):
        raise TypeError(f"{name} must be an ICC profile (a path or bytes), a ColorSpace member or IndependentSpace.LAB, "
                        f"got {side!r}!")
    side = check_ICC_profile(side)
    return side, get_ICC_profile(side).color_space


def check_ICC_color(
    color: tuple, space: str, depth: int = 8, limits: tuple | None = (0, 1)) -> tuple[float, ...]:
    """### Checks a color of any color space that an ICC profile can have, and returns it as the kernels take it

    ### Args:
        `color` (tuple): The values, separate or as one sequence: R, G, B or a hex color, L*, a*, b* or X, Y, Z in \
            their usual ranges, and percentages for all other color spaces
        `space` (str): The color space, a key of `CHANNELS`
        `depth` (int): The bit depth of R, G, B. Defaults to 8-bit (range 0-255).
        `limits` (tuple | None, optional): The lowest and the highest allowed R, G, B on the 0-1 scale, or None for no \
            range check, as in `check_color`. Defaults to (0, 1).

    ### Raises:
        TypeError: If a value has the wrong type
        ValueError: If there aren't as many values as the color space has, or a value is out of range
    """
    match space:
        case "RGB":
            return check_color(color, normalized=True, depth=depth, limits=limits)
        case "Lab":
            return check_Lab(color)
        case "XYZ":
            return check_XYZ(color, normalized=True)
        case "CMYK":
            return check_CMYK(color)
        case _:
            return check_percentages(color, CHANNELS[space], f"{space} colors", space)


def check_HCL_options(gamma: int | float, Y0: int | float) -> tuple[int | float, int | float]:
    """### Checks the options of the HCL conversions and returns them

    ### Raises:
        TypeError: If `gamma` or `Y0` isn't an int or a float
        ValueError: If `gamma` is below 0 or `Y0` isn't above 0
    """
    gamma, Y0 = check_numbers((gamma, Y0), 2, "gamma and Y0")
    check_limits((gamma,), ((0, inf),), ("gamma",))
    if Y0 <= 0:
        raise ValueError(f"Y0 must be above 0, got {Y0}!")
    return gamma, Y0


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
    if isinstance(H, ndarray):
        is_int = H.dtype.kind == "i"
        scale = max_value if is_int or big_float else 1
        H = numeric.wrap_hue_array(H if is_int or big_float else H * 360)
        return numpy.radians(numpy.where(H > 180, H - 360, H)), C / scale, L / scale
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
    # The hue can be any angle (see numeric.wrap_hue). In degrees (0-360, red at 0) to radians in (-pi, pi],
    # the range of the HCL equations.
    H = numeric.wrap_hue(H)
    H = radians(H - 360 if H > 180 else H)
    return H, C, L


def check_fraction_range(value_range, name: str) -> tuple[int | float, int | float]:
    """### Checks a (lowest, highest) range of fractions and returns it

    ### Args:
        `value_range` (tuple | list): Two numbers in range 0-1, the lowest first. Both ends are included.
        `name` (str): The argument's name, for the error messages

    ### Raises:
        TypeError: If the range isn't two numbers
        ValueError: If a value is outside 0-1 or the lowest is above the highest
    """
    low, high = check_numbers(value_range, 2, name)
    check_limits((low, high), ((0, 1),) * 2, (f"The lowest of {name}", f"The highest of {name}"))
    if low > high:
        raise ValueError(f"{name} must be (lowest, highest), got {value_range}!")
    return low, high


def check_XYZ(XYZ, normalized: bool = False, big_float: bool = True) -> TupleTriplet:
    """### Checks XYZ values for errors and returns the requested type

    #### Y is 100 (or 1) at the white. It can go above it, for colors brighter than white \
        (e.g. HDR). X and Z depend on the white and the color space, (e.g. the white of \
        illuminant A has X = 109.85 and D75 has Z = 122.61 (CIE 015:2018, Table 9.1)). \
        None of the three has a limit. Negative values are colors outside the spectral locus, which RGB \
        spaces with imaginary primaries (ACES2065-1, ProPhoto RGB, ...), Oklab and L*a*b* values can give. \
        They raise while `settings.allow_imaginary_colors` is False.

    ### Args:
        `XYZ` (tuple | list): X, Y, Z as 3 values or a tuple/list containing 1 tuple/list with the same, \
            all ints (on the 0-100 scale) or all floats. The `Channels` of many colors come back as 3 arrays.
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
    elif isinstance(X, ndarray):
        scale = 100 if big_float or X.dtype.kind == "i" else 1
    else:
        raise TypeError(f"X, Y and Z must be all ints or all floats, got {(X, Y, Z)}!")

    if normalized:
        return X / scale, Y / scale, Z / scale
    factor = 100 / scale
    return X * factor, Y * factor, Z * factor


def check_white(white: Triplet | ndarray, normalize: bool = True) -> TupleTriplet:
    """### Checks a white given as X, Y, Z values and returns them as floats, scaled to Y = 1 by default

    #### Scaled to Y = 1, only the chromaticity of a white is kept, so any scale works: \
        (95.047, 100, 108.883) and (0.95047, 1, 1.08883) are the same white.

    ### Args:
        `white` (Triplet | numpy.ndarray): The X, Y, Z values of the white, in any scale: a tuple, \
            a list or a 1-D numpy array
        `normalize` (bool, optional): True scales the white to Y = 1, the form of `ILLUMINANTS`. \
            False keeps its scale. Defaults to True.

    ### Raises:
        TypeError: If the white isn't 3 numbers, or a value is a bool
        ValueError: If there aren't 3 values, or a value isn't a finite number greater than 0, before or after \
            the scaling

    ### Returns:
        TupleTriplet: X, Y, Z of the white as floats
    """
    X, Y, Z = (float(i) for i in check_numbers((white,), 3, "The X, Y, Z of the white"))
    if not all(i > 0 for i in (X, Y, Z)):
        raise ValueError(f"The X, Y, Z of the white must be greater than 0, got {(X, Y, Z)}!")
    if not normalize:
        return X, Y, Z
    # An extreme Y can scale X or Z to 0 or infinity
    if not (0 < X / Y < inf and 0 < Z / Y < inf):
        raise ValueError(f"The X, Y, Z of the white can't be scaled to Y = 1, got {(X, Y, Z)}!")
    return X / Y, 1.0, Z / Y


def check_Lab(LAB) -> TupleTriplet:
    """### Checks CIE L*a*b* values for errors and returns them as floats

    L* is 100 at the white and can go above it for colors brighter than the white (Y above 1), and below 0 \
        only for imaginary colors (Y below 0). a* and b* have no fixed range in CIELAB (CIE 015:2018, 8.2.1). \
        Lab has no normalized form, so ints and floats are on the same scale and can be mixed.

    ### Args:
        `LAB` (tuple | list): L*, a*, b* as 3 values or a tuple/list containing 1 tuple/list with \
            the same. The `Channels` of many colors come back as 3 arrays.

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
    if isinstance(L, ndarray):
        return tuple(i.astype(numpy.float64) for i in (L, A, B))
    return float(L), float(A), float(B)


def check_Yxy(Yxy, big_float: bool = True) -> TupleTriplet:
    """### Checks Yxy values for errors and returns them with Y on the 0-1 scale

    ### Args:
        `Yxy` (tuple | list): Y as an int or a float on the 0-100 scale or a float on the 0-1 scale (100 or 1 \
            at the white, and higher for colors brighter than it), and x, y as chromaticity coordinates in \
            range 0-1, or a tuple/list containing 1 tuple/list with the same. Imaginary colors can have Y below \
            0, x and y outside 0-1, and x + y above 1. The `Channels` of many colors come back as 3 arrays.
        `big_float` (bool, optional): Whether a float Y is on the 0-100 scale (an int Y always is). Defaults to True.

    ### Raises:
        TypeError: If a value isn't an int or a float
        ValueError: If there aren't 3 values, y = 0 for a color that isn't black (it would divide by 0), or, \
            while `settings.allow_imaginary_colors` is False, Y is negative, x or y is outside 0-1, or x + y > 1

    ### Returns:
        TupleTriplet: Y, x, y as floats, Y on the 0-1 scale
    """
    Y, x, y = check_numbers(Yxy, 3, "Y, x, y")
    if isinstance(Y, ndarray):
        return _read_Yxy_arrays(Y, x, y, big_float)
    if isinstance(Y, int) or big_float:
        Y /= 100
    if not settings.allow_imaginary_colors and not (0 <= Y and 0 <= x <= 1 and 0 <= y <= 1 and x + y <= 1):
        raise ValueError("Y must be 0 or more, x and y in range 0-1 with x + y <= 1 (imaginary colors are "
                         "off in settings.allow_imaginary_colors)!")
    if y == 0 and Y != 0:
        raise ValueError("y can only be 0 for black (Y = 0)!")

    return Y, x, y


def _read_Yxy_arrays(Y: ndarray, x: ndarray, y: ndarray, big_float: bool) -> tuple[ndarray, ndarray, ndarray]:
    """Returns the Y, x, y of many colors as floats, Y on the 0-1 scale, for `check_Yxy`"""
    if big_float or Y.dtype.kind == "i":
        Y = Y / 100
    if not settings.allow_imaginary_colors:
        is_wrong = (Y < 0) | (x < 0) | (x > 1) | (y < 0) | (y > 1) | (x + y > 1)
        if is_wrong.any():
            raise ArrayValueError("Y must be 0 or more, x and y in range 0-1 with x + y <= 1 (imaginary colors are "
                                  "off in settings.allow_imaginary_colors)!", int(is_wrong.argmax()))
    is_wrong = (y == 0) & (Y != 0)
    if is_wrong.any():
        raise ArrayValueError("y can only be 0 for black (Y = 0)!", int(is_wrong.argmax()))
    return Y, x.astype(numpy.float64), y.astype(numpy.float64)


def check_independent(values, space: IndependentSpace, big_float: bool = True) -> tuple:
    """### Checks the values of a color in any `IndependentSpace` and returns them on the scales of the kernels

    ### Args:
        `values` (tuple | list): The 3 values, or a tuple/list containing 1 tuple/list with the same
        `space` (IndependentSpace): The color space of the values
        `big_float` (bool, optional): Only for XYZ and Yxy: whether floats are on the 0-100 scale. Defaults to True.

    ### Raises:
        TypeError: If a value isn't a number, or ints and floats are mixed in XYZ
        ValueError: If there aren't 3 values, a value is NaN or infinite, a chroma is below 0, or, while \
            `settings.allow_imaginary_colors` is False, for the values that only imaginary colors have

    ### Returns:
        tuple: The 3 values, XYZ and the Y of Yxy on the 0-1 scale
    """
    if space is IndependentSpace.XYZ:
        return check_XYZ(values, normalized=True, big_float=big_float)
    if space is IndependentSpace.YXY:
        return check_Yxy(values, big_float=big_float)

    # The spaces with a lightness, which only imaginary colors have below 0
    names = _LIGHTNESS_SPACES[space]
    values = check_numbers(values, 3, ", ".join(names))
    if names[2] == "h":  # The polar forms have a chroma
        check_limits(values[1:2], ((0, inf),), names[1:2])
    if not settings.allow_imaginary_colors:
        check_limits(values[:1], ((0, inf),), names[:1])
    return values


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
    is_array = isinstance(Y, ndarray)
    if is_array and Y.dtype.kind == "f":
        check_array_limits((Y, Cb, Cr), ((0, 1), (-0.5, 0.5), (-0.5, 0.5)), ("E'Y", "E'CB", "E'CR"))
        return Y, Cb, Cr
    if is_array or all(isinstance(i, int) for i in (Y, Cb, Cr)):
        max_value = (2 ** depth) - 1
        if is_array:
            check_array_depth(depth)
            check_array_limits((Y, Cb, Cr), ((0, max_value),) * 3, ("Y'", "Cb", "Cr"))
        elif not all(0 <= i <= max_value for i in (Y, Cb, Cr)):
            raise ValueError(f"Int Y'CbCr values are {depth}-bit code values in range 0-{max_value}!")
        # Undo the quantization of ITU-T H.273 8.3 (legal range: eq. 30 to 32, full range: eq. 36 to 38)
        if legal:
            scale = 2 ** (depth - 8)
            return (Y / scale - 16) / 219, (Cb / scale - 128) / 224, (Cr / scale - 128) / 224
        mid = 2 ** (depth - 1)
        return Y / max_value, (Cb - mid) / max_value, (Cr - mid) / max_value
    if all(isinstance(i, float) for i in (Y, Cb, Cr)):
        if not (0 <= Y <= 1 and -0.5 <= Cb <= 0.5 and -0.5 <= Cr <= 0.5):
            raise ValueError("Float Y'CbCr values must be E'Y in range 0-1 and E'CB, E'CR in range -0.5 to 0.5!")
        return Y, Cb, Cr
    raise TypeError("All Y'CbCr values must be the same type: int (code values) or float (normalized)!")
