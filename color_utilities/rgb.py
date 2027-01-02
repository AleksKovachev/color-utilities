"""Hexadecimal and web safe RGB colors, and the conversion of bit depths and ranges"""
# pylint: disable=invalid-name, unpacking-non-sequence
from numpy import float64, ndarray

from ._internal import arrays, inputs, numeric, outputs
from .options import RGBOut
from .types import AnyColor, HexOrTuple

__all__ = ["RGB_to_WebSafe", "Hex_to_RGB", "RGB_to_Hex", "convert_bit_depth", "convert_range"]


def RGB_to_WebSafe(*color: AnyColor, output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Converts an 8-bit RGB color to its web safe version

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values \
                either int in range 0-255 or float in range 0-1 or an \
                RGB sequence(R, G, B) with the same values, or a numpy array of many colors, \
                such as an image, which gives an array of the same shape
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - Wikipedia, Web colors, the web-safe colors: https://en.wikipedia.org/wiki/Web_colors#Web-safe_colors
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(RGB_to_WebSafe, color[0], output=output)
    # Check color integrity
    R, G, B = inputs.check_color(color, normalized=True)
    # Convert to web safe
    round_half_up = numeric.round_half_up_array if isinstance(R, ndarray) else numeric.round_half_up
    R, G, B = (round_half_up(i * 5) * 51 for i in (R, G, B))

    return outputs.return_RGB((R, G, B), output=output)


def Hex_to_RGB(color: str | ndarray, *, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Converts a hex color to RGB values

    ### Args:
        `color` (str | ndarray): A hex color in the form "dec0de" or "#0ff1ce", or a numpy array of them, of any \
            shape. The result has one more axis, for R, G and B.
        `depth` (int): The bit depth of the hex color and the output RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Raises:
        TypeError: If `color` isn't a string
        ValueError: If the string isn't 3 hex numbers of the depth's length

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - CSS Color 4, 5.2: https://www.w3.org/TR/css-color-4/#hex-notation
    """
    if isinstance(color, ndarray):
        # A hex color is one value, which gets an axis of its own
        return arrays.convert_array(Hex_to_RGB, color[..., None], depth=depth, output=output)
    depth = inputs.check_depth(depth)
    if isinstance(color, arrays.Channels):
        RGB = inputs.parse_Hex_array(color[0], depth=depth)
    elif isinstance(color, str):
        RGB = inputs.parse_Hex(color, depth=depth)
    else:
        raise TypeError(f"A hex color must be a string, got {type(color).__name__}!")
    return outputs.return_RGB(RGB, depth=depth, output=output)


def RGB_to_Hex(*color: AnyColor, depth: int = 8, pound: bool = True) -> str | ndarray:
    """### Converts RGB values to a hexadecimal color string representation

    ### Args:
        `color` (AnyColor): String "decade", "#facade", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values, \
                or a numpy array of many colors, such as an image, which gives an array of strings. \
                Floats are rounded to the nearest code value, halves up.
        N/B: A hex string comes back with lowercase digits, and with a pound sign as `pound` says
        `depth` (int): The bit depth of the input RGB values and the hex color, with ints \
            in range 0-(2^depth - 1). Defaults to 8-bit (range 0-255)
        `pound` (bool): Whether to return the result with a pound sign prefix "#c0ffed" instead of just "dec1de"

    ### Raises:
        TypeError: If the color isn't a hex string or 3 numbers, a value is a bool, or ints and floats are mixed
        ValueError: If a hex string isn't 3 hex numbers of the depth's length, there aren't 3 values, \
            or a value is NaN, infinite or outside the depth's range

    ### Returns:
        str | ndarray: Hex string in either `add1c7` | `#effec7` form

    ### References:
        - CSS Color 4, 5.2: https://www.w3.org/TR/css-color-4/#hex-notation
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(RGB_to_Hex, color[0], depth=depth, pound=pound)
    depth = inputs.check_depth(depth)
    # Check color integrity: ints (and hex) as code values, floats in range 0-1
    RGB = inputs.check_color(color, depth=depth, normalized=None)

    # The largest code value per channel for the given bit depth
    max_value = (2 ** depth) - 1

    # Hex digits hold whole numbers, so floats are rounded to code values
    if isinstance(RGB[0], ndarray):
        codes = [i if i.dtype.kind == "i" else numeric.round_half_up_array(i * max_value) for i in RGB]
        return outputs.format_Hex_array(codes, depth=depth, pound=pound)
    codes = tuple(i if isinstance(i, int) else numeric.round_half_up(i * max_value) for i in RGB)
    return outputs.format_Hex(codes, depth=depth, pound=pound)


def convert_bit_depth(
    *color: AnyColor, base_depth: int, target_depth: int, output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Converts a color to a different bit depth. Ex. 8-bit color in range 0-255 to 10-bit in range 0-1023

    #### N/B: To convert the result of another function, take its `RGBOut.NORMALIZED` output. A `ROUND` \
        or hex output is already rounded at the first depth, so the color would be rounded twice.

    ### Args:
        `color` (AnyColor): String "c0ffed", "#dec1de", consecutive values either int in range \
                0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values, or a numpy array \
                of many colors, such as an image, which gives an array of the same shape
        `base_depth` (int): The bit depth of the input color
        `target_depth` (int): The target bit depth
        `output` (RGBOut, optional): The output format, see `RGBOut`, for the target bit depth.

    ### Raises:
        ValueError: If an array of ints has more than 60 bits in both depths together

    ### Returns:
        HexOrTuple | ndarray: The input color in the target bit depth

    ### References:
        - Microsoft, Direct3D data conversion rules, UNORM to and from FLOAT: \
            https://learn.microsoft.com/en-us/windows/win32/direct3d10/d3d10-graphics-programming-guide-resources-data-conversion#integer-conversion
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            convert_bit_depth, color[0], base_depth=base_depth, target_depth=target_depth, output=output)
    base_depth, target_depth = inputs.check_depth(base_depth), inputs.check_depth(target_depth)
    # The largest code value per channel for each bit depth
    base_max_value, target_max_value = (2 ** base_depth) - 1, (2 ** target_depth) - 1
    R, G, B = inputs.check_color(color, depth=base_depth)

    # check_color gives all ints (code values) or all floats
    is_array = isinstance(R, ndarray)
    if isinstance(R, int) or is_array and R.dtype.kind == "i":
        # The ints of an array have 64 bits, which the products below mustn't exceed
        if is_array and base_depth + target_depth > 60:
            raise ValueError("An array of ints can have up to 60 bits in both depths together, "
                             f"got {base_depth} and {target_depth}!")
        # i * target_max_value / base_max_value rounded half up, in ints, so it stays exact above 53 bits
        rgb_color = [(2 * i * target_max_value + base_max_value) // (2 * base_max_value) for i in (R, G, B)]
    else:
        round_half_up = numeric.round_half_up_array if is_array else numeric.round_half_up
        rgb_color = [round_half_up(target_max_value / base_max_value * i) for i in (R, G, B)]
    return outputs.return_RGB(rgb_color, depth=target_depth, output=output)


def convert_range(
    value: int | float | ndarray, old_range: tuple | list, new_range: tuple | list) -> float | ndarray:
    """### This function converts a number that's in a given range to one in a new range

    The ends are mapped in the order given: the first of `old_range` to the first of `new_range` \
        and the second to the second, so a range can be reversed: 25 in (0, 100) is 75 in (100, 0).

    ### Args:
        `value` (int | float | ndarray): The number to be converted from one range to another, or a numpy array of \
            numbers, of any shape, which gives an array of the same shape
        `old_range` (tuple | list): The two ends of the range you want to convert from
        `new_range` (tuple | list): The two ends of the range you want to convert to

    ### Raises:
        ValueError: If a range has two equal ends

    ### Returns:
        float | ndarray: The number in the new range

    ### Example:
        >>> convert_range(10000, (-16000, 16000), (0, 100))
        81.25
    """
    if isinstance(value, ndarray):
        # Each number gets an axis of its own
        return arrays.convert_array(convert_range, value[..., None], old_range=old_range, new_range=new_range)
    (value,) = inputs.check_numbers((value,), 1, "value")
    old_start, old_end = inputs.check_numbers((old_range,), 2, "old_range")
    new_start, new_end = inputs.check_numbers((new_range,), 2, "new_range")
    if old_start == old_end or new_start == new_end:
        raise ValueError("Neither range can have two equal ends!")

    if isinstance(value, ndarray):
        value = value.astype(float64)
        return (value - old_start) * (new_end - new_start) / (old_end - old_start) + new_start
    return float((value - old_start) * (new_end - new_start) / (old_end - old_start) + new_start)
