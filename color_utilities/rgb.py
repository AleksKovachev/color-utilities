"""Hexadecimal and web safe RGB colors, and the conversion of bit depths and ranges"""
# pylint: disable=invalid-name, unpacking-non-sequence
from ._internal import inputs, numeric, outputs
from .options import RGBOut
from .types import AnyColor, HexOrTuple

__all__ = ["RGB_to_WebSafe", "Hex_to_RGB", "RGB_to_Hex", "convert_bit_depth", "convert_range"]


def RGB_to_WebSafe(*color: AnyColor, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts an 8-bit RGB color to its web safe version

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values \
                either int in range 0-255 or float in range 0-1 or an \
                RGB sequence(R, G, B) with the same values
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - Wikipedia, Web colors, the web-safe colors: https://en.wikipedia.org/wiki/Web_colors#Web-safe_colors
    """
    # Check color integrity
    R, G, B = inputs.check_color(color, normalized=True)
    # Convert to web safe
    R, G, B = (numeric.round_half_up(i * 5) * 51 for i in (R, G, B))

    return outputs.return_RGB((R, G, B), output=output)


def Hex_to_RGB(color: str, *, depth: int | float = 8, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts a hex color to RGB values
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (str): A hex color in the form "dec0de" or "#0ff1ce"
        `depth` (int | float): The bit depth of the hex color and the output RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Raises:
        TypeError: If `color` isn't a string
        ValueError: If the string isn't 3 hex numbers of the depth's length

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - CSS Color 4, 5.2: https://www.w3.org/TR/css-color-4/#hex-notation
    """
    if not isinstance(color, str):
        raise TypeError(f"A hex color must be a string, got {type(color).__name__}!")
    depth = inputs.check_depth(depth)
    RGB = inputs.parse_Hex(color, depth=depth)
    return outputs.return_RGB(RGB, depth=depth, output=output)


def RGB_to_Hex(*color: AnyColor, depth: int | float = 8, pound: bool = True) -> str:
    """### Converts RGB values to a hexadecimal color string representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "decade", "#facade", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values. \
                Floats are rounded to the nearest code value, halves up.
        N/B: If a color is passed as a hex in a string form, the result will be the same string
        `depth` (int | float): The bit depth of the input RGB values and the hex color. Defaults to 8-bit (range 0-255)
        `pound` (bool): Whether to return the result with a pound sign prefix "#c0ffed" instead of just "dec1de"

    ### Raises:
        TypeError: If the color isn't a hex string or 3 numbers, a value is a bool, or ints and floats are mixed
        ValueError: If a hex string isn't 3 hex numbers of the depth's length, there aren't 3 values, \
            or a value is NaN, infinite or outside the depth's range

    ### Returns:
        str: Hex string in either `add1c7` | `#effec7` form

    ### References:
        - CSS Color 4, 5.2: https://www.w3.org/TR/css-color-4/#hex-notation
    """
    depth = inputs.check_depth(depth)
    # Check color integrity: ints (and hex) as code values, floats in range 0-1
    RGB = inputs.check_color(color, depth=depth, normalized=None)

    # The largest code value per channel for the given bit depth
    max_value = (2 ** depth) - 1

    # Hex digits hold whole numbers, so floats are rounded to code values
    codes = tuple(i if isinstance(i, int) else numeric.round_half_up(i * max_value) for i in RGB)
    return outputs.format_Hex(codes, depth=depth, pound=pound)


def convert_bit_depth(*color: AnyColor, base_depth: int | float, target_depth: int | float, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts a color to a different bit depth. Ex. 8-bit color in range 0-255 to 10-bit in range 0-1023

    #### N/B: To convert the result of another function, take its `RGBOut.NORMALIZED` output. A `ROUND` \
        or hex output is already rounded at the first depth, so the color would be rounded twice.

    ### Args:
        `color` (AnyColor): String "c0ffed", "#dec1de", consecutive values either int in range \
                0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `base_depth` (int | float): The bit depth of the input color
        `target_depth` (int | float): The target bit depth
        `output` (RGBOut, optional): The output format, see `RGBOut`, for the target bit depth.

    ### Returns:
        HexOrTuple: The input color in the target bit depth

    ### References:
        - Microsoft, Direct3D data conversion rules, UNORM to and from FLOAT: \
            https://learn.microsoft.com/en-us/windows/win32/direct3d10/d3d10-graphics-programming-guide-resources-data-conversion#integer-conversion
    """
    base_depth, target_depth = inputs.check_depth(base_depth), inputs.check_depth(target_depth)
    # The largest code value per channel for each bit depth
    base_max_value, target_max_value = (2 ** base_depth) - 1, (2 ** target_depth) - 1
    R, G, B = inputs.check_color(color, depth=base_depth)

    # check_color gives all ints (code values) or all floats
    if isinstance(R, int):
        # i * target_max_value / base_max_value rounded half up, in ints, so it stays exact above 53 bits
        rgb_color = [(2 * i * target_max_value + base_max_value) // (2 * base_max_value) for i in (R, G, B)]
    else:
        rgb_color = [numeric.round_half_up(target_max_value / base_max_value * i) for i in (R, G, B)]
    return outputs.return_RGB(rgb_color, depth=target_depth, output=output)


def convert_range(value: int | float, old_range: tuple | list, new_range: tuple | list) -> float:
    """### This function converts a number that's in a given range to one in a new range

    The ends are mapped in the order given: the first of `old_range` to the first of `new_range` \
        and the  second to the second, so a range can be reversed: 25 in (0, 100) is 75 in (100, 0).

    ### Args:
        `value` (int | float): The number to be converted from one range to another
        `old_range` (tuple | list): The two ends of the range you want to convert from
        `new_range` (tuple | list): The two ends of the range you want to convert to

    ### Raises:
        ValueError: If a range has two equal ends

    ### Returns:
        float: The number in the new range

    ### Example:
        >>> convert_range(10000, (-16000, 16000), (0, 100))
        81.25
    """
    (value,) = inputs.check_numbers((value,), 1, "value")
    old_start, old_end = inputs.check_numbers((old_range,), 2, "old_range")
    new_start, new_end = inputs.check_numbers((new_range,), 2, "new_range")
    if old_start == old_end or new_start == new_end:
        raise ValueError("Neither range can have two equal ends!")

    return float((value - old_start) * (new_end - new_start) / (old_end - old_start) + new_start)
