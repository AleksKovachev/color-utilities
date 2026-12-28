"""Hexadecimal and web safe RGB colors"""
# pylint: disable=invalid-name, unpacking-non-sequence
from ._internal import inputs, numeric, outputs
from .options import RGBOut
from .types import AnyColor, HexOrTuple

__all__ = ["RGB_to_WebSafe", "Hex_to_RGB", "RGB_to_Hex"]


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
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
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
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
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
