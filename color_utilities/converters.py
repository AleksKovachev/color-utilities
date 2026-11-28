"""A collection of useful functions for converting colors between different types,
color representation, bit depth, color spaces, etc."""
# pylint: disable=invalid-name, unpacking-non-sequence, pointless-string-statement, too-many-lines
from math import acos, atan, copysign, cos, degrees, exp, floor, pi, radians, sin, sqrt, tan

from . import internal_helpers as ih
from . import transfer_functions as tf
from . import color_utils as cu
from . import xyz
from .color_spaces import color_spaces as cs
from .constants import RGBOut, HueOut, ScaleOut, Adaptation, CMYKFormula, CIE_E, CIE_K
from .types import Color, Color_out1, Color_out_hsw, Color_geo, Color_out_seq


def rgb_to_web_safe(*color: Color, output: RGBOut = RGBOut.ROUND) -> Color_out1:
    """### Converts an 8-bit RGB color to its web safe version

    #### Args:
        `color` (Color): String "c0ffee", "#decaff", consecutive values \
                either int in range 0-255 or float in range 0-1 or an \
                RGB sequence(R, G, B) with the same values
        `output` (RGBOut, optional): RGBOut enum options available

    #### Returns:
        Color_out1: Red, Green, Blue
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True)
    # Convert to web safe
    R, G, B = (ih.round_half_up(i * 5) * 51 for i in (R, G, B))

    return ih.return_rgb((R, G, B), output=output)


def hex_to_rgb(color: str, *, depth: int | float = 8, normalized: bool = False) -> list:
    """### Converts a hex color to RGB values
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (str): A hex color in the form "dec0de" or "#0ff1ce"
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `normalized` (bool, optional): True will return values in range 0-1. Defaults to False.

    ### Returns:
        list[int, int, int] | list[float, float, float]: Red, Green, Blue
    """
    max_value = (2 ** depth) - 1   # The number of possible values per channel for the given bit depth
    # Length of the stringified hexadecimal representation of the max possible value for an RGB element
    ch_length = len(hex(max_value)[2:])

    color = color.strip().strip("#").strip()
    if len(color) != ch_length * 3:    # Channel length * 3 channels (R, G, B) for the full color
        raise ValueError(f"Input color should be of length {ch_length * 3} for {depth}-bit color")

    if normalized:
        return [int(color[i:i+ch_length], 16) / max_value for i in range(0, ch_length * 3, ch_length)]
    return [int(color[i:i+ch_length], 16) for i in range(0, ch_length * 3, ch_length)]


def rgb_to_hex(*color: Color, depth: int | float = 8, pound: bool = True) -> str:
    """### Converts RGB values to a hexadecimal color string representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "decade", "#facade", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        N/B: If a color is passed as a hex in a string form, the result will be the same string
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `pound` (bool): Whether to return the result with a pound sign prefix "#c0ffed" instead of just "dec1de"

    ### Returns:
        str: Hex string in either `add1c7` | `#effec7` form
    """
    # Check color integrity
    R, G, B = ih.check_color(color, depth=depth)

    # The maximum acceptable value per element in given bit depth
    max_value = (2 ** depth) - 1
    length = len(hex(max_value)[2:])

    # Make the color in hex format
    hexed = ''.join(f"{'0' * (length - len(hex(i)[2:]))}{hex(i)[2:]}" for i in (R, G, B) if 0 <= i <= max_value)
    if len(hexed) != length * 3:
        raise ValueError(f"Elements of {depth}-bit color can't be negative or have values higher than {max_value}")

    pound_sign = "#" if pound else ""
    return f"{pound_sign}{hexed}"


def rgb_to_hsl(*color: Color, depth: int = 8, output: HueOut = HueOut.ROUND) -> Color_out_hsw:
    """### Takes an RGB color and returns its HSL (Hue, Saturation, Luminance) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "c0ffee", "#decaff", consecutive values \
                either int in range 0-255 or float in range 0-1 or an \
                RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): HueOut enum options available

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        Color_out_hsw: Hue, Saturation, Lightness
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True, depth=depth)

    # Get the minimum and maximum of the channels and their sum and delta
    Cmax = max(R, G, B)
    Cmin = min(R, G, B)
    sum_ = Cmax + Cmin
    delta = Cmax - Cmin

    # Find Lightness
    L = sum_ / 2

    # If all elements have the same values, then the color is in the grayscale.
    if Cmin == Cmax:
        return ih.return_hsw((0.0, 0.0, L), normalized_input=True, output=output)

    # Find Saturation and Hue
    S = 0 if delta == 0 else (delta / (1 - abs(2 * L - 1)))

    H = cu.get_hue(R, G, B, output=ScaleOut.NORMALIZED)

    return ih.return_hsw((H, S, L), normalized_input=True, output=output)


def rgb_to_hls(*color: Color, depth: int = 8, output: HueOut = HueOut.ROUND) -> Color_out_hsw:
    """### Takes an RGB color and returns its HLS (Hue, Luminance, Saturation) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "dec0de", "#0ff1ce", consecutive values \
                either int in range 0-255 or float in range 0-1 or an \
                RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): HueOut enum options available

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        Color_out_hsw: Hue, Lightness,  Saturation
    """
    RGB = ih.check_color(color, normalized=True, depth=depth)

    # Get the minimum and maximum of the channels and their sum and delta
    Cmax = max(RGB)
    Cmin = min(RGB)
    sum_ = Cmax + Cmin
    delta = Cmax - Cmin

    # Find Lightness
    L = sum_ / 2

    # If all elements have the same values, then the color is in the grayscale.
    if Cmin == Cmax:
        return ih.return_hsw((0.0, L, 0.0), normalized_input=True, output=output)

    # Find Saturation
    S = delta / sum_ if L <= 0.5 else delta / (2 - sum_)

    # Find Hue (Alternative to the method used in the cu.get_hue() function)
    rc = (Cmax - RGB[0]) / delta
    gc = (Cmax - RGB[1]) / delta
    bc = (Cmax - RGB[2]) / delta

    if RGB[0] == Cmax:
        H = bc - gc
    elif RGB[1] == Cmax:
        H = 2 + rc - bc
    else:
        H = 4 + gc - rc
    H = (H / 6) % 1

    return ih.return_hsw((H, L, S), normalized_input=True, output=output)


def hls_to_rgb(*HLS: Color_geo, depth: int = 8, output: RGBOut = RGBOut.ROUND) -> Color_out1:
    """### Converts HLS values to RGB
    Reference: https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_RGB

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HLS` (Color_geo): Hue, Lightness, Saturation in either int range H 0-360, LS range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): RGBOut enum options available

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        Color_out1: Red, Green, Blue
    """
    if depth % 1 != 0:
        raise ValueError("Depth value must be an integer number passed either as int or float")

    # Check values integrity
    H, L, S = ih.check_hsw(HLS, output=HueOut.NORMALIZED)

    def hue_to_rgb(m1, m2, H1):
        # sourcery skip: reintroduce-else
        H1 = H1 % 1
        if H1 < 1/6:
            return m1 + (m2 - m1) * H1 * 6
        if H1 < 0.5:
            return m2
        if H1 < 2/3:
            return m1 + (m2 - m1) * (2/3 - H1) * 6
        return m1

    if S == 0:
        return ih.return_rgb((L, L, L), normalized_input=True, depth=depth, output=output)

    m2 = L * (1 + S) if L < 0.5 else L + S - (L * S)
    m1 = 2 * L - m2

    res = hue_to_rgb(m1, m2, H + 1/3), hue_to_rgb(m1, m2, H), hue_to_rgb(m1, m2, H - 1/3)
    return ih.return_rgb((res), normalized_input=True, depth=depth, output=output)


def hsl_to_rgb(*HSL: int | float | tuple | list, depth: int = 8, output: RGBOut = RGBOut.ROUND):
    """### Converts HSL values to RGB
    #### Reference: https://en.wikipedia.org/wiki/HSL_and_HSV

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSL` (int | float | tuple | list): hue, saturation, lightness either in int H range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffed
        *     hexp returns a hex string color in the form of #dec1de
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    if depth % 1 != 0:
        raise ValueError("Depth value must be an integer number passed either as int or float")

    # Check values integrity
    H, S, L = ih.check_hsw(HSL, output=HueOut.HALF_NORMALIZED)

    # Find Chroma
    C = (1 - abs(2 * L - 1)) * S
    # Find a point (R1, G1, B1) along the bottom three faces of the RGB cube, with the same hue and chroma
    # as our color (using the intermediate value X for the second largest component of this color)
    X = C * (1 - abs((H / 60) % 2 - 1)) # 60 degrees
    m = L - C / 2

    if 0 <= H < 60:
        R, G, B = C, X, 0
    elif 60 <= H < 120:
        R, G, B = X, C, 0
    elif 120 <= H < 180:
        R, G, B = 0, C, X
    elif 180 <= H < 240:
        R, G, B = 0, X, C
    elif 240 <= H < 300:
        R, G, B = X, 0, C
    elif 300 <= H < 360:
        R, G, B = C, 0, X

    # Match lightness
    R, G, B = R + m, G + m, B + m

    return ih.return_rgb((R, G, B), normalized_input=True, depth=depth, output=output)


def rgb_to_hsv(*color: Color, depth: int = 8, output: HueOut = HueOut.ROUND) -> Color_out_hsw:
    """### Takes an RGB color and returns its HSV (Travis) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (int | float | str | tuple | list): String "add1c7", "#effec7", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, V) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, V) where the values are H in range 0-359, SV in range 0-1
        *     round returns a tuple(H, S, V) where the values are integers. H in range 0-359, SV in range 0-100
        *     direct returns a tuple(H, S, V) where the values are floats. H in range 0-359, SV in range 0-100
        *     In any invalid case the "direct" approach will be returned

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    Returns:
        tuple[int, int, int] | tuple[float, float, float] | tuple[int, float, float]: Hue, Saturation, Value
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True, depth=depth)

    # Get the minimum and maximum of the channels and their delta
    Cmax = max(R, G, B)
    Cmin = min(R, G, B)
    delta = Cmax - Cmin

    # Find Saturation and Value
    S = 0 if Cmax == 0 else (delta / Cmax) * 100
    V = Cmax * 100

    # If all elements have the same values, then the color is in the grayscale.
    if Cmax == Cmin:
        return ih.return_hsw((0.0, 0.0, V), output=output)

    # Find Hue
    H = cu.get_hue(R, G, B)

    # H (degrees), S (%), V (%)
    return ih.return_hsw((H, S, V), output=output)


def hsv_to_rgb(*HSV: int | float | tuple | list, depth: int = 8, output: RGBOut = RGBOut.ROUND):
    """### Converts HSV values to RGB
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSV` (int | float | tuple | list): Hue, Saturation, Value either H in int range 0-360, SV range 0-100, \
            float range 0-1 or H in int range 0-359, SV in float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffee
        *     hexp returns a hex string color in the form of #decaff
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    if depth % 1 != 0:
        raise ValueError("Depth value must be an integer number passed either as int or float")

    # Check lavues integrity
    H, S, V = ih.check_hsw(HSV, output=HueOut.NORMALIZED)

    # If all elements have the same values, then the color is in the grayscale
    if S == 0:
        return ih.return_rgb((V, V, V), normalized_input=True, depth=depth, output=output)

    # Find primary and secondary color on the color wheel (Smith's hexcone model).
    # Smith, "Color Gamut Transform Pairs", SIGGRAPH 1978: http://alvyray.com/Papers/CG/color78.pdf
    # Smith & Lyons, "HWB", JGT 1996: http://alvyray.com/Papers/CG/HWB_JGTv208.pdf
    primary_color = int(H * 6) % 6  # Red, Green, Blue
    secondary_color = H * 6 - primary_color  # Cyan, Magenta, Yellow
    # Calculate R, G, B Values
    a = (1 - S) * V
    b = (1 - S * secondary_color) * V
    c = (1 - S * (1 - secondary_color)) * V

    if primary_color == 0:  # Red
        R, G, B = V, c, a
    elif primary_color == 1:  # Yellow
        R, G, B = b, V, a
    elif primary_color == 2:  # Green
        R, G, B = a, V, c
    elif primary_color == 3:  # Cyan
        R, G, B = a, b, V
    elif primary_color == 4:  # Blue
        R, G, B = c, a, V
    elif primary_color == 5:  # Magenta
        R, G, B = V, a, b

    return ih.return_rgb((R, G, B), normalized_input=True, output=output, depth=depth)


def hsv_to_hsl(*HSV: int | float | tuple | list, output: HueOut = HueOut.ROUND):
    """### Convert HSV values to HSL
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSV` (int | float | tuple | list): Hue, Saturation, Value either H in int range 0-359, SV range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, L) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, L) where the values are H in range 0-359, SL in range 0-1
        *     round returns a tuple(H, S, L) where the values are integers. H in range 0-359, SL in range 0-100
        *     direct returns a tuple(H, S, L) where the values are floats. H in range 0-359, SL in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        tuple[int, int, int] | tuple[float, float, float] | tuple[int, float, float]: Hue, Saturation, Lightness
    """
    # Check values integrity
    H, S, V = ih.check_hsw(HSV, output=HueOut.NORMALIZED)

    # Find Lightness
    L = ((1/2) * V) * (2 - S)
    # Find Saturation for HSL using Saturation from HSV. Black (L = 0) and white (L = 1) are grey. Joblove
    # & Greenberg (SIGGRAPH 1978) leave their saturation undefined: https://doi.org/10.1145/965139.807362
    # CSS Color 4, 7.2 (rgbToHsl) sets it to 0: https://www.w3.org/TR/css-color-4/#rgb-to-hsl
    S = 0.0 if L in (0, 1) else (V * S) / (1 - abs(2 * L - 1))

    return ih.return_hsw((H, S, L), normalized_input=True, output=output)


def hsl_to_hsv(*HSL: int | float | tuple | list, output: HueOut = HueOut.ROUND):
    """### Convert HSL to HSV values
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSL` (int | float | tuple | list): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, V) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, V) where the values are H in range 0-359, SV in range 0-1
        *     round returns a tuple(H, S, V) where the values are integers. H in range 0-359, SV in range 0-100
        *     direct returns a tuple(H, S, V) where the values are floats. H in range 0-359, SV in range 0-100
        *     In any invalid case the "direct" approach will be returned

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    Returns:
        tuple[int, int, int] | tuple[float, float, float] | tuple[int, float, float]: Hue, Saturation, Value
    """
    # Check values integrity
    H, S, L = ih.check_hsw(HSL, output=HueOut.NORMALIZED)

    # Find Value
    V = ((2 * L) + S * (1 - abs(2 * L - 1))) / 2
    # Find Saturation for HSV using Saturation from HSL. Black (V = 0) is grey,
    # so its saturation is 0, as in Smith & Lyons' RGB_to_HSV (see hsv_to_rgb)
    S = 0.0 if V == 0 else (2 * (V - L)) / V

    return ih.return_hsw((H, S, V), normalized_input=True, output=output)


def rgb_to_hsi(*color: int | float | str | tuple | list, depth: int = 8, output: HueOut = HueOut.ROUND):
    """### Takes an RGB color and returns its HSI (Hue Saturation Intensity) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (int | float | str | tuple | list): String "dec0de", "#0ff1ce", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, I) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, I) where the values are H in range 0-359, SI in range 0-1
        *     round returns a tuple(H, S, I) where the values are integers. H in range 0-359, SI in range 0-100
        *     direct returns a tuple(H, S, I) where the values are floats. H in range 0-359, SI in range 0-100
        *     In any invalid case the "direct" approach will be returned

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    Returns:
        tuple[int, int, int] | tuple[float, float, float] | tuple[int, float, float]: Hue, Saturation, Intensity
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True, depth=depth)

    # Find Hue, Saturation, Intensity
    I = (R + G + B) / 3
    S = 1 - 3 / (R + G + B) * min(R, G, B) if I > 0 else 0.0
    H = cu.get_hue(R, G, B, depth=depth, output=ScaleOut.NORMALIZED)

    return ih.return_hsw((H, S, I), normalized_input=True, output=output)


def hsi_to_rgb(*HSI: int | float | tuple | list, depth: int = 8, output: RGBOut = RGBOut.ROUND):
    """### Converts HSI values to RGB
    #### Reference: https://en.wikipedia.org/wiki/HSL_and_HSV#HSI_to_RGB

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (int | float | tuple | list): Hue, Saturation, Intensity either H in int range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    if depth % 1 != 0:
        raise ValueError("Depth value must be an integer number passed either as int or float")

    # Check values integrity
    H, S, I = ih.check_hsw(HSI, output=HueOut.NORMALIZED)

    H *= 6  # Get primary color
    Z = 1 - abs(H % 2 - 1)
    C = (3 * I * S) / (1 + Z) # Get Chroma
    X = C * Z

    if 0 <= H <= 1:
        R, G, B = C, X, 0
    elif 1 <= H <= 2:
        R, G, B = X, C, 0
    elif 2 <= H <= 3:
        R, G, B = 0, C, X
    elif 3 <= H <= 4:
        R, G, B = 0, X, C
    elif 4 <= H <= 5:
        R, G, B = X, 0, C
    elif 5 <= H <= 6:
        R, G, B = C, 0, X
    else:
        raise ValueError("The calculated value for Hue is out of range!")

    # Calculate R, G, B
    m = I * (1 - S)
    R, G, B = R + m, G + m, B + m

    return ih.return_rgb((R, G, B), normalized_input=True, depth=depth, output=output)


def rgb_to_hsp(*color: int | float | str | tuple | list, depth: int = 8, output: HueOut = HueOut.ROUND):
    """### Takes an sRGB color and returns its HSP (Hue, Saturation, Perceived brightness) representation.
    #### This is not an actual color representation! The Hue and Saturation are being calculated the same  \
            way as in HSV. The perceived brightness is being calculated using the Weighted Euclidean Norm of the R, G, B

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (int | float | str | tuple | list): String "c0ffed", "#dec1de", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, P) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, P) where the values are H in range 0-359, SP in range 0-1
        *     round returns a tuple(H, S, P) where the values are integers. H in range 0-359, SP in range 0-100
        *     direct returns a tuple(H, S, P) where the values are floats. H in range 0-359, SP in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    Reference: http://alienryderflex.com/hsp.html

    ### Returns:
        tuple[int, int, int] | tuple[float, float, float] | tuple[int, float, float]: Hue, Saturation, Perceived brightness
    """
    # Check color integrity
    R, G, B = ih.check_color(color, depth=depth, normalized=True)

    # Calculate Weighted Euclidean Norm of the R, G, B Vector (Perceived brightness)
    P = (0.299 * R * R + 0.587 * G * G + 0.114 * B * B) ** 0.5

    # Check if color is in grayscale.
    if R == G == B:
        return ih.return_hsw((0.0, 0.0, P), normalized_input=True, output=output)

    # Get Hue and Saturation
    H = cu.get_hue(R, G, B, depth=depth, output=ScaleOut.NORMALIZED)
    S = (max(R, G, B) - min(R, G, B)) / max(R, G, B)

    return ih.return_hsw((H, S, P), normalized_input=True, output=output)


def hsp_to_rgb(*HSP: int | float | tuple | list, depth: int = 8, output: RGBOut = RGBOut.ROUND):
    """### Takes an HSP color and returns RGB values.

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (int | float | str | tuple | list): String "add1c7", "#effec7", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffee
        *     hexp returns a hex string color in the form of #decaff
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    Reference: http://alienryderflex.com/hsp.html
    ITU BT.601 / Rec. 601

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    if depth % 1 != 0:
        raise ValueError("Depth value must be an integer number passed either as int or float")

    # Check values integrity
    H, S, P = ih.check_hsw(HSP, output=HueOut.NORMALIZED)

    def wrap(HSP: tuple | list, c1: float, c2: float, c3: float, S1: bool):
        """### This is an internal helper function for the hsp_to_rgb function to lift off some of the calculations.
        c1, c2, c3 - Pr, Pg, Pb in different order

        ### Args:
            `HSP` (tuple | list): Hue, Saturation, Perceived brightness in range 0-1
            `c1` (float): Constant. Either 0.299, 0.587 or 0.114
            `c2` (float): Constant. Either 0.299, 0.587 or 0.114
            `c3` (float): Constant. Either 0.299, 0.587 or 0.114
            `S1` (bool): Whether S (Saturation) is 1 (100%). Defaults to False

        ### Returns:
            tuple[float, float, float]: R, G, B values in different order depending on the constants.
        """
        if S1:
            ch1 = (HSP[2] ** 2 / (c1 + c2 * HSP[0] ** 2)) ** 0.5
            ch2 = ch1 * HSP[0]
            ch3 = 0.0
            return ch3, ch1, ch2

        min_over_max = 1 - HSP[1]
        part = 1 + HSP[0] * (1 / min_over_max - 1)
        ch1 = HSP[2] / (c1 / min_over_max ** 2 + c2 * part ** 2 + c3) ** 0.5
        ch2 = ch1 / min_over_max
        ch3 = ch1 + HSP[0] * (ch2 - ch1)
        return ch1, ch2, ch3

    # Get weights constants
    Pr, Pg, Pb = 0.299, 0.587, 0.114

    # Calculate R, G, B based on the Hue
    if H < 1 / 6:  # R > G > B
        H = 6 * H
        B, R, G = wrap((H, S, P), Pr, Pg, Pb, S >= 1)
    elif H < 2 / 6:  # G > R > B
        H = 6 * (-H + 2 / 6)
        B, G, R = wrap((H, S, P), Pg, Pr, Pb, S >= 1)
    elif H < 3 / 6:  # G > B > R
        H = 6 * (H - 2 / 6)
        R, G, B = wrap((H, S, P), Pg, Pb, Pr, S >= 1)
    elif H < 4 / 6:  # B > G > R
        H = 6 * (-H + 4 / 6)
        R, B, G = wrap((H, S, P), Pb, Pg, Pr, S >= 1)
    elif H < 5 / 6:  # B > R > G
        H = 6 * (H - 4 / 6)
        G, B, R = wrap((H, S, P), Pb, Pr, Pg, S >= 1)
    else:            # R > B > G
        H = 6 * (-H + 1)
        G, R, B = wrap((H, S, P), Pr, Pb, Pg, S >= 1)

    return ih.return_rgb((R, G, B), depth=depth, normalized_input=True, output=output)


def rgb_to_hcl( *color: Color, gamma: int | float = 3, Y0: int | float = 100, depth: int = 8, output: HueOut = HueOut.DIRECT):
    """### Takes an RGB color and returns its HCL (Hue, Chroma, Luminance) representation \
    according to Sarifuddin and Missaoui (2005) method.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "c0ffee", "#decaff", consecutive values either int in range 0-255
                or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `gamma` (int, optional): Non-linear lightness exponent matching Lightness. Defaults to 3.
        `Y0` (int, optional): White reference luminance. Defaults to 100.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, C, L) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, C, L) where the values are H in range 0-359, CL in range 0-1
        *     round returns a tuple(H, C, L) where the values are integers. H in range 0-359, CL depend on gamma and Y0
        *     direct returns a tuple(H, C, L) where the values are floats. H in range 0-359, CL depend on gamma and Y0
        *     In any invalid case the "direct" approach will be used

    - Reference https://en.wikipedia.org/wiki/HCL_color_space
    - Reference https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
    - Reference (the author's code) https://www.mathworks.com/matlabcentral/fileexchange/133897-rgb2hcl

    #### N/B: This is Sarifuddin & Missaoui's HCL, calculated directly from RGB. It isn't CIE LCh(uv) or \
        LCh(ab), the polar forms of CIELUV and CIELAB, which some libraries also call HCL.

    ### Returns:
        tuple(Hue (degrees), Chroma, Luminance)

    #### N/B : Don't compare the results with the colour science library! While the formula is the same, their return \
        value for Hue is in radians ~[-pi, pi] while this one is in degrees [0, 359]
    """
    # Check color integrity
    if output in {HueOut.NORMALIZED, HueOut.HALF_NORMALIZED}:
        R, G, B = ih.check_color(color, depth=depth, normalized=True)
    else:
        R, G, B = ih.check_color(color, depth=depth, round_output=False)

    # Equation numbers are from Sarifuddin & Missaoui (2005), linked in the docstring
    min_ = min(R, G, B)
    max_ = max(R, G, B)
    # Q = e^(alpha * gamma) with alpha = Min / Max / Y0 (eq. 1). Greys use it too: the paper puts
    # white's L at 135. Only black (Max = 0) needs a value; any alpha gives it L = C = 0.
    alpha = 0 if max_ == 0 else (min_ / max_) / Y0
    Q = exp(alpha * gamma)

    # Eq. 3. For R == G the angle is atan(+-inf) = +-90 degrees. Greys have no hue and get 0.
    if R != G:
        H = atan((G - B) / (R - G))
    else:
        H = 0 if G == B else copysign(pi / 2, G - B)

    # To allow hue values to vary in a larger interval going from -180 to 180 degrees (eq. 5). The paper
    # prints 3/4 H - 180 for the last case. The author's own RGB2HCL code uses 2/3 H - pi, which joins
    # up with blue at -120 degrees: https://www.mathworks.com/matlabcentral/fileexchange/133897-rgb2hcl
    if R < G:
        H = 2/3 * H - pi if G < B else pi + 4/3 * H
    else:
        H = 4/3 * H if G < B else 2/3 * H
    # 0-360 degrees like the other hue outputs: red 0, yellow 60, green 120, cyan 180, blue 240,
    # magenta 300 (the paper's figure 3-d). A tiny negative angle gives 360.0, which is 0.
    H = degrees(H) % 360
    H = 0.0 if H == 360 else H

    C = Q/3 * (abs(R - G) + abs(G - B) + abs(B - R))
    # Eq. 1 prints (1 - Q), but the paper's own range for Max = 255 (L from 128 to 135) needs (Q - 1),
    # which is also what the author's RGB2HCL code uses.
    L = (Q * max_ + (Q - 1) * min_) / 2

    # if min_ == 0 and 0 < max_ < 256:
        # 0 < L <= 128
    # if max_ == 255 and 0 < min_  < 255:
        # if gamma == 1:
            # 128 < L <= 130
        # elif gamma == 10:
            # 128 < L <= 154.5
        # elif gamma == 30:
            # 128 < L <= 216.5

    match output:
        case HueOut.ROUND:
            return round(H) % 360, round(C), round(L)
        case HueOut.NORMALIZED:
            return H/360, C, L
        case HueOut.HALF_NORMALIZED:
            return H, C, L
        case HueOut.DIRECT:
            return H, C, L
        case _:
            raise TypeError("Wrong output type!")


def hcl_to_rgb(
    *HCL: int | float | tuple | list,
    gamma: int | float = 3,
    Y0: int | float = 100,
    exact: bool = True,
    depth: int = 8,
    big_float: bool = True,
    output: RGBOut = RGBOut.ROUND):
    """### Takes an HCL color (Sarifuddin and Missaoui (2005) method) and returns its RGB representation.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HCL` (int | float | tuple | list): Hue, Chroma, Luminance either H in int range 0-359, CL range 0-255, \
                H in int range 0-359, CL float in range 0-1 or floats range 0-1 or a tuple/list with the same values.
        `gamma` (int, optional): Non-linear lightness exponent matching Lightness. Defaults to 3.
        `Y0` (int, optional): White reference luminance. Defaults to 100.
        `exact` (bool, optional): Whether to find Q exactly (RGB -> HCL -> RGB returns the same color to \
            within 1e-12). False uses the author's one-step estimate, which takes about 40% less time but is \
            off by up to 0.055 of an 8-bit code. Defaults to True.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    - Reference https://en.wikipedia.org/wiki/HCL_color_space
    - Reference https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
    - Reference (the author's code) https://www.mathworks.com/matlabcentral/fileexchange/133902-hcl2rgb

    #### N/B: This is Sarifuddin & Missaoui's HCL, calculated directly from RGB. It isn't CIE LCh(uv) or \
        LCh(ab), the polar forms of CIELUV and CIELAB, which some libraries also call HCL.

    ### Returns:
        tuple(Hue, Chroma, Luminance)
    """
    H, C, L = ih.check_hcl(HCL, big_float=big_float)

    # Black: 3C / 4L would be 0 / 0
    if L == 0:
        return ih.return_rgb((0.0, 0.0, 0.0), normalized_input=True, depth=depth, output=output)

    # The paper gives no inverse. These are the equations of the author's HCL2RGB code (linked in the
    # docstring), which colour-science's HCL_to_RGB also uses.
    # Min and Max follow exactly from eq. 1 and 2 once Q is known, but Q = e^(gamma * Min / (Max * Y0))
    # depends on them. The author estimates Min / Max as 1 - 3C / 4L, which is exact only for Q = 1
    # (off by up to 0.055 of an 8-bit code). With `exact`, iterate from that estimate to the exact Q.
    # With the defaults it takes at most 7 steps (12 for gamma = 30).
    Q = exp((1 - (3*C) / (4*L)) * gamma/Y0)
    for _ in range(100 if exact else 1):
        min_ = (4*L - 3*C) / (4*Q - 2)
        max_ = min_ + (3*C) / (2*Q)
        Q_next = exp(min_ / max_ * gamma/Y0)
        if abs(Q_next - Q) <= 1e-15:
            break
        Q = Q_next

    # Six 60 degree sectors of H, in radians (-pi < H <= pi)
    if 0 <= H <= radians(60):
        R = max_
        G = (max_ * (tan(3/2 * H)) + min_) / (1 + tan(3/2 * H))
        B = min_
    elif radians(60) < H <= radians(120):
        R = (max_ * (1 + tan(3/4 * (H - pi))) - min_) / tan(3/4 * (H - pi))
        G = max_
        B = min_
    elif radians(120) < H <= pi: # radians(180)
        R = min_
        G = max_
        B = max_ * (1 + tan(3/4 * (H - pi))) - min_ * tan(3/4 * (H - pi))
    elif radians(-60) <= H < 0:
        R = max_
        G = min_
        B = min_ * (1 + tan(3/4 * H)) - max_ * tan(3/4 * H)
    elif radians(-120) <= H < radians(-60):
        a, b = (min_ * (1 + tan(3/4 * H)) - max_), tan(3/4 * H)
        R = 0 if b == 0 else a / b
        G = min_
        B = max_
    else:   # -pi < H < radians(-120)
        R = min_
        G = (min_ * (tan(3/2 * (H + pi))) + max_) / (1 + tan(3/2 * (H + pi)))
        B = max_

    return ih.return_rgb((R, G, B), normalized_input=True, depth=depth, output=output)


def rgb_to_ihls(*color: Color, depth: int = 8, output: HueOut = HueOut.ROUND):
    """### Takes an RGB color and returns its IHLS (Improved Hue, Luminance, Saturation) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "dec0de", "#0ff1ce", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)

        `output` (HueOut, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, Y, S) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, Y, S) where the values are H in range 0-359, YS in range 0-1
        *     round returns a tuple(H, Y, S) where the values are integers. H in range 0-359, YS in range 0-100
        *     direct returns a tuple(H, Y, S) where the values are floats. H in range 0-359, YS in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    Reference 1 https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
    Reference 2 https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf

    ### Returns:
        tuple[int, int, int] | tuple[float, float, float] | tuple[int, float, float]: Hue (degrees), Lightness,  Saturation

    #### N/B: The Hue value is slightly different than the one in the standard conversion to HSL/HSV/HSI and the get_hue
        function. In most cases the rounded value is the same but sometimes there's a difference.
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True, depth=depth)

    Y, C1, C2 = ih.MATRIX_RGB_TO_YC1C2 @ (R, G, B)
    C = sqrt(C1**2 + C2**2)
    C1C = 0 if C == 0 else C1 / C
    # Greys (C = 0) have no hue and get 0. C1 = 0 with C > 0 is a real angle: acos(0) = 90 degrees.
    acos_C1_C2 = 0 if C == 0 else acos(C1C)

    H = pi*2 - acos_C1_C2 if C2 > 0 else acos_C1_C2
    S = max(R, G, B) - min(R, G, B)

    #+ Alternative calculation method with similar results:
    # Reference https://academicjournals.org/journal/SRE/article-full-text-pdf/770C53228330
    # H = cu.get_hue(R, G, B, depth=depth)
    # Y = (0.213*R + 0.715*G + 0.072 * B) * 100
    # S = (max(R, G, B) - min(R, G, B)) * 100

    return ih.return_hsw((degrees(H), Y*100, S*100), output=output)


def ihls_to_rgb(*HYS: int | float | tuple | list, depth: int = 8, output: RGBOut = RGBOut.ROUND):
    """### Converts IHLS (Improved Hue, Luminance, Saturation) values to RGB
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HYS` (int | float | tuple | list): Hue, Luminance, Saturation in either int range H 0-360, LS range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int, optional): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    Reference 1 https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
    Reference 2 https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    # Check values integrity
    H, Y, S = ih.check_hsw(HYS, output=HueOut.HALF_NORMALIZED)
    H = radians(H)

    k = H // (pi/3)
    Hs = H - k * (pi/3)
    C = sqrt(3) * S / (2 * sin(2 * (pi/3) - Hs))
    C1 = C * cos(H)
    C2 = -C * sin(H)

    RGB = ih.MATRIX_YC1C2_TO_RGB @ (Y, C1, C2)
    return ih.return_rgb(RGB, normalized_input=True, depth=depth, output=output)


def rgb_to_xyz(
    *color: str | tuple | list, # TODO: Check if it works with int, int, int (direct, no list/tuple)
    illuminant: str = "D65",
    observer: int | float | str = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    output: ScaleOut = ScaleOut.DIRECT) -> tuple[int, int, int] | tuple[float, float, float]:
    """### Takes an 8-bit sRGB color and returns its XYZ values (where Y is Luminance)

    ### Args:
        `color` (str | tuple | list): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `illuminant` (str): The illuminant for the output XYZ values. Defaults to "D65"
        `observer` (str | int | float): The observer angle for the illuminant of the XYZ values. Defaults to "2"
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `output` (ScaleOut, optional): Either "normalized", "round" or "direct"
        * normalized returns a tuple(X, Y, Z) where the values are floats in range 0-1
        * round returns a tuple(X, Y, Z) where the values are integers in range 0-100
        * direct returns a tuple(X, Y, Z) where the values are floats in range 0-100
        * In any invalid case the "direct" approach will be returned

    ### Illuminants | Lighting type:

        `A`   : Incandescent/tungsten
        `B`   : Old direct sunlight at noon
        `C`   : Old daylight
        `D50` : ICC profile PCS. Used for printing and used by Photoshop.
        `D55` : Mid-morning daylight
        `D65` : Daylight, sRGB, Adobe RGB. Simulates noon daylight with correlated color temperature of 6504 K.
        `D75` : North sky daylight
        `E`   : Equal energy
        `FL1` : Daylight Fluorescent
        `FL2` : Cool fluorescent
        `FL3` : White Fluorescent
        `FL4` : Warm White Fluorescent
        `FL5` : Daylight Fluorescent
        `FL6` : Lite White Fluorescent
        `FL7` : Daylight fluorescent, D65 simulator
        `FL8` : Sylvania F40, D50 simulator
        `FL9` : Cool White Fluorescent
        `FL10`: Ultralume 50, Philips TL85
        `FL11`: Ultralume 40, Philips TL84
        `FL12`: Ultralume 30, Philips TL83
        `CIE D65`, `ICC D50`: D65 and D50 exactly as printed by CIE 015:2018 and ICC.1:2022
        `CSS D50`: D50 as CSS Color 4 defines it (2° only)
        `ACES`, `DCI-P3`, `BLACKMAGIC WIDE GAMUT`: White points of those color spaces (2° only)

    ### Observers can either be `2`° or `10`°
    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see
    `xyz.estimate_10_degrees`).

    ### Available adaptation matrices (Adaptation members):
        * XYZ_SCALING
        * BRADFORD      >>> The default. Recommended by the ICC.
        * VON_KRIES
        * FAIRCHILD
        * CAT02
        * SHARP
        * CMCCAT2000
        * CAT02_BRILL2008
        * CAT16
        * BIANCO2010
        * PC_BIANCO2010
        * HUNT_POINTER_ESTEVEZ

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        tuple[float, float, float] | tuple[int, int, int]: XYZ
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True)
    # Refine arguments to be the correct type and form
    illuminant, observer, _, adaptation, _ = xyz.refine_args(
        illuminant=illuminant, observer=observer, adaptation=adaptation)

    # Convert sRGB to Linear RGB
    R, G, B = tf.srgb((R, G, B), decode=True)

    # The sRGB matrix (D65, 2°), adapted to the illuminant and observer. The same matrix (inverted)
    # is used by xyz_to_rgb and xyz_to_rgb_alt, so the round trips are exact (see xyz.working_space_matrix).
    matrix = xyz.working_space_matrix("SRGB", illuminant, observer, adaptation)

    # Get the dot product of the matrix and the RGB colors
    X, Y, Z = ((R * matrix[i][0]) + (G * matrix[i][1]) + (B * matrix[i][2]) for i in range(3))

    match output:
        case ScaleOut.ROUND:
            return round(X*100), round(Y*100), round(Z*100)
        case ScaleOut.NORMALIZED:
            return X, Y, Z
        case ScaleOut.DIRECT:
            return X*100, Y*100, Z*100
        case _:
            raise TypeError("Wrong output type!")


def rgb_to_xyz_alt(
    *color: str | tuple | list, # TODO: Check if it works with int, int, int (direct, no list/tuple)
    illuminant: str = "D65",
    observer: str | int | int = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    color_space: str = "sRGB",
    output: ScaleOut = ScaleOut.DIRECT,
    **kwargs) -> tuple[int, int, int] | tuple[float, float, float]:
    """### Takes an 8-bit sRGB color and returns its XYZ values (where Y is Luminance)

    #### This is an alternative way to convert from sRGB to XYZ color. The output of both methods \
        is roughly the same. It's the input that's different. The original function assumes the \
            input color is in sRGB space. This one allows for specifying a different input color space.

    ### Args:
        `color` (str | tuple | list): String "decade", "#facade", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `illuminant` (str): The illuminant for the output XYZ values. Defaults to "D65"
        `observer` (str | int | float): The observer angle for the illuminant of the XYZ values. Defaults to "2"
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (str): The color space of the input R, G, B values.
        `output` (ScaleOut, optional): Either "normalized", "round" or "direct"
        * normalized returns a tuple(X, Y, Z) where the values are floats in range 0-1
        * round returns a tuple(X, Y, Z) where the values are integers in range 0-100
        * direct returns a tuple(X, Y, Z) where the values are floats in range 0-100
        * In any invalid case the "direct" approach will be returned

        `kwargs`: Additional arguments to pass to the transfer function of the given color space. Refer to
            the transfer_functions module to get the needed arguments for the specific color space

    ### Illuminants | Lighting type:

        `A`   : Incandescent/tungsten
        `B`   : Old direct sunlight at noon
        `C`   : Old daylight
        `D50` : ICC profile PCS. Used for printing and used by Photoshop.
        `D55` : Mid-morning daylight
        `D65` : Daylight, sRGB, Adobe RGB. Simulates noon daylight with correlated color temperature of 6504 K.
        `D75` : North sky daylight
        `E`   : Equal energy
        `FL1` : Daylight Fluorescent
        `FL2` : Cool fluorescent
        `FL3` : White Fluorescent
        `FL4` : Warm White Fluorescent
        `FL5` : Daylight Fluorescent
        `FL6` : Lite White Fluorescent
        `FL7` : Daylight fluorescent, D65 simulator
        `FL8` : Sylvania F40, D50 simulator
        `FL9` : Cool White Fluorescent
        `FL10`: Ultralume 50, Philips TL85
        `FL11`: Ultralume 40, Philips TL84
        `FL12`: Ultralume 30, Philips TL83
        `CIE D65`, `ICC D50`: D65 and D50 exactly as printed by CIE 015:2018 and ICC.1:2022
        `CSS D50`: D50 as CSS Color 4 defines it (2° only)
        `ACES`, `DCI-P3`, `BLACKMAGIC WIDE GAMUT`: White points of those color spaces (2° only)

    ### Observers can either be `2`° or `10`°
    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see
    `xyz.estimate_10_degrees`).

    ### Available adaptation matrices (Adaptation members):
        * XYZ_SCALING
        * BRADFORD      >>> The default. Recommended by the ICC.
        * VON_KRIES
        * FAIRCHILD
        * CAT02
        * SHARP
        * CMCCAT2000
        * CAT02_BRILL2008
        * CAT16
        * BIANCO2010
        * PC_BIANCO2010
        * HUNT_POINTER_ESTEVEZ

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        tuple[float, float, float] | tuple[int, int, int]: XYZ
    """

    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True)
    illuminant, observer, color_space, adaptation, _ = xyz.refine_args(
        illuminant=illuminant, observer=observer, color_space=color_space, adaptation=adaptation)

    # Convert to Linear RGB
    R, G, B = cs[color_space]["transfer function"]((R, G, B), decode=True, output=RGBOut.NORMALIZED, **kwargs)

    # Published matrix of the color space, adapted to the illuminant when needed
    matrix = xyz.working_space_matrix(color_space, illuminant, observer, adaptation)

    X, Y, Z = ((R * matrix[i][0]) + (G * matrix[i][1]) + (B * matrix[i][2]) for i in range(3))

    match output:
        case ScaleOut.ROUND:
            return round(X*100), round(Y*100), round(Z*100)
        case ScaleOut.NORMALIZED:
            return X, Y, Z
        case ScaleOut.DIRECT:
            return X*100, Y*100, Z*100
        case _:
            raise TypeError("Wrong output type!")


def xyz_to_rgb(
    *XYZ: int | float | tuple | list,
    big_float: bool = True,
    illuminant: str = "D65",
    observer: str | int | float = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    color_space: str = "sRGB",
    output: RGBOut = RGBOut.ROUND):
    """### Takes XYZ color and returns its sRGB values

    ### Args:
        `XYZ` (int, float, tuple, list): XYZ value in 3 consecutive int(0, 100), float(0, 100) or float(0, 1)  \
            or list/tuple containing the same
        `big_float` (bool, optional): Wether the input XYZ values are floats in range 0-100. Defaults to True.
        `illuminant` (str, optional): The illuminant of the input XYZ color. Defaults to 'D65'
        `observer` (int[2 | 10] | str, optional): The observer viewing angle - 2° (CIE 1931) or 10° (CIE 1964). Defaults to "2".
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (str, optional): The target color space in which the XYZ color will be converted. Defaults to sRGB.
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffed
        *     hexp returns a hex string color in the form of #dec1de
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Illuminants | Lighting type:

        `A`   : Incandescent/tungsten
        `B`   : Old direct sunlight at noon
        `C`   : Old daylight
        `D50` : ICC profile PCS `used for printing`
        `D55` : Mid-morning daylight
        `D65` : Daylight, sRGB, Adobe RGB. Simulates noon daylight with correlated color temperature of 6504 K.
        `D75` : North sky daylight
        `E`   : Equal energy
        `FL1` : Daylight Fluorescent
        `FL2` : Cool fluorescent
        `FL3` : White Fluorescent
        `FL4` : Warm White Fluorescent
        `FL5` : Daylight Fluorescent
        `FL6` : Lite White Fluorescent
        `FL7` : Daylight fluorescent, D65 simulator
        `FL8` : Sylvania F40, D50 simulator
        `FL9` : Cool White Fluorescent
        `FL10`: Ultralume 50, Philips TL85
        `FL11`: Ultralume 40, Philips TL84
        `FL12`: Ultralume 30, Philips TL83
        `CIE D65`, `ICC D50`: D65 and D50 exactly as printed by CIE 015:2018 and ICC.1:2022
        `CSS D50`: D50 as CSS Color 4 defines it (2° only)
        `ACES`, `DCI-P3`, `BLACKMAGIC WIDE GAMUT`: White points of those color spaces (2° only)

    ### Observers can either be `2`° or `10`°
    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see
    `xyz.estimate_10_degrees`).

    ### Available adaptation matrices (Adaptation members):
        * XYZ_SCALING
        * BRADFORD      >>> The default. Recommended by the ICC.
        * VON_KRIES
        * FAIRCHILD
        * CAT02
        * SHARP
        * CMCCAT2000
        * CAT02_BRILL2008
        * CAT16
        * BIANCO2010
        * PC_BIANCO2010
        * HUNT_POINTER_ESTEVEZ

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    # Refine arguments to be the correct type and form
    illuminant, observer, color_space, adaptation, _ = xyz.refine_args(
        illuminant=illuminant, observer=observer, color_space=color_space, adaptation=adaptation)

    # Check values integrity
    X, Y, Z = ih.check_xyz(XYZ, normalized=True, big_float=big_float)

    # Published matrix of the color space, adapted to the illuminant when needed
    matrix = xyz.working_space_matrix(color_space, illuminant, observer, adaptation, to_xyz=False)

    # Get the conversion matrix
    R, G, B = ((X * matrix[i][0]) + (Y * matrix[i][1]) + (Z * matrix[i][2]) for i in range(3))
    # R, G, B = matrix @ (X, Y, Z)
    # Clip out-of-gamut values (and float noise like 1.0000000000000009) to 0-1.
    R, G, B = [min(max(c, 0.0), 1.0) for c in (R, G, B)]

    # Apply gamma
    R, G, B = cs[color_space]["transfer function"]((R, G, B), output=RGBOut.NORMALIZED)

    return ih.return_rgb((R, G, B), normalized_input=True, output=output)


def xyz_to_rgb_alt(
    *XYZ: int | float | tuple | list,
    big_float: bool = True,
    illuminant: str = "D65",
    observer: int | float | str = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    output: RGBOut = RGBOut.ROUND) -> tuple:
    """### Takes XYZ color and returns its RGB values in the requested color space

    #### This is an alternative way to convert from XYZ to RGB color. The output of both methods \
        is roughly the same. It's the input that's different. The original function assumes the \
            output color is in sRGB space. This one allows for specifying a different input color space.

    ### Args:
        `XYZ` (int, float, tuple, list): XYZ value in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) or \
            list/tuple containing the same
        `big_float` (bool, optional): Wether the input XYZ values are floats in range 0-100. Defaults to True.
        `illuminant` (str, optional): The iluminant of the input XYZ color. Defaults to 'D65'
        `observer` (int[2 | 10] | str, optional): The observer viewing angle - 2° (CIE 1931) or 10° (CIE 1964). Defaults to None (2).
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of add1c7
        *     hexp returns a hex string color in the form of #effec7
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Illuminants | Lighting type:

        `A`   : Incandescent/tungsten
        `B`   : Old direct sunlight at noon
        `C`   : Old daylight
        `D50` : ICC profile PCS `used for printing`
        `D55` : Mid-morning daylight
        `D65` : Daylight, sRGB, Adobe RGB. Simulates noon daylight with correlated color temperature of 6504 K.
        `D75` : North sky daylight
        `E`   : Equal energy
        `FL1` : Daylight Fluorescent
        `FL2` : Cool fluorescent
        `FL3` : White Fluorescent
        `FL4` : Warm White Fluorescent
        `FL5` : Daylight Fluorescent
        `FL6` : Lite White Fluorescent
        `FL7` : Daylight fluorescent, D65 simulator
        `FL8` : Sylvania F40, D50 simulator
        `FL9` : Cool White Fluorescent
        `FL10`: Ultralume 50, Philips TL85
        `FL11`: Ultralume 40, Philips TL84
        `FL12`: Ultralume 30, Philips TL83
        `CIE D65`, `ICC D50`: D65 and D50 exactly as printed by CIE 015:2018 and ICC.1:2022
        `CSS D50`: D50 as CSS Color 4 defines it (2° only)
        `ACES`, `DCI-P3`, `BLACKMAGIC WIDE GAMUT`: White points of those color spaces (2° only)

    ### Color spaces:

        - NTSC-J
        - NTSC, MUSE
        - Apple RGB
        - PAL / SECAM
        - sRGB
        - scRGB
        - HDTV
        - Adobe RGB
        - M.A.C
        - NTSC-FCC
        - PAL-M
        - eciRGB
        - DCI-P3
        - Display P3
        - UHDTV
        - Wide Gamut
        - RIMM
        - ProPhoto (ROMM)
        - CIE RGB
        - CIE XYZ

    ### Observers can either be `2`° or `10`°
    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see
    `xyz.estimate_10_degrees`).

    ### Available adaptation matrices (Adaptation members):
        * XYZ_SCALING
        * BRADFORD      >>> The default. Recommended by the ICC.
        * VON_KRIES
        * FAIRCHILD
        * CAT02
        * SHARP
        * CMCCAT2000
        * CAT02_BRILL2008
        * CAT16
        * BIANCO2010
        * PC_BIANCO2010
        * HUNT_POINTER_ESTEVEZ

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    # Refine arguments to be the correct type and form
    illuminant, observer, _, adaptation, _ = xyz.refine_args(
        illuminant=illuminant, observer=observer, adaptation=adaptation)

    # Check values integrity
    X, Y, Z = ih.check_xyz(XYZ, normalized=True, big_float=big_float)

    # The inverse of the sRGB matrix (D65, 2°), adapted to the illuminant and observer. The same
    # matrix is used by rgb_to_xyz and rgb_to_xyz_alt, so the round trips are exact.
    matrix = xyz.working_space_matrix("SRGB", illuminant, observer, adaptation, to_xyz=False)

    # Apply matrix to the X, Y, Z values
    R, G, B = ((X * matrix[i][0]) + (Y * matrix[i][1]) + (Z * matrix[i][2]) for i in range(3))
    # Clip out-of-gamut values (and float noise like 1.0000000000000009) to 0-1.
    R, G, B = [min(max(c, 0.0), 1.0) for c in (R, G, B)]

    # Apply gamma
    R, G, B = tf.srgb((R, G, B), output=RGBOut.NORMALIZED)

    return ih.return_rgb((R, G, B), normalized_input=True, output=output)


def xyz_to_lab(
    *XYZ: int | float | tuple | list,
    big_float : bool = True,
    xyz_illuminant: str = "D65",
    lab_illuminant: str = "ICC D50",
    observer: str | int | float = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    round_: bool = False) -> tuple[int, int, int] | tuple[float, float, float]:
    """### Takes XYZ color and returns its CIE L*ab values

    ### Args:
        `XYZ` (int, float, tuple, list): XYZ color in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) or \
            list/tuple containing the same
        `big_float` (bool, optional): Wether the input XYZ values are floats in range 0-100. Defaults to True.
        `xyz_illuminant` (str, optional): The iluminant of the input XYZ color. Defaults to 'D65'
        `lab_illuminant` (str, optional): The iluminant of the output L*ab color. Defaults to 'ICC D50', \
            the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (int[2 | 10] | str, optional): The observer viewing angle - 2° (CIE 1931) or 10° (CIE 1964). Defaults to "2".
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `round_` (bool, optional): Returns rounded values as integers. Defaults to False.

    ### Illuminants | Lighting type:

        `A`   : Incandescent/tungsten
        `B`   : Old direct sunlight at noon
        `C`   : Old daylight
        `D50` : ICC profile PCS. Used for printing and used by Photoshop.
        `D55` : Mid-morning daylight
        `D65` : Daylight, sRGB, Adobe RGB. Simulates noon daylight with correlated color temperature of 6504 K.
        `D75` : North sky daylight
        `E`   : Equal energy
        `FL1` : Daylight Fluorescent
        `FL2` : Cool fluorescent
        `FL3` : White Fluorescent
        `FL4` : Warm White Fluorescent
        `FL5` : Daylight Fluorescent
        `FL6` : Lite White Fluorescent
        `FL7` : Daylight fluorescent, D65 simulator
        `FL8` : Sylvania F40, D50 simulator
        `FL9` : Cool White Fluorescent
        `FL10`: Ultralume 50, Philips TL85
        `FL11`: Ultralume 40, Philips TL84
        `FL12`: Ultralume 30, Philips TL83
        `CIE D65`, `ICC D50`: D65 and D50 exactly as printed by CIE 015:2018 and ICC.1:2022
        `CSS D50`: D50 as CSS Color 4 defines it (2° only)
        `ACES`, `DCI-P3`, `BLACKMAGIC WIDE GAMUT`: White points of those color spaces (2° only)

    ### Observers can either be `2`° or `10`°

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        tuple[int, int, int] | tuple[float, float, float]: L in range(0, 100), a* and b* with no fixed range
    """
    # Refine arguments to be the correct type and form
    xyz_illuminant, observer, *_ = xyz.refine_args(illuminant=xyz_illuminant, observer=observer)
    lab_illuminant = xyz.refine_args(illuminant=lab_illuminant, observer=observer)[0]

    # Check values integrity
    X, Y, Z = ih.check_xyz(XYZ, normalized=True, big_float=big_float)

    # Do chromatic adaptation if the output illuminant or observer aren't the same as the ones of the matrix
    if xyz_illuminant != lab_illuminant:
        X, Y, Z = xyz.apply_chromatic_adaptation((X, Y, Z), xyz_illuminant, lab_illuminant, observer, adaptation)

    # Calculate reference white
    X, Y, Z = (val / xyz.ILLUMINANTS[observer][lab_illuminant][i] for i, val in enumerate((X, Y, Z)))

    # Calculate function of X, Y, Z. That's f(x), f(y), f(z)
    X, Y, Z = (i ** (1/3) if i > CIE_E else ((CIE_K * i) + 16) / 116 for i in (X, Y, Z))
    # Alternative formula
    # X, Y, Z = (i ** (1/3) if i > CIE_E else (7.787 * i) + (16 / 116) for i in (X, Y, Z))
    # Alternative values
    # 7.787 is 841/108 or (1/3) * (29/6) ** 2 and 16 / 116 could be 4/29

    # Calculate L*ab based on functions
    L = (116 * Y) - 16
    A = 500 * (X - Y)
    B = 200 * (Y - Z)

    return (round(L), round(A), round(B)) if round_ else (L, A, B)


def lab_to_xyz(
    *LAB: tuple | list,
    lab_illuminant: str = "ICC D50",
    xyz_illuminant: str = "D65",
    observer: int | float | str = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    output: ScaleOut = ScaleOut.DIRECT) -> tuple[int, int, int] | tuple[float, float, float]:
    """### Converts CIE L*ab color ato XYZ.
    L* in range(0, 100), a* and b* with no fixed range

    ### Args:
        `LAB` (int, float, tuple, list): L*ab color in 3 consecutive int or float values in range
            L* (0, 100), a* and b* (no fixed range) or list/tuple containing the same values
        `lab_illuminant` (str, optional): The iluminant of the input L*ab color. Defaults to 'ICC D50', \
            the ICC PCS white used by Photoshop and other ICC applications.
        `xyz_illuminant` (str, optional): The iluminant of the output XYZ color. Defaults to 'D65'
        `observer` (int[2 | 10] | str, optional): The observer viewing angle - 2° (CIE 1931) or 10° (CIE 1964). Defaults to "2".
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `output` (ScaleOut, optional): Either "normalized", "round" or "direct"
        * normalized returns a tuple(X, Y, Z) where the values are floats in range 0-1
        * round returns a tuple(X, Y, Z) where the values are integers in range 0-100
        * direct returns a tuple(X, Y, Z) where the values are floats in range 0-100
        * In any invalid case the "direct" approach will be returned

    ### Return:
            tuple[int, int, int] | tuple[float, float, float]: X, Y, Z in range 0-100 or 0-1
    """
    # Check values integrity. a* and b* have no fixed range in CIELAB (CIE 015:2018, 8.2.1).
    if isinstance(LAB, (tuple, list)) and len(LAB) == 1:
        LAB = LAB[0]
    if not 0 <= LAB[0] <= 100:
        raise ValueError("L* must be in range(0, 100)")

    # Refine arguments to be the correct type and form
    xyz_illuminant, observer, *_ = xyz.refine_args(illuminant=xyz_illuminant, observer=observer)
    lab_illuminant = xyz.refine_args(illuminant=lab_illuminant, observer=observer)[0]

    # Calculate function of X, Y, Z. That's f(x), f(y), f(z)
    Y = (LAB[0] + 16) / 116
    X = LAB[1] / 500 + Y
    Z = Y - LAB[2] / 200
    # Inverse of CIE 015:2018, 8.2.1 with the exact constants, matching xyz_to_lab
    X, Y, Z = [i**3 if i**3 > CIE_E else (116 * i - 16) / CIE_K for i in (X, Y, Z)]
    # Reference with the rounded slope 7.787: http://www.easyrgb.com/en/math.php

    # Alternative: http://brucelindbloom.com/
    # X = X ** 3 if X ** 3 > CIE_E else (116 * X - 16) / CIE_K
    # Y = ((LAB[0] + 16) / 116) ** 3 if LAB[0] > CIE_E * CIE_K else LAB[0] / CIE_K
    # Z = Z ** 3 if Z ** 3 > CIE_E else (116 * Z - 16) / CIE_K

    # Alternative 2: https://en.wikipedia.org/wiki/CIELAB_color_space#RGB_and_CMYK_conversions
    # X, Y, Z = [i**3 if i > 6/29 else 3 * (6/29)**2 * (i - 4/29) for i in (X, Fy, Z)]

    # Calculate reference white
    X, Y, Z = (val * xyz.ILLUMINANTS[observer][lab_illuminant][i] for i, val in enumerate((X, Y, Z)))

    # Do chromatic adaptation if the output illuminant or observer aren't the same as the ones of the matrix
    if xyz_illuminant != lab_illuminant:
        X, Y, Z = xyz.apply_chromatic_adaptation((X, Y, Z), lab_illuminant, xyz_illuminant, observer, adaptation)

    match output:
        case ScaleOut.ROUND:
            return round(X*100), round(Y*100), round(Z*100)
        case ScaleOut.NORMALIZED:
            return X, Y, Z
        case ScaleOut.DIRECT:
            return X*100, Y*100, Z*100
        case _:
            raise TypeError("Wrong output type!")


def xyz_to_yxy(
    *XYZ: int | float | tuple | list,
    big_float: bool = True,
    illuminant: str = "D65",
    observer: str | int | float = "2",
    output: ScaleOut = ScaleOut.DIRECT) -> tuple[int, float, float] | tuple[float, float, float]:
    """### Converts XYZ color to Yxy

    #### x and y are chromaticity coordinates (fractions in range 0-1) in every output. Only Y follows \
        the output scale.

    ### Args:
        `XYZ` (int, float, tuple, list): XYZ values in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) or \
            list/tuple containing the same
        `big_float` (bool, optional): Wether the input XYZ values are floats in range 0-100. Defaults to True.
        `illuminant` (str, optional): The illuminant of the XYZ values. Only used for black (X = Y = Z = 0), \
            which has no chromaticity of its own and gets the x, y of this illuminant's white. Defaults to "D65".
        `observer` (str | int | float, optional): The observer for the illuminant's white. Defaults to "2".
        `output` (ScaleOut, optional): Either "normalized", "round" or "direct"
        * normalized returns a tuple(Y, x, y) where Y is a float in range 0-1
        * round returns a tuple(Y, x, y) where Y is an integer in range 0-100 and x, y aren't rounded
        * direct returns a tuple(Y, x, y) where Y is a float in range 0-100

    ### Returns:
        tuple[int, float, float] | tuple[float, float, float] : Yxy
    """
    X, Y, Z = ih.check_xyz(XYZ, big_float=big_float, normalized=True)
    illuminant, observer, *_ = xyz.refine_args(illuminant=illuminant, observer=observer)

    # x = X / (X + Y + Z) is undefined for black, so it gets the chromaticity of the reference white.
    # Xc, Yc, Zc are only for the chromaticity: Y stays as it is, since it's part of the output.
    Xc, Yc, Zc = X, Y, Z
    if X + Y + Z == 0:
        Xc, Yc, Zc = xyz.ILLUMINANTS[observer][illuminant]
    x, y = Xc / (Xc + Yc + Zc), Yc / (Xc + Yc + Zc)

    match output:
        case ScaleOut.ROUND:
            return round(Y*100), x, y
        case ScaleOut.NORMALIZED:
            return Y, x, y
        case ScaleOut.DIRECT:
            return Y*100, x, y
        case _:
            raise TypeError("Wrong output type!")


def yxy_to_xyz(
    *Yxy: int | float | tuple | list,
    big_float: bool = True,
    output: ScaleOut = ScaleOut.DIRECT) -> tuple[int, int, int] | tuple[float, float, float]:
    """### Converts Yxy color to XYZ

    ### Args:
        `Yxy` (int, float, tuple, list): Y as an int(0, 100), float(0, 100) or float(0, 1), and x, y as \
            chromaticity coordinates in range 0-1, in 3 consecutive values or a list/tuple containing the same
        `big_float` (bool, optional): Wether a float Y is in range 0-100 (an int Y always is). Defaults to True.
        `output` (ScaleOut, optional): Either "normalized", "round" or "direct"
        * normalized returns a tuple(X, Y, Z) where the values are floats in range 0-1
        * round returns a tuple(X, Y, Z) where the values are integers in range 0-100
        * direct returns a tuple(X, Y, Z) where the values are floats in range 0-100

    ### Returns:
        tuple[int, int, int] | tuple[float, float, float] : XYZ
    """
    Y, x, y = ih.check_yxy(Yxy, big_float=big_float)

    # y can only be 0 for black, where X = Y = Z = 0
    X, Z = (x * Y / y, (1 - x - y) * Y / y) if y else (0.0, 0.0)

    match output:
        case ScaleOut.ROUND:
            return round(X*100), round(Y*100), round(Z*100)
        case ScaleOut.NORMALIZED:
            return X, Y, Z
        case ScaleOut.DIRECT:
            return X*100, Y*100, Z*100
        case _:
            raise TypeError("Wrong output type!")


def rgb_to_cmyk(*color: Color, depth: int = 8, formula: CMYKFormula = CMYKFormula.MULTIPLICATIVE,
                normalized: bool = False) -> Color_out_seq:
    """### Takes a color and returns its CMYK (Cyan, Magenta, Yellow, Key) representation

    #### N/B: This is a device CMYK formula without color management. It works on the RGB values \
        directly, so no white point, inks or paper are involved. Color-managed applications \
        convert through an ICC output profile, so their results differ and depend on the output device.

    ### Args:
        `color` (int | float | str | tuple | list): String "c0ffee", "#decaff", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `formula` (CMYKFormula, optional): MULTIPLICATIVE or POSTSCRIPT (see CMYKFormula). Defaults to MULTIPLICATIVE.
        `normalized` (bool, optional): Returns the values in float range 0-1 instead of the default int range 0-100

    - Reference for POSTSCRIPT: Adobe PostScript Language Reference, 3rd edition, 7.2.3:
        https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
    - Reference for POSTSCRIPT: ISO 32000-1:2008 (PDF 1.7), 10.3.4:
        https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf

    ### Returns:
        tuple[int, int, int] | tuple[float, float, float]: Cyan, Magenta, Yellow, Key
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True, depth=depth)

    # Calculate the black key
    K = 1 - max(R, G, B)

    if formula == CMYKFormula.POSTSCRIPT:
        # PostScript Language Reference 7.2.3 and ISO 32000-1 10.3.4, with black generation and
        # undercolor removal equal to K. Their clamps to 0-1 never apply here: 0 <= 1 - R - K <= 1.
        C, M, Y = (1 - R) - K, (1 - G) - K, (1 - B) - K
    elif formula != CMYKFormula.MULTIPLICATIVE:
        raise TypeError("formula must be a CMYKFormula member!")
    # Black (K = 1) is all key: there's no color left for C, M and Y, and 1 - K would be 0
    elif K == 1:
        C = M = Y = 0.0
    else:
        # Calculate the cyan
        C = (1 - R - K) / (1 - K)

        # Calculate the magenta
        M = (1 - G - K) / (1 - K)

        # Calculate the yellow
        Y = (1 - B - K) / (1 - K)

    return (C, M, Y, K) if normalized else [round(i * 100) for i in (C, M, Y, K)]


def cmyk_to_rgb(*CMYK: Color_geo, formula: CMYKFormula = CMYKFormula.MULTIPLICATIVE, output: RGBOut = RGBOut.ROUND):
    """### Converts CMYK to RGB values

    #### N/B: This is a device CMYK formula without color management. It works on the CMYK values \
        directly, so no white point, inks or paper are involved. Color-managed applications \
        convert through an ICC output profile, so their results differ and depend on the output device.

    ### Args:
        `CMYK` (int | float | tuple | list): Consecutive values either int in range 0-100 or float in range 0-1 \
            or a CMYK list/tuple(C, M, Y, K) with the same values.
        `formula` (CMYKFormula, optional): MULTIPLICATIVE or POSTSCRIPT (see CMYKFormula). Defaults to MULTIPLICATIVE.
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of dec0de
        *     hexp returns a hex string color in the form of #0ff1ce
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    - Reference for POSTSCRIPT: Adobe PostScript Language Reference, 3rd edition, 7.2.4:
        https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
    - Reference for POSTSCRIPT: ISO 32000-1:2008 (PDF 1.7), 10.3.5:
        https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    # Check values integrity
    if len(CMYK) == 1:
        CMYK = CMYK[0]
    if len(CMYK) != 4:
        raise ValueError("Invalid CMYK input!")

    for elem in CMYK:
        if not isinstance(elem, (int, float)):
            raise TypeError("All elements should be either integers or floats!")

    # Normalized values: ints are percentages (0-100), floats are already normalized (0-1)
    if all(isinstance(i, int) for i in CMYK):
        C, M, Y, K = (i / 100 for i in CMYK)
    elif all(isinstance(i, float) for i in CMYK):
        C, M, Y, K = CMYK
    else:
        raise TypeError("All elements should be the same type: int (0-100) or float (0-1)!")
    if not all(0 <= i <= 1 for i in (C, M, Y, K)):
        raise ValueError("CMYK values must be in range 0-100 (int) or 0-1 (float)!")

    # Calculate R, G, B
    if formula == CMYKFormula.POSTSCRIPT:
        # PostScript Language Reference 7.2.4 and ISO 32000-1 10.3.5
        R, G, B = (1 - min(1, i + K) for i in (C, M, Y))
    elif formula == CMYKFormula.MULTIPLICATIVE:
        R = (1 - C) * (1 - K)
        G = (1 - M) * (1 - K)
        B = (1 - Y) * (1 - K)
    else:
        raise TypeError("formula must be a CMYKFormula member!")

    return ih.return_rgb((R, G, B), normalized_input=True, output=output)


def srgb_to_adobe_rgb(*color: Color, output: RGBOut = RGBOut.ROUND):
    """### Takes an sRGB color and returns its Adobe RGB representation

    ### Args:
        `color` (Color): String "decade", "#facade", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffed
        *     hexp returns a hex string color in the form of #dec1de
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True)
    # Convert RGB color to XYZ
    X, Y, Z = rgb_to_xyz(
        R, G, B, illuminant="D65", observer="2", adaptation=Adaptation.BRADFORD, output=ScaleOut.NORMALIZED)

    # Generate a conversion matrix for Adobe RGB
    matrix = xyz.working_space_matrix("ADOBE RGB", "D65", "2", Adaptation.BRADFORD, to_xyz=False)
    """matrix = (   # Wikipedia                         # Lindbloom
        ( 2.04159, -0.56501, -0.34473),  #  2.0413690 -0.5649464 -0.3446944
        (-0.96924,  1.87597,  0.04156),  # -0.9692660  1.8760108  0.0415560
        ( 0.01344, -0.11836,  1.01517))  #  0.0134474 -0.1183897  1.0154096"""

    # Apply conversion matrix
    R, G, B = ((X * matrix[i][0]) + (Y * matrix[i][1]) + (Z * matrix[i][2]) for i in range(3))

    # Apply gamma to get Adobe RGB
    R, G, B = (i **  (1 / (563/256)) if i > 0 else 0.0 for i in (R, G, B))

    return ih.return_rgb((R, G, B), normalized_input=True, output=output)


def adobe_rgb_to_srgb(*color: Color, output: RGBOut = RGBOut.ROUND):
    """### Takes an Adobe RGB color and returns its sRGB representation

    ### Args:
        `color` (Color): String "add1c7", "#effec7", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffee
        *     hexp returns a hex string color in the form of #decaff
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    # Convert to X, Y, Z and then to sRGB.
    X, Y, Z = adobe_rgb_to_xyz(*color, illuminant="D65", observer="2", adaptation=Adaptation.BRADFORD, output=ScaleOut.NORMALIZED)
    return xyz_to_rgb(X, Y, Z, illuminant="D65", observer="2", adaptation=Adaptation.BRADFORD, big_float=False, output=output)


def adobe_rgb_to_xyz(
    *color: str | tuple | list, # TODO: Check if it works with int, int, int (direct, no list/tuple)
    illuminant: str = "D65",
    observer: str | int | float = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    output: ScaleOut = ScaleOut.DIRECT) -> tuple | str:
    """### Takes an Adobe RGB color and returns its XYZ representation

    ### Args:
        `color` (int | float | str | tuple | list): String "dec0de", "#0ff1ce", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `illuminant` (str, optional): The iluminant of the output XYZ color. Defaults to 'D65'
        `observer` (str | int | float): The observer angle for the illuminant of the XYZ values. Defaults to "2"
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `output` (ScaleOut, optional): Either "normalized", "round" or "direct"
        * normalized returns a tuple(X, Y, Z) where the values are floats in range 0-1
        * round returns a tuple(X, Y, Z) where the values are integers in range 0-100
        * direct returns a tuple(X, Y, Z) where the values are floats in range 0-100
        * In any invalid case the "direct" approach will be returned

    ### Returns:
        tuple[int, int, int] | tuple[float, float, float]: X, Y, Z in range 0-100 | 0-1
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True)

    # Convert Adobe RGB to Linear RGB
    R, G, B = (i  ** (563/256) for i in (R, G, B))
    # Multiply by 100 to get actual XYZ values
    R, G, B = (i * 100 for i in (R, G, B))

    # Generate conversion matrix for Adobe RGB
    matrix = xyz.working_space_matrix("ADOBE RGB", illuminant, observer, adaptation)
    """matrix = (   # Wikipedia                      # Lindbloom
        (0.57667, 0.18556, 0.18823),  # 0.5767309  0.1855540  0.1881852
        (0.29734, 0.62736, 0.07529),  # 0.2973769  0.6273491  0.0752741
        (0.02703, 0.07069, 0.99134))  # 0.0270343  0.0706872  0.9911085"""

    # Apply conversiion matrix
    X, Y, Z = ((R * matrix[i][0]) + (G * matrix[i][1]) + (B * matrix[i][2]) for i in range(3))

    match output:
        case ScaleOut.ROUND:
            return round(X), round(Y), round(Z)
        case ScaleOut.NORMALIZED:
            return X / 100, Y / 100, Z / 100
        case ScaleOut.DIRECT:
            return X, Y, Z
        case _:
            raise TypeError("Wrong output type!")


def convert_range(value: int | float, old_range: tuple | list, new_range: tuple | list) -> int | float:
    """### This function converts a number that's in a given range to one in a new range

    ### Args:
        `value` (int | float): The number to be converted from one range to another
        `old_range` (tuple | list): A tuple of 2 elements. The first element is the minimum and the
            second one - the maximum value of the range you want to convert from.
        `new_range` (tuple | list): A tuple of 2 elements. The first element is the minimum and the
            second one - the maximum value of the range you want to convert to.

    ### Returns:
        int | float: The number in the new range

    ### Example:
        >>> convert_range(10000, (-16000, 16000), (0, 100))
        81.25
    """
    old_min, old_max = min(old_range), max(old_range)
    new_min, new_max = min(new_range), max(new_range)
    old_delta = old_max - old_min
    new_delta = new_max - new_min
    if old_delta == 0 or new_delta == 0:
        raise ValueError("Neither range can be 0!")

    return (((value - old_min) * new_delta) / old_delta) + new_min


def rgb_to_ycbcr(
    *color: Color,
    standard: str = "ITU-R BT.601",
    depth: int = 8,
    legal: bool = True,
    output: ScaleOut = ScaleOut.ROUND) -> Color_out_seq:
    """### Takes an R'G'B' color and returns its Y'CbCr representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    #### Y' is luma: a weighted sum of the gamma-encoded R'G'B' values, not the luminance Y of XYZ.

    ### Args:
        `color` (Color): String "c0ffee", "#decaff", consecutive values either int in range 0-255 or \
            float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `standard` (str, optional): The luma weights (constants.YCBCR_WEIGHTS): "ITU-R BT.601", "ITU-R BT.709", \
            "ITU-R BT.2020", "ITU BT.470-6" or "SMPTE-240M". Defaults to "ITU-R BT.601".
        `depth` (int, optional): The bit depth of the input RGB values and of the output code values. Defaults to 8.
        `legal` (bool, optional): Legal (studio, narrow) range codes, used by video, or full range codes. \
            Full range with "ITU-R BT.601" at 8 bits is JPEG's Y'CbCr (ITU-T T.871). Defaults to True.
        `output` (ScaleOut, optional): Either "normalized", "round" or "direct"
        *     round returns int code values. Legal range: Y' in range 16-235 and Cb, Cr in range 16-240 \
            (x 4 at 10 bits). Full range: all three in range 0-255, with Cb, Cr centered on 128. \
            For int and hex input they're computed in integers, so they're exact, x.5 ties included
        *     direct returns the same code values as floats, not clipped
        *     normalized returns the signals E'Y in range 0-1 and E'CB, E'CR in range -0.5 to 0.5

    - Reference ITU-T H.273, 8.3 (both ranges, any bit depth): https://www.itu.int/rec/T-REC-H.273
    - Reference ITU-T T.871, 7 (JPEG): https://www.itu.int/rec/T-REC-T.871
    - Reference ITU-R BT.601-7, 2.5:
        https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
    - Reference ITU-R BT.709-6, items 3.2 to 3.4:
        https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
    - Reference ITU-R BT.2020-2, Table 4:
        https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf

    ### Returns:
        tuple[int, int, int] | tuple[float, float, float]: Y', Cb, Cr
    """
    # Ints for int and hex input, floats for float input
    R, G, B = ih.check_color(color, normalized=None, depth=depth)
    max_value = 2 ** depth - 1

    # Int input to ROUND codes, in integers. With floats, a code that is exactly x.5 can come out as
    # x.4999... or x.5000...1 and round either way.
    if output == ScaleOut.ROUND and isinstance(R, int):
        kr, kb, denom = ih.ycbcr_integer_weights(standard)

        # With Kr = kr / denom, Kb = kb / denom and R, G, B divided by max_value, the signals are
        # E'Y = ny / (denom * max_value), E'CB = nb / (max_value * db) and E'CR = nr / (max_value * dr)
        ny = kr * R + (denom - kr - kb) * G + kb * B
        nb, nr = denom * B - ny, denom * R - ny
        db, dr = 2 * (denom - kb), 2 * (denom - kr)

        # Each code value as a fraction n / d of the same quantization as below (H.273, 8.3)
        if legal:
            # Using bitwise operators, below is a less accurate alternative calculation with
            # integer output with nearest bitwise value output (BT.601, 8 bits, int R, G, B):
            # Y = 16 + (((R<<6) + (R<<1)+(G<<7) + G + (B<<4)+(B<<3) + B) >> 8)
            # Cb = 128 + ((-((R<<5) + (R<<2) + (R<<1)) - ((G<<6) + (G<<3)+ (G<<1)) + (B<<7) - (B<<4)) >> 8)
            # Cr = 128 + ((R<<7) - (R<<4) - ((G<<6) + (G<<5) - (G<<1)) - ((B<<4) + (B<<1)) >> 8)

            # The 2^(n - 8) scale multiplies the numerator above 8 bits and divides it below
            up, down = (2 ** (depth - 8), 1) if depth >= 8 else (1, 2 ** (8 - depth))
            dy = denom * max_value
            ny = (219 * ny + 16 * dy) * up
            nb = (224 * nb + 128 * max_value * db) * up
            nr = (224 * nr + 128 * max_value * dr) * up
            dy, db, dr = dy * down, max_value * db * down, max_value * dr * down
        else:
            mid = 2 ** (depth - 1)
            nb, nr = nb + mid * db, nr + mid * dr
            dy = denom

        # Round(n / d) = Floor(n / d + 1/2) = (2n + d) // 2d, clipped to the code range
        return (min(max((2 * ny + dy) // (2 * dy), 0), max_value),
                min(max((2 * nb + db) // (2 * db), 0), max_value),
                min(max((2 * nr + dr) // (2 * dr), 0), max_value))

    if isinstance(R, int):
        R, G, B = R / max_value, G / max_value, B / max_value
    Kr, Kb = ih.check_ycbcr_standard(standard)
    Kg = 1 - Kr - Kb

    # Luma and the colour-difference signals. E'CB = (E'B - E'Y) / (2 (1 - Kb)) and
    # E'CR = (E'R - E'Y) / (2 (1 - Kr)) are BT.601's 1.772 and 1.402, BT.709's 1.8556 and 1.5748 and
    # BT.2020's 1.8814 and 1.4746.
    Y = Kr * R + Kg * G + Kb * B
    Cb = (B - Y) / (2 * (1 - Kb))
    Cr = (R - Y) / (2 * (1 - Kr))
    if output == ScaleOut.NORMALIZED:
        return Y, Cb, Cr

    # Quantization (ITU-T H.273, 8.3, eq. 30 to 32 and 36 to 38):
    # * Legal (narrow) range: D = (219 E'Y + 16) * 2^(n - 8) and D = (224 E'C + 128) * 2^(n - 8), as in
    #   BT.601-7 2.5.3 and BT.709-6 item 3.4
    # * Full range: D = (2^n - 1) E'Y and D = (2^n - 1) E'C + 2^(n - 1). With the BT.601 weights at 8 bits,
    #   this is JPEG's Y'CbCr (ITU-T T.871, 7)
    if legal:
        scale = 2 ** (depth - 8)
        Y, Cb, Cr = (219 * Y + 16) * scale, (224 * Cb + 128) * scale, (224 * Cr + 128) * scale
    else:
        mid = 2 ** (depth - 1)
        Y, Cb, Cr = max_value * Y, max_value * Cb + mid, max_value * Cr + mid

    match output:
        case ScaleOut.ROUND:
            # The standards round halves up, Round(x) = Floor(x + 0.5) (H.273 eq. 8, T.871 7, BT.601-7 2.5.3),
            # unlike Python's round(), and clip to the code range (H.273 Clip1, T.871 7): at 8 bits the full
            # range Cb and Cr reach 255.5
            return tuple(min(max(floor(i + 0.5), 0), max_value) for i in (Y, Cb, Cr))
        case ScaleOut.DIRECT:
            return Y, Cb, Cr
        case _:
            raise TypeError("Wrong output type!")


def ycbcr_to_rgb(*YCbCr: Color_geo, standard: str = "ITU-R BT.601", depth: int = 8, legal: bool = True, output: RGBOut = RGBOut.ROUND):
    """### Takes a Y'CbCr color and returns its R'G'B' representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `YCbCr` (int | float | tuple | list): Y', Cb, Cr either as int code values (legal range: Y' in range \
            16-235 and Cb, Cr in range 16-240 at 8 bits; full range: 0-255), as floats E'Y in range 0-1 and \
            E'CB, E'CR in range -0.5 to 0.5, or a tuple/list with the same values
        `legal` (bool, optional): Whether int code values are legal (studio, narrow) range or full range \
            (JPEG with "ITU-R BT.601" at 8 bits). Floats are the same in both. Defaults to True.
        `standard` (str, optional): The luma weights (constants.YCBCR_WEIGHTS): "ITU-R BT.601", "ITU-R BT.709", \
            "ITU-R BT.2020", "ITU BT.470-6" or "SMPTE-240M". Defaults to "ITU-R BT.601".
        `depth` (int, optional): The bit depth of the input code values and of the output RGB values. Defaults to 8.
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255

    - Reference: as in rgb_to_ycbcr

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    Y, Cb, Cr = ih.check_ycbcr(YCbCr, depth=depth, legal=legal)
    Kr, Kb = ih.check_ycbcr_standard(standard)
    Kg = 1 - Kr - Kb

    # Invert the colour-difference signals of rgb_to_ycbcr, then E'Y = Kr E'R + Kg E'G + Kb E'B for E'G
    R = Y + 2 * (1 - Kr) * Cr
    B = Y + 2 * (1 - Kb) * Cb
    G = (Y - Kr * R - Kb * B) / Kg

    return ih.return_rgb((R, G, B), normalized_input=True, depth=depth, output=output)
