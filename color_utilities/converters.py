"""A collection of useful functions for converting colors between different types,
color representation, bit depth, color spaces, etc."""
# pylint: disable=invalid-name, unpacking-non-sequence, too-many-lines
from math import acos, atan, atan2, copysign, cos, degrees, exp, floor, inf, isfinite, pi, radians, sin, sqrt, tan
# import numpy  # For the commented-out matrix product in xyz_to_rgb

from . import internal_helpers as ih
from . import transfer_functions as tf
from . import color_utils as cu
from . import xyz_helpers as xh
from .color_spaces import COLOR_SPACES as CS
from .constants import (RGBOut, HueOut, ScaleOut, LabOut, Adaptation, CMYKFormula, ColorSpace, Gamut, GamutMapping,
                        Illuminant, Negatives, Observer, YCbCrStandard, CIE_E, CIE_K)
from .settings import settings
from .xyz_data import ILLUMINANTS, OKLAB_MATRICES
from .types import AnyColor, HexOrTuple, HueTriplet, NumericColor, Triplet, TupleTriplet, YxyTriplet, CMYKColor

__all__ = [
    "rgb_to_web_safe", "hex_to_rgb", "rgb_to_hex", "rgb_to_hsl", "rgb_to_hls", "hls_to_rgb", "hsl_to_rgb", "rgb_to_hsv",
    "hsv_to_rgb", "hsv_to_hsl", "hsl_to_hsv", "rgb_to_hsi", "hsi_to_rgb", "rgb_to_hsp", "hsp_to_rgb", "rgb_to_hcl",
    "hcl_to_rgb", "rgb_to_ihls", "ihls_to_rgb", "srgb_to_xyz", "rgb_to_xyz", "rgb_to_xyz_custom", "xyz_to_rgb",
    "xyz_to_rgb_custom", "xyz_to_srgb", "xyz_to_lab", "lab_to_xyz", "lab_to_lchab", "lchab_to_lab", "xyz_to_luv",
    "luv_to_xyz", "luv_to_lchuv", "lchuv_to_luv", "xyz_to_oklab", "oklab_to_xyz", "oklab_to_oklch", "oklch_to_oklab",
    "xyz_to_yxy", "yxy_to_xyz", "xyz_to_dcdm", "dcdm_to_xyz", "rgb_to_cmyk", "cmyk_to_rgb", "convert_range",
    "rgb_to_ycbcr", "ycbcr_to_rgb"]


def rgb_to_web_safe(*color: AnyColor, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts an 8-bit RGB color to its web safe version

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values \
                either int in range 0-255 or float in range 0-1 or an \
                RGB sequence(R, G, B) with the same values
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True)
    # Convert to web safe
    R, G, B = (ih.round_half_up(i * 5) * 51 for i in (R, G, B))

    return ih.return_rgb((R, G, B), output=output)


def hex_to_rgb(color: str, *, depth: int | float = 8, output = RGBOut.ROUND) -> HexOrTuple:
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
    """
    if not isinstance(color, str):
        raise TypeError(f"A hex color must be a string, got {type(color).__name__}!")
    depth = ih.check_depth(depth)
    max_value = (2 ** depth) - 1   # The number of possible values per channel for the given bit depth
    # Length of the stringified hexadecimal representation of the max possible value for an RGB element
    ch_length = len(hex(max_value)[2:])

    color = color.strip().strip("#").strip()
    if len(color) != ch_length * 3:    # Channel length * 3 channels (R, G, B) for the full color
        raise ValueError(f"Input color should be of length {ch_length * 3} for {depth}-bit color")

    try:
        RGB = [int(color[i:i+ch_length], 16) for i in range(0, ch_length * 3, ch_length)]
    except ValueError as error:
        raise ValueError(f"{color!r} isn't a valid hex color!") from error
    return ih.return_rgb(RGB, depth=depth, output=output)


def rgb_to_hex(*color: AnyColor, depth: int | float = 8, pound: bool = True) -> str:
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

    ### Returns:
        str: Hex string in either `add1c7` | `#effec7` form
    """
    depth = ih.check_depth(depth)
    # Check color integrity: ints (and hex) as code values, floats in range 0-1
    RGB = ih.check_color(color, depth=depth, normalized=None)

    # The maximum acceptable value per element in given bit depth, and its number of hex digits
    max_value = (2 ** depth) - 1
    length = len(f"{max_value:x}")

    # Hex digits hold whole numbers, so floats are rounded to code values
    codes = (i if isinstance(i, int) else ih.round_half_up(i * max_value) for i in RGB)
    hexed = ''.join(f"{i:0{length}x}" for i in codes)

    pound_sign = "#" if pound else ""
    return f"{pound_sign}{hexed}"


def rgb_to_hsl(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
    """### Takes an RGB color and returns its HSL (Hue, Saturation, Lightness) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values \
                either int in range 0-255 or float in range 0-1 or an \
                RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Lightness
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


def rgb_to_hls(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
    """### Takes an RGB color and returns its HLS (Hue, Lightness, Saturation) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values \
                either int in range 0-255 or float in range 0-1 or an \
                RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Lightness, Saturation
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


def hls_to_rgb(*HLS: NumericColor, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts HLS values to RGB
    Reference: https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_RGB

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HLS` (NumericColor): Hue, Lightness, Saturation in either int range H 0-360, LS range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    depth = ih.check_depth(depth)

    # Check values integrity
    H, L, S = ih.check_hsw(HLS, output=HueOut.NORMALIZED)

    def hue_to_rgb(m1: float, m2: float, H1: float) -> float:
        """Returns one of R, G and B, for the hue `H1` (range 0-1) moved by a third for R and B"""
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


def hsl_to_rgb(*HSL: NumericColor, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts HSL values to RGB
    #### Reference: https://en.wikipedia.org/wiki/HSL_and_HSV

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSL` (NumericColor): hue, saturation, lightness either in int H range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    depth = ih.check_depth(depth)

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
    else:  # 300 <= H < 360, check_hsw allows no other hue
        R, G, B = C, 0, X

    # Match lightness
    R, G, B = R + m, G + m, B + m

    return ih.return_rgb((R, G, B), normalized_input=True, depth=depth, output=output)


def rgb_to_hsv(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
    """### Takes an RGB color and returns its HSV (Hue, Saturation, Value) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "add1c7", "#effec7", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Value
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


def hsv_to_rgb(*HSV: NumericColor, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts HSV values to RGB
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-360, SV range 0-100, \
            float range 0-1 or H in int range 0-359, SV in float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    depth = ih.check_depth(depth)

    # Check values integrity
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
    else:  # Magenta, primary_color == 5 (% 6 allows no other value)
        R, G, B = V, a, b

    return ih.return_rgb((R, G, B), normalized_input=True, output=output, depth=depth)


def hsv_to_hsl(*HSV: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSV values to HSL

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Lightness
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


def hsl_to_hsv(*HSL: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSL to HSV values

    ### Args:
        `HSL` (NumericColor): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Value
    """
    # Check values integrity
    H, S, L = ih.check_hsw(HSL, output=HueOut.NORMALIZED)

    # Find Value
    V = ((2 * L) + S * (1 - abs(2 * L - 1))) / 2
    # Find Saturation for HSV using Saturation from HSL. Black (V = 0) is grey,
    # so its saturation is 0, as in Smith & Lyons' RGB_to_HSV (see hsv_to_rgb)
    S = 0.0 if V == 0 else (2 * (V - L)) / V

    return ih.return_hsw((H, S, V), normalized_input=True, output=output)


def rgb_to_hsi(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
    """### Takes an RGB color and returns its HSI (Hue, Saturation, Intensity) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Intensity
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True, depth=depth)

    # Find Hue, Saturation, Intensity
    I = (R + G + B) / 3
    S = 1 - 3 / (R + G + B) * min(R, G, B) if I > 0 else 0.0
    H = cu.get_hue(R, G, B, depth=depth, output=ScaleOut.NORMALIZED)

    return ih.return_hsw((H, S, I), normalized_input=True, output=output)


def hsi_to_rgb(
    *HSI: NumericColor,
    depth: int = 8,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts HSI values to RGB
    #### Reference: https://en.wikipedia.org/wiki/HSL_and_HSV#HSI_to_RGB

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `gamut` (Gamut, optional): What to do with a color brighter than R, G and B allow, see `Gamut`. \
            Not every intensity fits every hue and saturation: (0, 1.0, 0.9) needs R = 2.7. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the RGB range and a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    depth = ih.check_depth(depth)
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")

    # Check values integrity
    H, S, I = ih.check_hsw(HSI, output=HueOut.NORMALIZED)

    H *= 6  # Get primary color, in range 0-6 (6 excluded)
    Z = 1 - abs(H % 2 - 1)
    C = (3 * I * S) / (1 + Z) # Get Chroma
    X = C * Z

    if H < 1:
        R, G, B = C, X, 0
    elif H < 2:
        R, G, B = X, C, 0
    elif H < 3:
        R, G, B = 0, C, X
    elif H < 4:
        R, G, B = 0, X, C
    elif H < 5:
        R, G, B = X, 0, C
    else: # H < 6
        R, G, B = C, 0, X

    # Calculate R, G, B
    m = I * (1 - S)
    RGB = (R + m, G + m, B + m)
    # MAP takes the values as sRGB
    if gamut == Gamut.MAP:
        RGB = ih.map_encoded_srgb(RGB, mapping)
    RGB = ih.apply_gamut(RGB, gamut, output, depth=depth)

    return ih.return_rgb(RGB, normalized_input=True, depth=depth, clamp=False, output=output)


def rgb_to_hsp(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
    """### Takes an sRGB color and returns its HSP (Hue, Saturation, Perceived brightness) representation.
    #### This is not an actual color representation! The Hue and Saturation are being calculated the same  \
            way as in HSV. The perceived brightness is being calculated using the Weighted Euclidean Norm of the R, G, B

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "c0ffed", "#dec1de", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    Reference: http://alienryderflex.com/hsp.html

    ### Returns:
        HueTriplet: Hue, Saturation, Perceived brightness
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


def hsp_to_rgb(*HSP: NumericColor, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes an HSP color and returns RGB values.

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    Reference: http://alienryderflex.com/hsp.html
    The weights 0.299, 0.587 and 0.114 are those of ITU-R BT.601 luma, but HSP applies them to squared values.

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    depth = ih.check_depth(depth)

    # Check values integrity
    H, S, P = ih.check_hsw(HSP, output=HueOut.NORMALIZED)

    def wrap(HSP: tuple | list, c1: float, c2: float, c3: float, S1: bool) -> tuple[float, float, float]:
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


def rgb_to_hcl(
    *color: AnyColor,
    gamma: int | float = 3,
    Y0: int | float = 100,
    depth: int = 8,
    output = HueOut.DIRECT) -> TupleTriplet:
    """### Takes an RGB color and returns its HCL (Hue, Chroma, Luminance) representation \
    according to Sarifuddin and Missaoui (2005) method.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255
                or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `gamma` (int | float, optional): The paper's correction factor, which scales C and L up as the share \
            of white grows, 0 or more. Defaults to 3, the paper's value.
        `Y0` (int | float, optional): Divides `gamma`, above 0: only gamma / Y0 matters. Defaults to 100, \
            the paper's value.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format of H, see `HueOut`. C and L aren't scaled: their \
            range depends on `gamma` and `Y0`, and only `ROUND` rounds them. With the defaults and 8 bits, \
            C is up to 170 and L up to about 135.

    - Reference https://en.wikipedia.org/wiki/HCL_color_space
    - Reference https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
    - Reference (the author's code) https://www.mathworks.com/matlabcentral/fileexchange/133897-rgb2hcl

    #### N/B: This is Sarifuddin & Missaoui's HCL, calculated directly from RGB. It isn't CIE LCh(uv) or \
        LCh(ab), the polar forms of CIELUV and CIELAB, which some libraries also call HCL.

    ### Returns:
        TupleTriplet: Hue (degrees), Chroma, Luminance

    ### Raises:
        TypeError: If `gamma` or `Y0` isn't an int or a float
        ValueError: If `gamma` is below 0, `Y0` isn't above 0, or gamma / Y0 is so large that C or L \
            overflows (from about 700 with 8 bits, a little less at higher depths)

    #### N/B : Don't compare the results with the colour science library! While the formula is the same, their return \
        value for Hue is in radians ~[-pi, pi] while this one is in degrees [0, 359]
    """
    gamma, Y0 = ih.check_numbers((gamma, Y0), 2, "gamma and Y0")
    ih.check_limits((gamma,), ((0, inf),), ("gamma",))
    if Y0 <= 0:
        raise ValueError(f"Y0 must be above 0, got {Y0}!")

    # Check color integrity
    if output in {HueOut.NORMALIZED, HueOut.HALF_NORMALIZED}:
        R, G, B = ih.check_color(color, depth=depth, normalized=True)
    else:
        R, G, B = ih.check_color(color, depth=depth)

    # Equation numbers are from Sarifuddin & Missaoui (2005), linked in the docstring
    min_ = min(R, G, B)
    max_ = max(R, G, B)
    # Q = e^(alpha * gamma) with alpha = Min / Max / Y0 (eq. 1). Greys use it too: the paper puts
    # white's L at 135. Only black (Max = 0) needs a value; any alpha gives it L = C = 0.
    alpha = 0 if max_ == 0 else (min_ / max_) / Y0
    try:
        Q = exp(alpha * gamma)
    except OverflowError:
        Q = inf  # The check of C and L below rejects it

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
    H = float(ih.wrap_hue(degrees(H)))

    C = float(Q/3 * (abs(R - G) + abs(G - B) + abs(B - R)))
    # Eq. 1 prints (1 - Q), but the paper's own range for Max = 255 (L from 128 to 135) needs (Q - 1),
    # which is also what the author's RGB2HCL code uses.
    L = float((Q * max_ + (Q - 1) * min_) / 2)
    # No source limits gamma, but floats do: a grey with an infinite Q gives inf * 0 = NaN for C
    if not (isfinite(C) and isfinite(L)):
        raise ValueError(f"gamma / Y0 = {gamma / Y0} is too large for this color: C or L overflows!")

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
            return ih.round_half_up(H) % 360, ih.round_half_up(C), ih.round_half_up(L)
        case HueOut.NORMALIZED:
            return H/360, C, L
        case HueOut.HALF_NORMALIZED:
            return H, C, L
        case HueOut.DIRECT:
            return H, C, L
        case _:
            raise TypeError("Wrong output type!")


def hcl_to_rgb(
    *HCL: NumericColor,
    gamma: int | float = 3,
    Y0: int | float = 100,
    exact: bool = True,
    depth: int = 8,
    big_float: bool = True,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes an HCL color (Sarifuddin and Missaoui (2005) method) and returns its RGB representation.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HCL` (NumericColor): Hue, Chroma, Luminance either H in int range 0-359, CL range 0-255, \
                H in int range 0-359, CL float in range 0-1 or floats range 0-1 or a tuple/list with the same values.
        `gamma` (int | float, optional): The paper's correction factor, which scales C and L up as the share \
            of white grows, 0 or more. Defaults to 3, the paper's value.
        `Y0` (int | float, optional): Divides `gamma`, above 0: only gamma / Y0 matters. Defaults to 100, \
            the paper's value.
        `exact` (bool, optional): Whether to find Q exactly (RGB -> HCL -> RGB returns the same color to \
            within 1e-12). False uses the author's one-step estimate, which takes about 40% less time but is \
            off by up to 0.055 of an 8-bit code. Defaults to True.
        `depth` (int | float): The bit depth of the output RGB values, which also sets the scale of int (and \
            big float) C and L, as `rgb_to_hcl` gives them for the same depth. Defaults to 8-bit (range 0-255)
        `big_float` (bool, optional): Whether float C and L are in range 0-255 (and a float H in degrees) \
            rather than in range 0-1 (H too, when it's a float). Defaults to True.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    - Reference https://en.wikipedia.org/wiki/HCL_color_space
    - Reference https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
    - Reference (the author's code) https://www.mathworks.com/matlabcentral/fileexchange/133902-hcl2rgb

    #### N/B: This is Sarifuddin & Missaoui's HCL, calculated directly from RGB. It isn't CIE LCh(uv) or \
        LCh(ab), the polar forms of CIELUV and CIELAB, which some libraries also call HCL.

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### Raises:
        TypeError: If `gamma` or `Y0` isn't an int or a float
        ValueError: If `gamma` is below 0, `Y0` isn't above 0, or gamma / Y0 is so large that Q overflows \
            (from about 700)
    """
    gamma, Y0 = ih.check_numbers((gamma, Y0), 2, "gamma and Y0")
    ih.check_limits((gamma,), ((0, inf),), ("gamma",))
    if Y0 <= 0:
        raise ValueError(f"Y0 must be above 0, got {Y0}!")

    H, C, L = ih.check_hcl(HCL, big_float=big_float, depth=depth)

    # Black: 3C / 4L would be 0 / 0
    if L == 0:
        return ih.return_rgb((0.0, 0.0, 0.0), normalized_input=True, depth=depth, output=output)

    # The paper gives no inverse. These are the equations of the author's HCL2RGB code (linked in the
    # docstring), which colour-science's HCL_to_RGB also uses.
    # Min and Max follow exactly from eq. 1 and 2 once Q is known, but Q = e^(gamma * Min / (Max * Y0))
    # depends on them. The author estimates Min / Max as 1 - 3C / 4L, which is exact only for Q = 1
    # (off by up to 0.055 of an 8-bit code). With `exact`, iterate from that estimate to the exact Q.
    # With the defaults it takes at most 7 steps (12 for gamma = 30).
    # No source limits gamma, but floats do: near e^710, exp() overflows, or 4Q and 2Q become inf and
    # give 0 / 0 for Min / Max
    try:
        Q = exp((1 - (3*C) / (4*L)) * gamma/Y0)
        for _ in range(100 if exact else 1):
            min_ = (4*L - 3*C) / (4*Q - 2)
            max_ = min_ + (3*C) / (2*Q)
            Q_next = exp(min_ / max_ * gamma/Y0)
            if abs(Q_next - Q) <= 1e-15:
                break
            Q = Q_next
    except (OverflowError, ZeroDivisionError):
        raise ValueError(f"gamma / Y0 = {gamma / Y0} is too large for this color: Q overflows!") from None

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


def rgb_to_ihls(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
    """### Takes an RGB color and returns its IHLS (Improved HLS: Hue, Luminance, Saturation) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    Reference 1 https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
    Reference 2 https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf

    ### Returns:
        HueTriplet: Hue (degrees), Luminance, Saturation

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
    # H = radians(cu.get_hue(R, G, B, depth=depth))
    # Y = 0.213*R + 0.715*G + 0.072*B
    # S = max(R, G, B) - min(R, G, B)

    return ih.return_hsw((degrees(H), Y*100, S*100), output=output)


def ihls_to_rgb(
    *HYS: NumericColor,
    depth: int = 8,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts IHLS (Improved HLS: Hue, Luminance, Saturation) values to RGB
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HYS` (NumericColor): Hue, Luminance, Saturation in either int range H 0-360, LS range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int, optional): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `gamut` (Gamut, optional): What to do with a combination outside the RGB range, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    Reference 1 https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
    Reference 2 https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf

    ### Raises:
        TypeError: If `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the RGB range and a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    depth = ih.check_depth(depth)
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    # Check values integrity
    H, Y, S = ih.check_hsw(HYS, output=HueOut.HALF_NORMALIZED)
    H = radians(H)

    k = H // (pi/3)
    Hs = H - k * (pi/3)
    C = sqrt(3) * S / (2 * sin(2 * (pi/3) - Hs))
    C1 = C * cos(H)
    C2 = -C * sin(H)

    RGB = ih.MATRIX_YC1C2_TO_RGB @ (Y, C1, C2)
    # MAP takes the values as sRGB
    if gamut == Gamut.MAP:
        RGB = ih.map_encoded_srgb(RGB, mapping)
    RGB = ih.apply_gamut(RGB, gamut, output, depth=depth)
    return ih.return_rgb(RGB, normalized_input=True, depth=depth, clamp=False, output=output)


def srgb_to_xyz(
    *color: AnyColor,
    depth: int = 8,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = ScaleOut.DIRECT) -> TupleTriplet:
    """### Takes an sRGB color and returns its XYZ values (where Y is Luminance)

    #### `rgb_to_xyz` does the same for any color space.

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `illuminant` (Illuminant): The illuminant for the output XYZ values. Defaults to D65.
        `observer` (Observer): The observer of the output XYZ values. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see
    `xyz_helpers.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        TupleTriplet: X, Y, Z
    """
    # Check color integrity. Values outside 0-1 are colors outside the gamut (see Gamut.KEEP).
    R, G, B = ih.check_color(color, depth=depth, normalized=True, limits=None)
    # Refine arguments to be the correct type and form
    illuminant, observer, _, adaptation, _ = ih.check_colorimetry(
        illuminant=illuminant, observer=observer, adaptation=adaptation)

    # Convert sRGB to Linear RGB
    R, G, B = tf.srgb((R, G, B), decode=True, depth=depth, negatives=Negatives.MIRROR)

    # The sRGB matrix (D65, 2°), adapted to the illuminant and observer. The same matrix (inverted)
    # is used by xyz_to_rgb and xyz_to_srgb, so the round trips are exact (see xyz_helpers.working_space_matrix).
    matrix = xh.working_space_matrix(ColorSpace.SRGB, illuminant, observer, adaptation)

    # Get the dot product of the matrix and the RGB colors
    X, Y, Z = ((R * matrix[i][0]) + (G * matrix[i][1]) + (B * matrix[i][2]) for i in range(3))
    return ih.return_scale((X, Y, Z), output)


def rgb_to_xyz(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = ScaleOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its XYZ values (where Y is Luminance)

    #### `srgb_to_xyz` does the same for sRGB only, and `rgb_to_xyz_custom` takes a white given as \
        X, Y, Z values instead of an illuminant.

    ### Args:
        `color` (AnyColor): String "decade", "#facade", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, also passed to the transfer \
            function. None reads ints as 8-bit and leaves the transfer function its own default depth. \
            Defaults to None.
        `illuminant` (Illuminant): The illuminant for the output XYZ values. Defaults to D65.
        `observer` (Observer): The observer of the output XYZ values. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3,
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `srgb`, `rec709`, `rec2020`, `pq`,
              `romm`, `eci`, `smpte240m` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see
    `xyz_helpers.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        TupleTriplet: X, Y, Z
    """

    illuminant, observer, color_space, adaptation, _ = ih.check_colorimetry(
        illuminant=illuminant, observer=observer, color_space=color_space, adaptation=adaptation)
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = ih.check_depth(depth)
        kwargs["depth"] = depth

    # Check color integrity. Values outside 0-1 are colors outside the gamut (see Gamut.KEEP).
    RGB = ih.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)

    # Convert to Linear RGB
    R, G, B = CS[color_space]["transfer function"](RGB, decode=True, output=RGBOut.NORMALIZED, **kwargs)

    # Published matrix of the color space, adapted to the illuminant when needed
    matrix = xh.working_space_matrix(color_space, illuminant, observer, adaptation)

    X, Y, Z = ((R * matrix[i][0]) + (G * matrix[i][1]) + (B * matrix[i][2]) for i in range(3))
    return ih.return_scale((X, Y, Z), output)


def rgb_to_xyz_custom(
    *color: AnyColor,
    white: Triplet,
    depth: int | None = None,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = ScaleOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its XYZ values for a white given as X, Y, Z

    #### For a white that isn't an Illuminant member, such as a measured one. RGB white always gives exactly \
        `white`, so even the color space's own white is adapted to (see `xyz_helpers.working_space_matrix_custom`).

    ### Args:
        `color` (AnyColor): String "decade", "#facade", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `white` (Triplet): Keyword only. The X, Y, Z values of the output white, in any scale: \
            (95.047, 100, 108.883) and (0.95047, 1, 1.08883) are the same white.
        `depth` (int | None, optional): The bit depth of the input RGB values, also passed to the transfer \
            function. None reads ints as 8-bit and leaves the transfer function its own default depth. \
            Defaults to None.
        `observer` (Observer): The observer of `white`. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3,
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `srgb`, `rec709`, `rec2020`, `pq`,
              `romm`, `eci`, `smpte240m` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see
    `xyz_helpers.estimate_10_degrees`). The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        TupleTriplet: X, Y, Z
    """
    _, observer, color_space, adaptation, _ = ih.check_colorimetry(
        observer=observer, color_space=color_space, adaptation=adaptation)
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = ih.check_depth(depth)
        kwargs["depth"] = depth

    # Check color integrity. Values outside 0-1 are colors outside the gamut (see Gamut.KEEP).
    RGB = ih.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)

    # Convert to Linear RGB
    R, G, B = CS[color_space]["transfer function"](RGB, decode=True, output=RGBOut.NORMALIZED, **kwargs)

    # Published matrix of the color space, adapted to the white
    matrix = xh.working_space_matrix_custom(color_space, white, observer, adaptation)

    X, Y, Z = ((R * matrix[i][0]) + (G * matrix[i][1]) + (B * matrix[i][2]) for i in range(3))
    return ih.return_scale((X, Y, Z), output)


def xyz_to_rgb(
    *XYZ: NumericColor,
    big_float: bool = True,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes XYZ color and returns its RGB values in any color space

    #### `xyz_to_srgb` does the same for sRGB only, and `xyz_to_rgb_custom` takes a white given as \
        X, Y, Z values instead of an illuminant.

    ### Args:
        `XYZ` (NumericColor): XYZ value in 3 consecutive int(0, 100), float(0, 100) or float(0, 1)  \
            or list/tuple containing the same
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `depth` (int | None, optional): The bit depth of the output RGB values, also passed to the transfer \
            function. None gives 8-bit output and leaves the transfer function its own default depth. \
            Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input XYZ color. Defaults to D65.
        `observer` (Observer, optional): The observer of the input XYZ color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3,
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `srgb`, `rec709`, `rec2020`, `pq`,
              `romm`, `eci`, `smpte240m` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see
    `xyz_helpers.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If `gamut` isn't a Gamut member or `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the color space's range and a `HEX`, `HEXP` or \
            `ROUND` output. With `GamutMapping.EDGE_SEEKER`, for a color space it can't map into.

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # Refine arguments to be the correct type and form
    illuminant, observer, color_space, adaptation, _ = ih.check_colorimetry(
        illuminant=illuminant, observer=observer, color_space=color_space, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = ih.check_depth(depth)
        kwargs["depth"] = depth

    # Check values integrity
    X, Y, Z = ih.check_xyz(XYZ, normalized=True, big_float=big_float)

    # Published matrix of the color space, adapted to the illuminant when needed
    matrix = xh.working_space_matrix(color_space, illuminant, observer, adaptation, to_xyz=False)

    # Get the conversion matrix
    RGB = [(X * matrix[i][0]) + (Y * matrix[i][1]) + (Z * matrix[i][2]) for i in range(3)]
    # RGB = list(numpy.array(matrix) @ (X, Y, Z))
    # CLIP: out-of-gamut values below the color space's lowest linear value (0 for most) are raised
    # to it here, and the encoded values are clipped to 0-1 by apply_gamut, so linear values above 1
    # (the highlights of scene-referred spaces) are still encoded
    if gamut == Gamut.CLIP:
        lowest = CS[color_space].get("linear minimum", 0.0)
        RGB = [max(c, lowest) for c in RGB]

    # Apply gamma. MAP maps the linear values first.
    RGB = ih.encode_linear_rgb(RGB, color_space, gamut, mapping, adaptation, **kwargs)
    RGB = ih.apply_gamut(RGB, gamut, output, depth=8 if depth is None else depth)

    return ih.return_rgb(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)


def xyz_to_rgb_custom(
    *XYZ: NumericColor,
    white: Triplet,
    big_float: bool = True,
    depth: int | None = None,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes XYZ color for a white given as X, Y, Z values and returns its RGB values in any color space

    #### For a white that isn't an Illuminant member, such as a measured one. `white` always gives exactly \
        RGB white, so even the color space's own white is adapted from (see `xyz_helpers.working_space_matrix_custom`).

    ### Args:
        `XYZ` (NumericColor): XYZ value in 3 consecutive int(0, 100), float(0, 100) or float(0, 1)  \
            or list/tuple containing the same
        `white` (Triplet): Keyword only. The X, Y, Z values of the input white, in any scale: \
            (95.047, 100, 108.883) and (0.95047, 1, 1.08883) are the same white.
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `depth` (int | None, optional): The bit depth of the output RGB values, also passed to the transfer \
            function. None gives 8-bit output and leaves the transfer function its own default depth. \
            Defaults to None.
        `observer` (Observer, optional): The observer of `white`. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3,
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `srgb`, `rec709`, `rec2020`, `pq`,
              `romm`, `eci`, `smpte240m` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see
    `xyz_helpers.estimate_10_degrees`). The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If `gamut` isn't a Gamut member or `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the color space's range and a `HEX`, `HEXP` or \
            `ROUND` output. With `GamutMapping.EDGE_SEEKER`, for a color space it can't map into.

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # Refine arguments to be the correct type and form
    _, observer, color_space, adaptation, _ = ih.check_colorimetry(
        observer=observer, color_space=color_space, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = ih.check_depth(depth)
        kwargs["depth"] = depth

    # Check values integrity
    X, Y, Z = ih.check_xyz(XYZ, normalized=True, big_float=big_float)

    # Published matrix of the color space, adapted to the white
    matrix = xh.working_space_matrix_custom(color_space, white, observer, adaptation, to_xyz=False)

    RGB = [(X * matrix[i][0]) + (Y * matrix[i][1]) + (Z * matrix[i][2]) for i in range(3)]
    # CLIP: out-of-gamut values below the color space's lowest linear value (0 for most) are raised
    # to it here, and the encoded values are clipped to 0-1 by apply_gamut, so linear values above 1
    # (the highlights of scene-referred spaces) are still encoded
    if gamut == Gamut.CLIP:
        lowest = CS[color_space].get("linear minimum", 0.0)
        RGB = [max(c, lowest) for c in RGB]

    # Apply gamma. MAP maps the linear values first.
    RGB = ih.encode_linear_rgb(RGB, color_space, gamut, mapping, adaptation, **kwargs)
    RGB = ih.apply_gamut(RGB, gamut, output, depth=8 if depth is None else depth)

    return ih.return_rgb(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)


def xyz_to_srgb(
    *XYZ: NumericColor,
    big_float: bool = True,
    depth: int = 8,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes XYZ color and returns its sRGB values

    #### `xyz_to_rgb` does the same for any color space.

    ### Args:
        `XYZ` (NumericColor): XYZ value in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) or \
            list/tuple containing the same
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `depth` (int | float): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `illuminant` (Illuminant, optional): The illuminant of the input XYZ color. Defaults to D65.
        `observer` (Observer, optional): The observer of the input XYZ color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `gamut` (Gamut, optional): What a color outside the sRGB range gets, see `Gamut`. With `KEEP`, values \
            below 0 are encoded with `Negatives.MIRROR`. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see
    `xyz_helpers.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If `gamut` isn't a Gamut member or `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the sRGB range and a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # Refine arguments to be the correct type and form
    illuminant, observer, _, adaptation, _ = ih.check_colorimetry(
        illuminant=illuminant, observer=observer, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")

    # Check values integrity
    X, Y, Z = ih.check_xyz(XYZ, normalized=True, big_float=big_float)

    # The inverse of the sRGB matrix (D65, 2°), adapted to the illuminant and observer. The same
    # matrix is used by srgb_to_xyz and rgb_to_xyz, so the round trips are exact.
    matrix = xh.working_space_matrix(ColorSpace.SRGB, illuminant, observer, adaptation, to_xyz=False)

    # Apply matrix to the X, Y, Z values
    RGB = [(X * matrix[i][0]) + (Y * matrix[i][1]) + (Z * matrix[i][2]) for i in range(3)]
    # CLIP: values below 0 become 0 here, and the encoded values are clipped to 0-1 by apply_gamut
    if gamut == Gamut.CLIP:
        RGB = [max(c, 0.0) for c in RGB]

    # Apply gamma. MAP maps the linear values first.
    RGB = ih.encode_linear_rgb(
        RGB, ColorSpace.SRGB, gamut, mapping, adaptation, depth=depth, negatives=Negatives.MIRROR)
    RGB = ih.apply_gamut(RGB, gamut, output, depth=depth)

    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def xyz_to_lab(
    *XYZ: NumericColor,
    big_float : bool = True,
    xyz_illuminant = Illuminant.D65,
    lab_illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = LabOut.DIRECT) -> TupleTriplet:
    """### Takes XYZ color and returns its CIE L*ab values

    ### Args:
        `XYZ` (NumericColor): XYZ color in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) or \
            list/tuple containing the same
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `xyz_illuminant` (Illuminant, optional): The illuminant of the input XYZ color. Defaults to D65.
        `lab_illuminant` (Illuminant, optional): The illuminant of the output L*ab color. Defaults to ICC_D50, \
            the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (Observer, optional): The observer of the XYZ and L*ab colors. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `output` (LabOut, optional): The output format, see `LabOut`.

    The illuminants and observers are described in the Illuminant and Observer enums.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If `output` isn't a LabOut member

    ### Returns:
        TupleTriplet: L* > 0 (white=100, more for brighter colors), a* and b* with no fixed range
    """
    if not isinstance(output, LabOut):
        raise TypeError("Wrong output type!")
    # Refine arguments to be the correct type and form
    xyz_illuminant, observer, *_ = ih.check_colorimetry(illuminant=xyz_illuminant, observer=observer)
    lab_illuminant = ih.check_colorimetry(illuminant=lab_illuminant, observer=observer)[0]

    # Check values integrity
    X, Y, Z = ih.check_xyz(XYZ, normalized=True, big_float=big_float)

    # Do chromatic adaptation if the output illuminant or observer aren't the same as the ones of the matrix
    if xyz_illuminant != lab_illuminant:
        X, Y, Z = xh.apply_chromatic_adaptation((X, Y, Z), xyz_illuminant, lab_illuminant, observer, adaptation)

    # Calculate reference white
    X, Y, Z = (val / ILLUMINANTS[observer][lab_illuminant][i] for i, val in enumerate((X, Y, Z)))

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

    # Lab has no normalized form, so the values are on a scale of 1
    return ih.return_scale((L, A, B), ScaleOut.ROUND if output == LabOut.ROUND else ScaleOut.DIRECT, scales=1)


def lab_to_xyz(
    *LAB: NumericColor,
    lab_illuminant = Illuminant.ICC_D50,
    xyz_illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = ScaleOut.DIRECT) -> TupleTriplet:
    """### Converts CIE L*ab color to XYZ.
    L* 0 or more (white=100, more for brighter colors), a* and b* with no fixed range

    ### Args:
        `LAB` (NumericColor): L*ab color in 3 consecutive int or float values, L* 0 or more \
            (white=100; below 0 only for imaginary colors), a* and b* with no fixed range, or \
            list/tuple containing the same values
        `lab_illuminant` (Illuminant, optional): The illuminant of the input L*ab color. Defaults to ICC_D50, \
            the ICC PCS white used by Photoshop and other ICC applications.
        `xyz_illuminant` (Illuminant, optional): The illuminant of the output XYZ color. Defaults to D65.
        `observer` (Observer, optional): The observer of the L*ab and XYZ colors. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet: X, Y, Z on the 0-100 or 0-1 scale (Y above it for L* > 100)
    """
    # Check values integrity. a* and b* have no fixed range in CIELAB (CIE 015:2018, 8.2.1).
    L, A, B = ih.check_lab(LAB)

    # Refine arguments to be the correct type and form
    xyz_illuminant, observer, *_ = ih.check_colorimetry(illuminant=xyz_illuminant, observer=observer)
    lab_illuminant = ih.check_colorimetry(illuminant=lab_illuminant, observer=observer)[0]

    # Calculate function of X, Y, Z. That's f(x), f(y), f(z)
    Y = (L + 16) / 116
    X = A / 500 + Y
    Z = Y - B / 200
    # Inverse of CIE 015:2018, 8.2.1 with the exact constants, matching xyz_to_lab
    X, Y, Z = [i**3 if i**3 > CIE_E else (116 * i - 16) / CIE_K for i in (X, Y, Z)]
    # Reference with the rounded slope 7.787: http://www.easyrgb.com/en/math.php

    # Alternative: http://brucelindbloom.com/
    # X = X ** 3 if X ** 3 > CIE_E else (116 * X - 16) / CIE_K
    # Y = ((L + 16) / 116) ** 3 if L > CIE_E * CIE_K else L / CIE_K
    # Z = Z ** 3 if Z ** 3 > CIE_E else (116 * Z - 16) / CIE_K

    # Alternative 2: https://en.wikipedia.org/wiki/CIELAB_color_space#RGB_and_CMYK_conversions
    # X, Y, Z = [i**3 if i > 6/29 else 3 * (6/29)**2 * (i - 4/29) for i in (X, Y, Z)]

    # Calculate reference white
    X, Y, Z = (val * ILLUMINANTS[observer][lab_illuminant][i] for i, val in enumerate((X, Y, Z)))

    # Do chromatic adaptation if the output illuminant or observer aren't the same as the ones of the matrix
    if xyz_illuminant != lab_illuminant:
        X, Y, Z = xh.apply_chromatic_adaptation((X, Y, Z), lab_illuminant, xyz_illuminant, observer, adaptation)
    return ih.return_scale((X, Y, Z), output)


def lab_to_lchab(*LAB: NumericColor, output = LabOut.DIRECT) -> TupleTriplet:
    """### Converts a CIE L*a*b* color to CIE LCh(ab): lightness, chroma and hue angle

    The color keeps the illuminant and observer of its L*a*b* values.
    A chroma of 0.0015 or less gives the hue 0. CSS Color 4 makes the hue powerless (`none`) there, with the \
        same limit in its sample code.

    ### Args:
        `LAB` (NumericColor): L*a*b* color in 3 consecutive int or float values, L* 0 or more (white=100; \
            below 0 only for imaginary colors), a* and b* with no fixed range, or list/tuple containing the same \
            values
        `output` (LabOut, optional): The output format, see `LabOut`. `ROUND` gives the hue in range 0-359. \
            Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't a LabOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    Reference 1 (CIE 015:2018, 8.2.1.2): https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    Reference 2 (CSS Color 4, 9.5, the powerless hue): https://www.w3.org/TR/css-color-4/#lab-to-lch
    Reference 3 (CSS Color 4, the chroma limit in the sample code, section 19): \
        https://www.w3.org/TR/css-color-4/#color-conversion-code

    ### Returns:
        TupleTriplet: L* (the same as the input's), C*ab (0 or more) and hab in degrees (0-360, 360 excluded)
    """
    if not isinstance(output, LabOut):
        raise TypeError("Wrong output type!")
    L, A, B = ih.check_lab(LAB)

    # C*ab = (a*^2 + b*^2)^(1/2) and hab = arctan(b*/a*), in degrees from 0 to 360
    C = sqrt(A ** 2 + B ** 2)
    # atan2 picks the quadrant from the signs of a* and b*
    H = ih.wrap_hue(degrees(atan2(B, A))) if C > 0.0015 else 0.0
    if output == LabOut.ROUND:
        H = ih.wrap_hue(ih.round_half_up(H)) # 359.6 rounds to 360, which is 0
    return ih.return_scale((L, C, H), ScaleOut.ROUND if output == LabOut.ROUND else ScaleOut.DIRECT, scales=1)


def lchab_to_lab(*LCH: NumericColor, output = LabOut.DIRECT) -> TupleTriplet:
    """### Converts a CIE LCh(ab) color (lightness, chroma, hue angle) to CIE L*a*b*, the inverse of `lab_to_lchab`

    ### Args:
        `LCH` (NumericColor): L*, C*ab and hab in 3 consecutive int or float values, or list/tuple containing \
            the same: L* 0 or more (white=100; below 0 only for imaginary colors), C*ab 0 or more, and hab in \
            degrees (any angle)
        `output` (LabOut, optional): The output format, see `LabOut`. Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't a LabOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, C*ab is negative, or L* is below 0 \
            while `settings.allow_imaginary_colors` is False

    Reference (CIE 015:2018, 8.2.1.2): https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf

    ### Returns:
        TupleTriplet: L*, a* and b*
    """
    if not isinstance(output, LabOut):
        raise TypeError("Wrong output type!")
    L, C, H = ih.check_numbers(LCH, 3, "L*, C*, h")
    ih.check_limits((C,), ((0, inf),), ("C*",))
    if not settings.allow_imaginary_colors:
        ih.check_limits((L,), ((0, inf),), ("L*",))

    # a* = C*ab * cos(hab) and b* = C*ab * sin(hab)
    H = radians(H)
    return ih.return_scale(
        (L, C * cos(H), C * sin(H)), ScaleOut.ROUND if output == LabOut.ROUND else ScaleOut.DIRECT, scales=1)


def xyz_to_luv(
    *XYZ: NumericColor,
    big_float: bool = True,
    xyz_illuminant = Illuminant.D65,
    luv_illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = LabOut.DIRECT) -> TupleTriplet:
    """### Takes an XYZ color and returns its CIE L*u*v* (CIELUV) values

    L* is the same as CIELAB's. u* and v* come from the CIE 1976 UCS chromaticity (u', v') of the color and of \
        the white of `luv_illuminant`.

    ### Args:
        `XYZ` (NumericColor): XYZ color in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) or \
            list/tuple containing the same
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `xyz_illuminant` (Illuminant, optional): The illuminant of the input XYZ color. Defaults to D65.
        `luv_illuminant` (Illuminant, optional): The illuminant of the output L*u*v* color. Defaults to D65.
        `observer` (Observer, optional): The observer of the XYZ and L*u*v* colors. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `output` (LabOut, optional): The output format, see `LabOut`. Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't a LabOut member
        ValueError: If there aren't 3 values, or a value is NaN or infinite

    Reference (CIE 015:2018, 8.1 and 8.2.2): https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf

    ### Returns:
        TupleTriplet: L* 0 or more (white=100, more for brighter colors), u* and v* with no fixed range. \
            Black gives (0, 0, 0).
    """
    if not isinstance(output, LabOut):
        raise TypeError("Wrong output type!")
    xyz_illuminant, observer, *_ = ih.check_colorimetry(illuminant=xyz_illuminant, observer=observer)
    luv_illuminant = ih.check_colorimetry(illuminant=luv_illuminant, observer=observer)[0]
    X, Y, Z = ih.check_xyz(XYZ, normalized=True, big_float=big_float)

    if xyz_illuminant != luv_illuminant:
        X, Y, Z = xh.apply_chromatic_adaptation((X, Y, Z), xyz_illuminant, luv_illuminant, observer, adaptation)

    u_prime, v_prime = ih.ucs_chromaticity(X, Y, Z)
    u_white, v_white = ih.ucs_chromaticity(*ILLUMINANTS[observer][luv_illuminant])

    # The same L* as CIELAB: 116 * f(Y/Yn) - 16, which is CIE_K * Y/Yn near black
    Y /= ILLUMINANTS[observer][luv_illuminant][1]
    L = 116 * Y ** (1 / 3) - 16 if Y > CIE_E else CIE_K * Y

    # u* = 13 * L* * (u' - u'n) and v* = 13 * L* * (v' - v'n). Black gives 0, since L* is 0.
    return ih.return_scale((L, 13 * L * (u_prime - u_white), 13 * L * (v_prime - v_white)),
                           ScaleOut.ROUND if output == LabOut.ROUND else ScaleOut.DIRECT, scales=1)


def luv_to_xyz(
    *LUV: NumericColor,
    luv_illuminant = Illuminant.D65,
    xyz_illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = ScaleOut.DIRECT) -> TupleTriplet:
    """### Converts a CIE L*u*v* (CIELUV) color to XYZ, the inverse of `xyz_to_luv`

    ### Args:
        `LUV` (NumericColor): L*u*v* color in 3 consecutive int or float values, L* 0 or more (white=100; \
            below 0 only for imaginary colors), u* and v* with no fixed range, or list/tuple containing the same \
            values
        `luv_illuminant` (Illuminant, optional): The illuminant of the input L*u*v* color. Defaults to D65.
        `xyz_illuminant` (Illuminant, optional): The illuminant of the output XYZ color. Defaults to D65.
        `observer` (Observer, optional): The observer of the L*u*v* and XYZ colors. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't a ScaleOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, L* is below 0 while \
            `settings.allow_imaginary_colors` is False, or u*, v* give the chromaticity v' = 0, which no color has

    Reference (CIE 015:2018, 8.1 and 8.2.2): https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf

    ### Returns:
        TupleTriplet: X, Y, Z on the 0-100 or 0-1 scale (Y above it for L* > 100). u*, v* outside the colors \
            that exist can give negative values.
    """
    L, U, V = ih.check_numbers(LUV, 3, "L*, u*, v*")
    if not settings.allow_imaginary_colors:
        ih.check_limits((L,), ((0, inf),), ("L*",))
    xyz_illuminant, observer, *_ = ih.check_colorimetry(illuminant=xyz_illuminant, observer=observer)
    luv_illuminant = ih.check_colorimetry(illuminant=luv_illuminant, observer=observer)[0]

    white = ILLUMINANTS[observer][luv_illuminant]
    if L == 0:
        X = Y = Z = 0.0
    else:
        # u' = u* / (13 * L*) + u'n and v' = v* / (13 * L*) + v'n
        u_white, v_white = ih.ucs_chromaticity(*white)
        u_prime = U / (13 * L) + u_white
        v_prime = V / (13 * L) + v_white
        if v_prime == 0:
            raise ValueError(f"L*, u*, v* = {(L, U, V)} give the chromaticity v' = 0, which no color has!")

        # The inverse of L* = 116 * f(Y/Yn) - 16. CIE_K * CIE_E is 8, the L* where the two parts meet.
        Y = (((L + 16) / 116) ** 3 if L > CIE_K * CIE_E else L / CIE_K) * white[1]
        # From u' = 4X / (X + 15Y + 3Z) and v' = 9Y / (X + 15Y + 3Z)
        X = Y * 9 * u_prime / (4 * v_prime)
        Z = Y * (12 - 3 * u_prime - 20 * v_prime) / (4 * v_prime)

    if xyz_illuminant != luv_illuminant:
        X, Y, Z = xh.apply_chromatic_adaptation((X, Y, Z), luv_illuminant, xyz_illuminant, observer, adaptation)
    return ih.return_scale((X, Y, Z), output)


def luv_to_lchuv(*LUV: NumericColor, output = LabOut.DIRECT) -> TupleTriplet:
    """### Converts a CIE L*u*v* color to CIE LCh(uv): lightness, chroma and hue angle

    The color keeps the illuminant and observer of its L*u*v* values.
    A chroma of 0.0015 or less gives the hue 0, the same limit as `lab_to_lchab`: C*uv is on the scale of C*ab.

    ### Args:
        `LUV` (NumericColor): L*u*v* color in 3 consecutive int or float values, L* 0 or more (white=100; \
            below 0 only for imaginary colors), u* and v* with no fixed range, or list/tuple containing the same \
            values
        `output` (LabOut, optional): The output format, see `LabOut`. `ROUND` gives the hue in range 0-359. \
            Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't a LabOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    Reference (CIE 015:2018, 8.2.2.2): https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf

    ### Returns:
        TupleTriplet: L* (the same as the input's), C*uv (0 or more) and huv in degrees (0-360, 360 excluded)
    """
    if not isinstance(output, LabOut):
        raise TypeError("Wrong output type!")
    L, U, V = ih.check_numbers(LUV, 3, "L*, u*, v*")
    if not settings.allow_imaginary_colors:
        ih.check_limits((L,), ((0, inf),), ("L*",))

    # C*uv = (u*^2 + v*^2)^(1/2) and huv = arctan(v*/u*), in degrees from 0 to 360
    C = sqrt(U ** 2 + V ** 2)
    # atan2 picks the quadrant from the signs of u* and v*
    H = ih.wrap_hue(degrees(atan2(V, U))) if C > 0.0015 else 0.0
    if output == LabOut.ROUND:
        H = ih.wrap_hue(ih.round_half_up(H)) # 359.6 rounds to 360, which is 0
    return ih.return_scale(
        (float(L), C, H), ScaleOut.ROUND if output == LabOut.ROUND else ScaleOut.DIRECT, scales=1)


def lchuv_to_luv(*LCH: NumericColor, output = LabOut.DIRECT) -> TupleTriplet:
    """### Converts a CIE LCh(uv) color (lightness, chroma, hue angle) to CIE L*u*v*, the inverse of `luv_to_lchuv`

    ### Args:
        `LCH` (NumericColor): L*, C*uv and huv in 3 consecutive int or float values, or list/tuple containing \
            the same: L* 0 or more (white=100; below 0 only for imaginary colors), C*uv 0 or more, and huv in \
            degrees (any angle)
        `output` (LabOut, optional): The output format, see `LabOut`. Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't a LabOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, C*uv is negative, or L* is below 0 \
            while `settings.allow_imaginary_colors` is False

    Reference (CIE 015:2018, 8.2.2.2): https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf

    ### Returns:
        TupleTriplet: L*, u* and v*
    """
    if not isinstance(output, LabOut):
        raise TypeError("Wrong output type!")
    L, C, H = ih.check_numbers(LCH, 3, "L*, C*, h")
    ih.check_limits((C,), ((0, inf),), ("C*",))
    if not settings.allow_imaginary_colors:
        ih.check_limits((L,), ((0, inf),), ("L*",))

    # u* = C*uv * cos(huv) and v* = C*uv * sin(huv)
    H = radians(H)
    return ih.return_scale(
        (L, C * cos(H), C * sin(H)), ScaleOut.ROUND if output == LabOut.ROUND else ScaleOut.DIRECT, scales=1)


def xyz_to_oklab(
    *XYZ: NumericColor,
    big_float: bool = True,
    xyz_illuminant = Illuminant.D65,
    adaptation = Adaptation.BRADFORD) -> TupleTriplet:
    """### Takes an XYZ color and returns its Oklab values (Ottosson 2020), as CSS Color 4 computes them

    Oklab's white is `Illuminant.CSS_D65`, D65 from sRGB's xy (0.3127, 0.3290), which gives exactly L = 1 and \
        a = b = 0. XYZ values of another white are adapted to it first. Oklab is defined for the 2° observer.

    ### Args:
        `XYZ` (NumericColor): XYZ color in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) or \
            list/tuple containing the same
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `xyz_illuminant` (Illuminant, optional): The illuminant of the input XYZ color. Defaults to D65.
        `adaptation` (Adaptation, optional): The adaptation method from `xyz_illuminant` to Oklab's white. \
            Defaults to BRADFORD.

    ### Raises:
        TypeError: If a value isn't a number, or `xyz_illuminant` or `adaptation` isn't a member of its enum
        ValueError: If there aren't 3 values, or a value is NaN or infinite

    Reference 1 (Ottosson, "A perceptual color space for image processing", 2020): \
        https://bottosson.github.io/posts/oklab/
    Reference 2 (CSS Color 4, 9.2 and the sample code of section 19): https://www.w3.org/TR/css-color-4/#ok-lab

    ### Returns:
        TupleTriplet: L, a, b as floats: L is 0 at black and 1 at white, a and b are about -0.4 to 0.4 for real \
            colors
    """
    xyz_illuminant, _, _, adaptation, _ = ih.check_colorimetry(
        illuminant=xyz_illuminant, observer=Observer.DEG_2, adaptation=adaptation)
    X, Y, Z = ih.check_xyz(XYZ, normalized=True, big_float=big_float)

    if xyz_illuminant != Illuminant.CSS_D65:
        X, Y, Z = xh.apply_chromatic_adaptation(
            (X, Y, Z), xyz_illuminant, Illuminant.CSS_D65, Observer.DEG_2, adaptation)

    # The cone responses (LMS) and their cube roots. The roots keep the sign, as CSS's Math.cbrt does:
    # XYZ values outside the spectral locus can give a negative response.
    LMS = [row[0] * X + row[1] * Y + row[2] * Z for row in OKLAB_MATRICES["xyz to lms"]]
    LMS = [copysign(abs(i) ** (1 / 3), i) for i in LMS]
    L, A, B = (row[0] * LMS[0] + row[1] * LMS[1] + row[2] * LMS[2] for row in OKLAB_MATRICES["lms to lab"])
    return float(L), float(A), float(B)


def oklab_to_xyz(
    *OKLAB: NumericColor,
    xyz_illuminant = Illuminant.D65,
    adaptation = Adaptation.BRADFORD,
    output = ScaleOut.DIRECT) -> TupleTriplet:
    """### Converts an Oklab color to XYZ, the inverse of `xyz_to_oklab`

    ### Args:
        `OKLAB` (NumericColor): L, a, b in 3 consecutive int or float values, or list/tuple containing the same: \
            L 0 or more (0 at black, 1 at white; below 0 only for imaginary colors), a and b with no fixed range
        `xyz_illuminant` (Illuminant, optional): The illuminant of the output XYZ color. The values are \
            adapted to it from Oklab's white, `Illuminant.CSS_D65`. Defaults to D65.
        `adaptation` (Adaptation, optional): The adaptation method. Defaults to BRADFORD.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Raises:
        TypeError: If a value isn't a number, `xyz_illuminant` or `adaptation` isn't a member of its enum, or \
            `output` isn't a ScaleOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet: X, Y, Z on the 0-100 or 0-1 scale. Oklab values outside the colors that exist can give \
            negative values.
    """
    L, A, B = ih.check_numbers(OKLAB, 3, "L, a, b")
    if not settings.allow_imaginary_colors:
        ih.check_limits((L,), ((0, inf),), ("L",))
    xyz_illuminant, _, _, adaptation, _ = ih.check_colorimetry(
        illuminant=xyz_illuminant, observer=Observer.DEG_2, adaptation=adaptation)

    # The cube roots of the cone responses (LMS), then the responses
    LMS = [row[0] * L + row[1] * A + row[2] * B for row in OKLAB_MATRICES["lab to lms"]]
    LMS = [i ** 3 for i in LMS]
    X, Y, Z = (row[0] * LMS[0] + row[1] * LMS[1] + row[2] * LMS[2] for row in OKLAB_MATRICES["lms to xyz"])

    if xyz_illuminant != Illuminant.CSS_D65:
        X, Y, Z = xh.apply_chromatic_adaptation(
            (X, Y, Z), Illuminant.CSS_D65, xyz_illuminant, Observer.DEG_2, adaptation)
    return ih.return_scale((X, Y, Z), output)


def oklab_to_oklch(*OKLAB: NumericColor) -> TupleTriplet:
    """### Converts an Oklab color to OkLCh: lightness, chroma and hue angle

    A chroma of 0.000004 or less gives the hue 0: CSS Color 4 makes the hue powerless (`none`) there, with the \
        same limit in its sample code.

    ### Args:
        `OKLAB` (NumericColor): L, a, b in 3 consecutive int or float values, or list/tuple containing the same: \
            L 0 or more (0 at black, 1 at white; below 0 only for imaginary colors), a and b with no fixed range

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L is below 0 while \
            `settings.allow_imaginary_colors` is False

    Reference 1 (CSS Color 4, 9.5, the powerless hue): https://www.w3.org/TR/css-color-4/#lab-to-lch
    Reference 2 (CSS Color 4, the chroma limit in the sample code, section 19): \
        https://www.w3.org/TR/css-color-4/#color-conversion-code

    ### Returns:
        TupleTriplet: L, C, h as floats: L as in the input, C 0 or more (about 0.4 at most for real colors), and \
            h in degrees (0-360, 360 excluded)
    """
    L, A, B = ih.check_numbers(OKLAB, 3, "L, a, b")
    if not settings.allow_imaginary_colors:
        ih.check_limits((L,), ((0, inf),), ("L",))

    # C = (a^2 + b^2)^(1/2) and h = arctan(b/a), in degrees from 0 to 360, as for CIE LCh(ab)
    C = sqrt(A ** 2 + B ** 2)
    # atan2 picks the quadrant from the signs of a and b
    H = ih.wrap_hue(degrees(atan2(B, A))) if C > 0.000004 else 0.0
    return float(L), C, H


def oklch_to_oklab(*OKLCH: NumericColor) -> TupleTriplet:
    """### Converts an OkLCh color (lightness, chroma, hue angle) to Oklab, the inverse of `oklab_to_oklch`

    ### Args:
        `OKLCH` (NumericColor): L, C and h in 3 consecutive int or float values, or list/tuple containing the \
            same: L 0 or more (0 at black, 1 at white; below 0 only for imaginary colors), C 0 or more, and h in \
            degrees (any angle)

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If there aren't 3 values, a value is NaN or infinite, C is negative, or L is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet: L, a, b as floats
    """
    L, C, H = ih.check_numbers(OKLCH, 3, "L, C, h")
    ih.check_limits((C,), ((0, inf),), ("C",))
    if not settings.allow_imaginary_colors:
        ih.check_limits((L,), ((0, inf),), ("L",))

    # a = C * cos(h) and b = C * sin(h), as for CIE LCh(ab)
    H = radians(H)
    return float(L), C * cos(H), C * sin(H)


def xyz_to_yxy(
    *XYZ: NumericColor,
    big_float: bool = True,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    output = ScaleOut.DIRECT) -> YxyTriplet:
    """### Converts XYZ color to Yxy

    #### x and y are chromaticity coordinates (fractions, in range 0-1 for real colors) in every \
        output. Only Y follows the output scale.

    ### Args:
        `XYZ` (NumericColor): XYZ values in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) or \
            list/tuple containing the same
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `illuminant` (Illuminant, optional): The illuminant of the XYZ values. Only used for black (X = Y = Z = 0), \
            which has no chromaticity of its own and gets the x, y of this illuminant's white. Defaults to D65.
        `observer` (Observer, optional): The observer for the illuminant's white. Defaults to DEG_2.
        `output` (ScaleOut, optional): The output format of Y, see `ScaleOut`. The scale is 0-100. \
            x and y aren't rounded. They are in range 0-1 for colors inside the spectral locus.

    ### Raises:
        ValueError: If X + Y + Z is 0 for a color that isn't black (a color outside the spectral locus with \
            no chromaticity)

    ### Returns:
        YxyTriplet: Y, x, y
    """
    X, Y, Z = ih.check_xyz(XYZ, big_float=big_float, normalized=True)
    illuminant, observer, *_ = ih.check_colorimetry(illuminant=illuminant, observer=observer)

    # x = X / (X + Y + Z) is undefined for black, so it gets the chromaticity of the reference white.
    # Xc, Yc, Zc are only for the chromaticity: Y stays as it is, since it's part of the output.
    Xc, Yc, Zc = X, Y, Z
    if X + Y + Z == 0:
        if (X, Y, Z) != (0, 0, 0):
            raise ValueError(f"X, Y, Z = {(X, Y, Z)} add up to 0, so they have no chromaticity!")
        Xc, Yc, Zc = ILLUMINANTS[observer][illuminant]
    x, y = Xc / (Xc + Yc + Zc), Yc / (Xc + Yc + Zc)
    # Only Y has the 0-100 scale; x and y are fractions and are never rounded
    return ih.return_scale((Y, x, y), output, scales=(100, 1, 1), rounded=(True, False, False))


def yxy_to_xyz(*Yxy: NumericColor, big_float: bool = True, output = ScaleOut.DIRECT) -> TupleTriplet:
    """### Converts Yxy color to XYZ

    ### Args:
        `Yxy` (NumericColor): Y as an int(0, 100), float(0, 100) or float(0, 1), and x, y as \
            chromaticity coordinates in range 0-1, in 3 consecutive values or a list/tuple containing the same. \
            Imaginary colors can have Y below 0 and x, y outside 0-1.
        `big_float` (bool, optional): Whether a float Y is on the 0-100 scale (an int Y always is). Defaults to True.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If there aren't 3 values, a value is NaN or infinite, y is 0 for a color that isn't black, \
            or, while `settings.allow_imaginary_colors` is False, Y is below 0, x or y is outside 0-1, or \
            x + y is above 1

    ### Returns:
        TupleTriplet: X, Y, Z
    """
    Y, x, y = ih.check_yxy(Yxy, big_float=big_float)

    # y can only be 0 for black, where X = Y = Z = 0
    X, Z = (x * Y / y, (1 - x - y) * Y / y) if y else (0.0, 0.0)
    return ih.return_scale((X, Y, Z), output)


def xyz_to_dcdm(
    *XYZ: NumericColor,
    big_float: bool = True,
    absolute: bool = False,
    depth: int = 12,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Encodes XYZ values to the DCDM X'Y'Z' values of digital cinema

    DCDM (Digital Cinema Distribution Master) stores CIE 1931 XYZ as it is, with no RGB primaries and no \
        chromatic adaptation: X, Y and Z are each encoded with the DCDM curve, see `transfer_functions.dcdm`.

    ### Args:
        `XYZ` (NumericColor): X, Y, Z as 3 values or a list/tuple containing the same. Relative: as in the other \
            XYZ functions, int(0, 100), float(0, 100) or float(0, 1). Absolute: ints or floats in cd/m^2.
        `big_float` (bool, optional): Whether relative float XYZ values are in range 0-100. Defaults to True.
        `absolute` (bool, optional): False reads the values as relative, with Y = 100 (or 1) at the reference \
            white of cinema, 48 cd/m^2. True reads them in cd/m^2. Defaults to False.
        `depth` (int | float): The bit depth of the output codes. Defaults to 12-bit (range 0-4095), the depth \
            DCI requires.
        `output` (RGBOut, optional): The output format, see `RGBOut`, for X', Y', Z' instead of R, G, B. \
            Defaults to RGBOut.ROUND.

    ### Raises:
        TypeError: If `absolute` isn't a bool, or a value isn't a number
        ValueError: If a value is below 0 or above 52.37 cd/m^2 (relative: above 109.1 or 1.091), the largest \
            value the codes can hold

    Reference 1 (ITU-T H.273, Table 3, value 17, which relates 1 to 48 cd/m^2): https://www.itu.int/rec/T-REC-H.273
    Reference 2 (DCI Digital Cinema System Specification 1.5.1, 3.2.2.2, the 12-bit codes): \
        https://documents.dcimovies.com/DCSS/release/1.5.1/

    ### Returns:
        HexOrTuple: X', Y', Z' in the form set by `output`
        >>> xyz_to_dcdm(100, 100, 100)
        (3960, 3960, 3960)
    """
    if not isinstance(absolute, bool):
        raise TypeError(f"absolute must be a bool, got {absolute!r}!")
    depth = ih.check_depth(depth)

    # Check values integrity, and get them in cd/m^2
    if absolute:
        X, Y, Z = (float(i) for i in ih.check_numbers(XYZ, 3, "X, Y, Z"))
    else:
        # Relative values have 1 at the 48 cd/m^2 white
        X, Y, Z = (48 * i for i in ih.check_xyz(XYZ, normalized=True, big_float=big_float))
    # The codes leave room above the white: 48 cd/m^2 encodes to 3960 (at 12 bits), and the largest
    # code, 4095, is 52.37 cd/m^2
    ih.check_limits((X, Y, Z), ((0, 52.37),) * 3, ("X in cd/m^2", "Y in cd/m^2", "Z in cd/m^2"))

    encoded = tf.dcdm((X, Y, Z), depth=depth, output=RGBOut.NORMALIZED)
    return ih.return_rgb(encoded, depth=depth, normalized_input=True, clamp=False, output=output)


def dcdm_to_xyz(*encoded: AnyColor, absolute: bool = False, depth: int = 12, output = ScaleOut.DIRECT) -> TupleTriplet:
    """### Decodes the DCDM X'Y'Z' values of digital cinema to XYZ values

    DCDM (Digital Cinema Distribution Master) stores CIE 1931 XYZ as it is, with no RGB primaries and no \
        chromatic adaptation: X', Y' and Z' are each decoded with the DCDM curve, see `transfer_functions.dcdm`.

    ### Args:
        `encoded` (AnyColor): The encoded X', Y', Z' as a hex string, 3 values or a list/tuple containing the same: ints are \
            codes in range 0-4095 (at 12 bits), floats are in range 0-1
        `absolute` (bool, optional): False gives relative values, with Y = 100 (or 1) at the reference white of \
            cinema, 48 cd/m^2. True gives them in cd/m^2. Defaults to False.
        `depth` (int | float): The bit depth of the input codes. Defaults to 12-bit (range 0-4095), the depth \
            DCI requires.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. Relative values have the scale 0-100. \
            Absolute values are in cd/m^2 for every output: `ROUND` rounds them, `NORMALIZED` and `DIRECT` \
            give them as they are.

    ### Raises:
        TypeError: If `absolute` isn't a bool, or a value isn't a number
        ValueError: If a value is outside 0-4095 (at 12 bits) or 0-1

    Reference 1 (ITU-T H.273, Table 3, value 17, which relates 1 to 48 cd/m^2): https://www.itu.int/rec/T-REC-H.273
    Reference 2 (DCI Digital Cinema System Specification 1.5.1, 3.2.2.2, the 12-bit codes): \
        https://documents.dcimovies.com/DCSS/release/1.5.1/

    ### Returns:
        TupleTriplet: X, Y, Z. Relative values can pass 100 (or 1): the codes reach 52.37 cd/m^2.
    """
    if not isinstance(absolute, bool):
        raise TypeError(f"absolute must be a bool, got {absolute!r}!")
    depth = ih.check_depth(depth)

    # Check values integrity
    encoded = ih.check_color(encoded, depth=depth, normalized=True)
    # Decode to cd/m^2
    X, Y, Z = tf.dcdm(encoded, decode=True, depth=depth)

    if absolute:
        return ih.return_scale((X, Y, Z), output, scales=1)
    # Relative values have 1 at the 48 cd/m^2 white
    return ih.return_scale((X / 48, Y / 48, Z / 48), output)


def rgb_to_cmyk(*color: AnyColor, depth: int = 8, formula = CMYKFormula.MULTIPLICATIVE,
                output = ScaleOut.ROUND) -> CMYKColor:
    """### Takes a color and returns its CMYK (Cyan, Magenta, Yellow, Key) representation

    #### N/B: This is a device CMYK formula without color management. It works on the RGB values \
        directly, so no white point, inks or paper are involved. Color-managed applications \
        convert through an ICC output profile, so their results differ and depend on the output device.

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `formula` (CMYKFormula, optional): MULTIPLICATIVE or POSTSCRIPT (see CMYKFormula). Defaults to MULTIPLICATIVE.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    - Reference for POSTSCRIPT: Adobe PostScript Language Reference, 3rd edition, 7.2.3:
        https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
    - Reference for POSTSCRIPT: ISO 32000-1:2008 (PDF 1.7), 10.3.4:
        https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf

    ### Returns:
        CMYKColor: Cyan, Magenta, Yellow, Key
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

    return ih.return_scale((C, M, Y, K), output)


def cmyk_to_rgb(*CMYK: NumericColor, formula = CMYKFormula.MULTIPLICATIVE, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts CMYK to RGB values

    #### N/B: This is a device CMYK formula without color management. It works on the CMYK values \
        directly, so no white point, inks or paper are involved. Color-managed applications \
        convert through an ICC output profile, so their results differ and depend on the output device.

    ### Args:
        `CMYK` (NumericColor): Consecutive values either int in range 0-100 or float in range 0-1 \
            or a CMYK list/tuple(C, M, Y, K) with the same values.
        `formula` (CMYKFormula, optional): MULTIPLICATIVE or POSTSCRIPT (see CMYKFormula). Defaults to MULTIPLICATIVE.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    - Reference for POSTSCRIPT: Adobe PostScript Language Reference, 3rd edition, 7.2.4:
        https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
    - Reference for POSTSCRIPT: ISO 32000-1:2008 (PDF 1.7), 10.3.5:
        https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # Check values integrity
    CMYK = ih.check_numbers(CMYK, 4, "C, M, Y, K")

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


def convert_range(value: int | float, old_range: tuple | list, new_range: tuple | list) -> float:
    """### This function converts a number that's in a given range to one in a new range

    The ends are mapped in the order given: the first of `old_range` to the first of `new_range` and the \
        second to the second, so a range can be reversed: 25 in (0, 100) is 75 in (100, 0).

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
    (value,) = ih.check_numbers((value,), 1, "value")
    old_start, old_end = ih.check_numbers((old_range,), 2, "old_range")
    new_start, new_end = ih.check_numbers((new_range,), 2, "new_range")
    if old_start == old_end or new_start == new_end:
        raise ValueError("Neither range can have two equal ends!")

    return float((value - old_start) * (new_end - new_start) / (old_end - old_start) + new_start)


def rgb_to_ycbcr(
    *color: AnyColor,
    standard = YCbCrStandard.BT_601,
    depth: int = 8,
    target_depth: int | None = None,
    legal: bool = True,
    output = ScaleOut.ROUND) -> TupleTriplet:
    """### Takes an R'G'B' color and returns its Y'CbCr representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    #### Y' is luma: a weighted sum of the gamma-encoded R'G'B' values, not the luminance Y of XYZ.

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255 or \
            float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `standard` (YCbCrStandard, optional): The standard, which sets the luma weights. Defaults to BT_601.
        `depth` (int, optional): The bit depth of the input RGB values. Defaults to 8.
        `target_depth` (int | None, optional): The bit depth of the output code values, for example 10 for \
            10-bit codes from 8-bit RGB. None uses `depth`. Defaults to None.
        `legal` (bool, optional): Legal (studio, narrow) range codes, used by video, or full range codes. \
            Full range with BT_601 at 8 bits is JPEG's Y'CbCr (ITU-T T.871). Defaults to True.
        `output` (ScaleOut, optional): The output format. Y'CbCr has no 0-100 scale:
        *     `ROUND` returns int code values. Legal range: Y' in range 16-235 and Cb, Cr in range 16-240 \
            (x 4 at 10 bits). Full range: all three in range 0-255, with Cb, Cr centered on 128. \
            For int and hex input they're computed in integers, so they're exact, x.5 ties included
        *     `DIRECT` returns the same code values as floats, not clipped
        *     `NORMALIZED` returns the signals E'Y in range 0-1 and E'CB, E'CR in range -0.5 to 0.5

    - Reference ITU-T H.273, 8.3 (both ranges, any bit depth): https://www.itu.int/rec/T-REC-H.273
    - Reference ITU-T T.871, 7 (JPEG): https://www.itu.int/rec/T-REC-T.871
    - Reference ITU-R BT.601-7, 2.5:
        https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
    - Reference ITU-R BT.709-6, items 3.2 to 3.4:
        https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
    - Reference ITU-R BT.2020-2, Table 4:
        https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf

    ### Returns:
        TupleTriplet: Y', Cb, Cr
    """
    # Ints for int and hex input, floats for float input
    depth = ih.check_depth(depth)
    target_depth = depth if target_depth is None else ih.check_depth(target_depth)
    R, G, B = ih.check_color(color, normalized=None, depth=depth)
    max_value = (2 ** depth) - 1
    target_max_value = (2 ** target_depth) - 1

    # Int input to ROUND codes, in integers. With floats, a code that is exactly x.5 can come out as
    # x.4999... or x.5000...1 and round either way.
    if output == ScaleOut.ROUND and isinstance(R, int):
        kr, kb, denom = ih.ycbcr_integer_weights(standard)

        # With Kr = kr / denom, Kb = kb / denom and R, G, B divided by max_value, the signals are
        # E'Y = ny / (denom * max_value), E'CB = nb / (max_value * db) and E'CR = nr / (max_value * dr)
        ny = kr * R + (denom - kr - kb) * G + kb * B
        nb, nr = denom * B - ny, denom * R - ny
        db, dr = 2 * (denom - kb), 2 * (denom - kr)
        dy = denom * max_value

        # Each code value as a fraction n / d of the same quantization as below (H.273, 8.3)
        if legal:
            # Using bitwise operators, below is a less accurate alternative calculation with
            # integer output with nearest bitwise value output (BT.601, 8 bits, int R, G, B):
            # Y = 16 + (((R<<6) + (R<<1)+(G<<7) + G + (B<<4)+(B<<3) + B) >> 8)
            # Cb = 128 + ((-((R<<5) + (R<<2) + (R<<1)) - ((G<<6) + (G<<3)+ (G<<1)) + (B<<7) - (B<<4)) >> 8)
            # Cr = 128 + ((R<<7) - (R<<4) - ((G<<6) + (G<<5) - (G<<1)) - ((B<<4) + (B<<1)) >> 8)

            # The 2^(n - 8) scale of the target depth multiplies the numerator above 8 bits and divides
            # it below
            up, down = (2 ** (target_depth - 8), 1) if target_depth >= 8 else (1, 2 ** (8 - target_depth))
            ny = (219 * ny + 16 * dy) * up
            nb = (224 * nb + 128 * max_value * db) * up
            nr = (224 * nr + 128 * max_value * dr) * up
            dy, db, dr = dy * down, max_value * db * down, max_value * dr * down
        else:
            # target_max_value * E' (+ the middle code for Cb and Cr)
            mid = 2 ** (target_depth - 1)
            ny = target_max_value * ny
            nb = target_max_value * nb + mid * max_value * db
            nr = target_max_value * nr + mid * max_value * dr
            db, dr = max_value * db, max_value * dr

        # Round(n / d) = Floor(n / d + 1/2) = (2n + d) // 2d, clipped to the code range
        return (min(max((2 * ny + dy) // (2 * dy), 0), target_max_value),
                min(max((2 * nb + db) // (2 * db), 0), target_max_value),
                min(max((2 * nr + dr) // (2 * dr), 0), target_max_value))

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
    # Float noise can put them a hair outside their range: yellow's Cb is -0.5000000000000001
    Y, Cb, Cr = min(max(Y, 0.0), 1.0), min(max(Cb, -0.5), 0.5), min(max(Cr, -0.5), 0.5)
    if output == ScaleOut.NORMALIZED:
        return Y, Cb, Cr

    # Quantization (ITU-T H.273, 8.3, eq. 30 to 32 and 36 to 38):
    # * Legal (narrow) range: D = (219 E'Y + 16) * 2^(n - 8) and D = (224 E'C + 128) * 2^(n - 8), as in
    #   BT.601-7 2.5.3 and BT.709-6 item 3.4
    # * Full range: D = (2^n - 1) E'Y and D = (2^n - 1) E'C + 2^(n - 1). With the BT.601 weights at 8 bits,
    #   this is JPEG's Y'CbCr (ITU-T T.871, 7)
    if legal:
        scale = 2 ** (target_depth - 8)
        Y, Cb, Cr = (219 * Y + 16) * scale, (224 * Cb + 128) * scale, (224 * Cr + 128) * scale
    else:
        mid = 2 ** (target_depth - 1)
        Y, Cb, Cr = target_max_value * Y, target_max_value * Cb + mid, target_max_value * Cr + mid

    match output:
        case ScaleOut.ROUND:
            # The standards round halves up, Round(x) = Floor(x + 0.5) (H.273 eq. 8, T.871 7, BT.601-7 2.5.3),
            # unlike Python's round(), and clip to the code range (H.273 Clip1, T.871 7): at 8 bits the full
            # range Cb and Cr reach 255.5
            return tuple(min(max(floor(i + 0.5), 0), target_max_value) for i in (Y, Cb, Cr))
        case ScaleOut.DIRECT:
            return Y, Cb, Cr
        case _:
            raise TypeError("Wrong output type!")


def ycbcr_to_rgb(
    *YCbCr: NumericColor,
    standard = YCbCrStandard.BT_601,
    depth: int = 8,
    target_depth: int | None = None,
    legal: bool = True,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes a Y'CbCr color and returns its R'G'B' representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `YCbCr` (NumericColor): Y', Cb, Cr either as int code values (legal range: Y' in range \
            16-235 and Cb, Cr in range 16-240 at 8 bits; full range: 0-255), as floats E'Y in range 0-1 and \
            E'CB, E'CR in range -0.5 to 0.5, or a tuple/list with the same values
        `legal` (bool, optional): Whether int code values are legal (studio, narrow) range or full range \
            (JPEG with BT_601 at 8 bits). Floats are the same in both. Defaults to True.
        `standard` (YCbCrStandard, optional): The standard, which sets the luma weights. Defaults to BT_601.
        `depth` (int, optional): The bit depth of the input code values. Defaults to 8.
        `target_depth` (int | None, optional): The bit depth of the output RGB values, for example 8 for 8-bit \
            RGB from 10-bit codes. None uses `depth`. Defaults to None.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    - Reference: as in rgb_to_ycbcr

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    depth = ih.check_depth(depth)
    target_depth = depth if target_depth is None else ih.check_depth(target_depth)
    Y, Cb, Cr = ih.check_ycbcr(YCbCr, depth=depth, legal=legal)
    Kr, Kb = ih.check_ycbcr_standard(standard)
    Kg = 1 - Kr - Kb

    # Invert the colour-difference signals of rgb_to_ycbcr, then E'Y = Kr E'R + Kg E'G + Kb E'B for E'G
    R = Y + 2 * (1 - Kr) * Cr
    B = Y + 2 * (1 - Kb) * Cb
    G = (Y - Kr * R - Kb * B) / Kg

    return ih.return_rgb((R, G, B), normalized_input=True, depth=target_depth, output=output)
