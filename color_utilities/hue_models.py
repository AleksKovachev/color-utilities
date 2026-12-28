"""Conversions between RGB and the hue models: HSL, HLS, HSV, HSI, HSP, HCL and IHLS, and between two hue models"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import acos, atan, copysign, cos, degrees, exp, inf, isfinite, pi, radians, sin, sqrt, tan

from ._internal import inputs, numeric, outputs
from ._kernels import gamut as gamut_kernels
from ._kernels import hue_models as hue_kernels
from .options import RGBOut, HueOut, ColorModel, Gamut, GamutMapping
from .types import AnyColor, HexOrTuple, HueTriplet, NumericColor, TupleTriplet

__all__ = [
    "RGB_to_HSL", "RGB_to_HLS", "HLS_to_RGB", "HSL_to_RGB", "RGB_to_HSV", "HSV_to_RGB",
    "HSV_to_HSL", "HSL_to_HSV", "RGB_to_HSI", "HSI_to_RGB", "RGB_to_HSP", "HSP_to_RGB",
    "RGB_to_HCL", "HCL_to_RGB", "RGB_to_IHLS", "IHLS_to_RGB", "HSV_to_HSI", "HSV_to_HSP",
    "HSL_to_HSI", "HSL_to_HSP", "HSI_to_HSV", "HSI_to_HSL", "HSI_to_HSP", "HSP_to_HSV",
    "HSP_to_HSL", "HSP_to_HSI"]


def RGB_to_HSL(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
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

    ### References:
        - Wikipedia, HSL and HSV, from RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#From_RGB
        - CSS Color 4, 7.2 (rgbToHsl): https://www.w3.org/TR/css-color-4/#rgb-to-hsl
    """
    # Check color integrity
    R, G, B = inputs.check_color(color, normalized=True, depth=depth)

    # Get the minimum and maximum of the channels and their sum and delta
    Cmax = max(R, G, B)
    Cmin = min(R, G, B)
    sum_ = Cmax + Cmin
    delta = Cmax - Cmin

    # Find Lightness
    L = sum_ / 2

    # If all elements have the same values, then the color is in the grayscale.
    if Cmin == Cmax:
        return outputs.return_HSW((0.0, 0.0, L), normalized_input=True, output=output)

    # Find Saturation and Hue
    S = 0 if delta == 0 else (delta / (1 - abs(2 * L - 1)))

    H = hue_kernels.get_hue(R, G, B)

    return outputs.return_HSW((H, S, L), normalized_input=True, output=output)


def RGB_to_HLS(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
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

    ### References:
        - Python's colorsys module, rgb_to_hls: https://github.com/python/cpython/blob/3.13/Lib/colorsys.py
    """
    RGB = inputs.check_color(color, normalized=True, depth=depth)

    # Get the minimum and maximum of the channels and their sum and delta
    Cmax = max(RGB)
    Cmin = min(RGB)
    sum_ = Cmax + Cmin
    delta = Cmax - Cmin

    # Find Lightness
    L = sum_ / 2

    # If all elements have the same values, then the color is in the grayscale.
    if Cmin == Cmax:
        return outputs.return_HSW((0.0, L, 0.0), normalized_input=True, output=output)

    # Find Saturation
    S = delta / sum_ if L <= 0.5 else delta / (2 - sum_)

    # Find Hue
    H = hue_kernels.get_hue(*RGB)

    return outputs.return_HSW((H, L, S), normalized_input=True, output=output)


def HLS_to_RGB(*HLS: NumericColor, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts HLS values to RGB

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HLS` (NumericColor): Hue, Lightness, Saturation in either int range H 0-360, LS range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - Python's colorsys module, hls_to_rgb: https://github.com/python/cpython/blob/3.13/Lib/colorsys.py
        - https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_RGB
    """
    depth = inputs.check_depth(depth)

    # Check values integrity
    H, L, S = inputs.check_HSW(HLS, output=HueOut.NORMALIZED)

    def hue_to_RGB(m1: float, m2: float, H1: float) -> float:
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
        return outputs.return_RGB((L, L, L), normalized_input=True, depth=depth, output=output)

    m2 = L * (1 + S) if L < 0.5 else L + S - (L * S)
    m1 = 2 * L - m2

    res = hue_to_RGB(m1, m2, H + 1/3), hue_to_RGB(m1, m2, H), hue_to_RGB(m1, m2, H - 1/3)
    return outputs.return_RGB((res), normalized_input=True, depth=depth, output=output)


def HSL_to_RGB(*HSL: NumericColor, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts HSL values to RGB

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSL` (NumericColor): hue, saturation, lightness either in int H range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - Wikipedia, HSL and HSV: https://en.wikipedia.org/wiki/HSL_and_HSV
    """
    depth = inputs.check_depth(depth)

    # Check values integrity
    H, S, L = inputs.check_HSW(HSL, output=HueOut.NORMALIZED)
    RGB = hue_kernels.HSL_to_RGB(H, S, L)

    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, output=output)


def RGB_to_HSV(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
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

    ### References:
        - Smith, "Color Gamut Transform Pairs", SIGGRAPH 1978: http://alvyray.com/Papers/CG/color78.pdf
        - Wikipedia, HSL and HSV, from RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#From_RGB
    """
    # Check color integrity
    R, G, B = inputs.check_color(color, normalized=True, depth=depth)

    # Get the minimum and maximum of the channels and their delta
    Cmax = max(R, G, B)
    Cmin = min(R, G, B)
    delta = Cmax - Cmin

    # Find Saturation and Value
    S = 0 if Cmax == 0 else delta / Cmax
    V = Cmax

    # If all elements have the same values, then the color is in the grayscale.
    if Cmax == Cmin:
        return outputs.return_HSW((0.0, 0.0, V), normalized_input=True, output=output)

    # Find Hue
    H = hue_kernels.get_hue(R, G, B)

    return outputs.return_HSW((H, S, V), normalized_input=True, output=output)


def HSV_to_RGB(*HSV: NumericColor, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts HSV values to RGB
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-360, SV range 0-100, \
            float range 0-1 or H in int range 0-359, SV in float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - Smith, "Color Gamut Transform Pairs", SIGGRAPH 1978: http://alvyray.com/Papers/CG/color78.pdf
        - Smith & Lyons, "HWB", JGT 1996: http://alvyray.com/Papers/CG/HWB_JGTv208.pdf
    """
    depth = inputs.check_depth(depth)

    # Check values integrity
    H, S, V = inputs.check_HSW(HSV, output=HueOut.NORMALIZED)

    # If all elements have the same values, then the color is in the grayscale
    if S == 0:
        return outputs.return_RGB((V, V, V), normalized_input=True, depth=depth, output=output)

    # Find primary and secondary color on the color wheel (Smith's hexcone model).
    # Smith, "Color Gamut Transform Pairs" and  Smith & Lyons, "HWB"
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

    return outputs.return_RGB((R, G, B), normalized_input=True, output=output, depth=depth)


def HSV_to_HSL(*HSV: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSV values to HSL

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Lightness

    ### References:
        - Joblove & Greenberg (SIGGRAPH 1978): https://doi.org/10.1145/965139.807362
        - CSS Color 4, 7.2 (rgbToHsl): https://www.w3.org/TR/css-color-4/#rgb-to-hsl
    """
    # Check values integrity
    H, S, V = inputs.check_HSW(HSV, output=HueOut.NORMALIZED)

    # Find Lightness
    L = ((1/2) * V) * (2 - S)
    # Find Saturation for HSL using Saturation from HSV. Black (L = 0) and white (L = 1) are grey.
    # Joblove & Greenberg (SIGGRAPH 1978) leave their saturation undefined. CSS Color 4, 7.2 (rgbToHsl) sets it to 0.
    S = 0.0 if L in (0, 1) else (V * S) / (1 - abs(2 * L - 1))

    return outputs.return_HSW((H, S, L), normalized_input=True, output=output)


def HSL_to_HSV(*HSL: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSL to HSV values

    ### Args:
        `HSL` (NumericColor): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Value

    ### References:
        - Wikipedia, HSL and HSV, HSL to HSV: https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_HSV
    """
    # Check values integrity
    H, S, L = inputs.check_HSW(HSL, output=HueOut.NORMALIZED)

    # Find Value
    V = ((2 * L) + S * (1 - abs(2 * L - 1))) / 2
    # Find Saturation for HSV using Saturation from HSL. Black (V = 0) is grey,
    # so its saturation is 0, as in Smith & Lyons' RGB_to_HSV (see HSV_to_RGB)
    S = 0.0 if V == 0 else (2 * (V - L)) / V

    return outputs.return_HSW((H, S, V), normalized_input=True, output=output)


def RGB_to_HSI(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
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

    ### References:
        - Wikipedia, HSL and HSV, the intensity: https://en.wikipedia.org/wiki/HSL_and_HSV#Lightness
        - Wikipedia, HSL and HSV, the HSI saturation: https://en.wikipedia.org/wiki/HSL_and_HSV#Saturation
    """
    # Check color integrity
    R, G, B = inputs.check_color(color, normalized=True, depth=depth)

    # Find Hue, Saturation, Intensity
    I = (R + G + B) / 3
    S = 1 - 3 / (R + G + B) * min(R, G, B) if I > 0 else 0.0
    H = hue_kernels.get_hue(R, G, B)

    return outputs.return_HSW((H, S, I), normalized_input=True, output=output)


def HSI_to_RGB(
    *HSI: NumericColor,
    depth: int = 8,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts HSI values to RGB

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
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

    ### References:
        - Wikipedia, HSL and HSV, HSI to RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#HSI_to_RGB
    """
    depth = inputs.check_depth(depth)
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")

    # Check values integrity
    H, S, I = inputs.check_HSW(HSI, output=HueOut.NORMALIZED)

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
        RGB = gamut_kernels.map_encoded_sRGB(RGB, mapping)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=depth)

    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, clamp=False, output=output)


def RGB_to_HSP(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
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

    ### Returns:
        HueTriplet: Hue, Saturation, Perceived brightness

    ### References:
        - http://alienryderflex.com/hsp.html
    """
    # Check color integrity
    R, G, B = inputs.check_color(color, depth=depth, normalized=True)

    # Calculate Weighted Euclidean Norm of the R, G, B Vector (Perceived brightness)
    P = (0.299 * R * R + 0.587 * G * G + 0.114 * B * B) ** 0.5

    # Check if color is in grayscale.
    if R == G == B:
        return outputs.return_HSW((0.0, 0.0, P), normalized_input=True, output=output)

    # Get Hue and Saturation
    H = hue_kernels.get_hue(R, G, B)
    S = (max(R, G, B) - min(R, G, B)) / max(R, G, B)

    return outputs.return_HSW((H, S, P), normalized_input=True, output=output)


def HSP_to_RGB(*HSP: NumericColor, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes an HSP color and returns RGB values.

    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int | float): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    The weights 0.299, 0.587 and 0.114 are those of ITU-R BT.601 luma, but HSP applies them to squared values.

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - http://alienryderflex.com/hsp.html
        - ITU-R BT.601-7, 2.5.1, the weights: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
    """
    depth = inputs.check_depth(depth)

    # Check values integrity
    H, S, P = inputs.check_HSW(HSP, output=HueOut.NORMALIZED)

    def wrap(HSP: tuple | list, c1: float, c2: float, c3: float, S1: bool) -> tuple[float, float, float]:
        """### This is an internal helper function for the HSP_to_RGB function to lift off some of the calculations.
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

    return outputs.return_RGB((R, G, B), depth=depth, normalized_input=True, output=output)


def RGB_to_HCL(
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
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255 \
                or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `gamma` (int | float, optional): The paper's correction factor, which scales C and L up as the share \
            of white grows, 0 or more. Defaults to 3, the paper's value.
        `Y0` (int | float, optional): Divides `gamma`, above 0: only gamma / Y0 matters. Defaults to 100, \
            the paper's value.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format of H, see `HueOut`. C and L aren't scaled: their \
            range depends on `gamma` and `Y0`, and only `ROUND` rounds them. With the defaults and 8 bits, \
            C is up to 170 and L up to about 135.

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

    ### References:
        - https://en.wikipedia.org/wiki/HCL_color_space
        - https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
        - The author's code: https://www.mathworks.com/matlabcentral/fileexchange/133897-rgb2hcl
    """
    gamma, Y0 = inputs.check_numbers((gamma, Y0), 2, "gamma and Y0")
    inputs.check_limits((gamma,), ((0, inf),), ("gamma",))
    if Y0 <= 0:
        raise ValueError(f"Y0 must be above 0, got {Y0}!")

    # Check color integrity
    if output in {HueOut.NORMALIZED, HueOut.HALF_NORMALIZED}:
        R, G, B = inputs.check_color(color, depth=depth, normalized=True)
    else:
        R, G, B = inputs.check_color(color, depth=depth)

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

    # To allow hue values to vary in a larger interval going from -180 to 180 degrees (eq. 5).
    # The paper prints 3/4 H - 180 for the last case. The author's own RGB2HCL code uses 2/3 H - pi,
    # which joins up with blue at -120 degrees.
    if R < G:
        H = 2/3 * H - pi if G < B else pi + 4/3 * H
    else:
        H = 4/3 * H if G < B else 2/3 * H
    # 0-360 degrees like the other hue outputs: red 0, yellow 60, green 120, cyan 180, blue 240,
    # magenta 300 (the paper's figure 3-d). A tiny negative angle gives 360.0, which is 0.
    H = float(numeric.wrap_hue(degrees(H)))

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
            return numeric.round_half_up(H) % 360, numeric.round_half_up(C), numeric.round_half_up(L)
        case HueOut.NORMALIZED:
            return H/360, C, L
        case HueOut.HALF_NORMALIZED:
            return H, C, L
        case HueOut.DIRECT:
            return H, C, L
        case _:
            raise TypeError("Wrong output type!")


def HCL_to_RGB(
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
            big float) C and L, as `RGB_to_HCL` gives them for the same depth. Defaults to 8-bit (range 0-255)
        `big_float` (bool, optional): Whether float C and L are in range 0-255 (and a float H in degrees) \
            rather than in range 0-1 (H too, when it's a float). Defaults to True.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: This is Sarifuddin & Missaoui's HCL, calculated directly from RGB. It isn't CIE LCh(uv) or \
        LCh(ab), the polar forms of CIELUV and CIELAB, which some libraries also call HCL.

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### Raises:
        TypeError: If `gamma` or `Y0` isn't an int or a float
        ValueError: If `gamma` is below 0, `Y0` isn't above 0, or gamma / Y0 is so large that Q overflows \
            (from about 700)

    ### References:
        - https://en.wikipedia.org/wiki/HCL_color_space
        - https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
        - The author's code: https://www.mathworks.com/matlabcentral/fileexchange/133902-hcl2rgb
    """
    gamma, Y0 = inputs.check_numbers((gamma, Y0), 2, "gamma and Y0")
    inputs.check_limits((gamma,), ((0, inf),), ("gamma",))
    if Y0 <= 0:
        raise ValueError(f"Y0 must be above 0, got {Y0}!")

    H, C, L = inputs.check_HCL(HCL, big_float=big_float, depth=depth)

    # Black: 3C / 4L would be 0 / 0
    if L == 0:
        return outputs.return_RGB((0.0, 0.0, 0.0), normalized_input=True, depth=depth, output=output)

    # The paper gives no inverse. These are the equations of the author's HCL2RGB code (linked in
    # the docstring), which colour-science's HCL_to_RGB also uses.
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

    return outputs.return_RGB((R, G, B), normalized_input=True, depth=depth, output=output)


def RGB_to_IHLS(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
    """### Takes an RGB color and returns its IHLS (Improved HLS: Hue, Luminance, Saturation) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either int in range 0-255 or \
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue (degrees), Luminance, Saturation

    #### N/B: The Hue differs from the one of HSL, HSV, HSI and the get_hue function by up to about 1.1 degrees, \
        so the rounded values differ for most colors.

    ### References:
        - https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
        - https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf
    """
    # Check color integrity
    R, G, B = inputs.check_color(color, normalized=True, depth=depth)

    Y, C1, C2 = hue_kernels.MATRIX_RGB_TO_YC1C2 @ (R, G, B)
    C = sqrt(C1**2 + C2**2)
    C1C = 0 if C == 0 else C1 / C
    # Greys (C = 0) have no hue and get 0. C1 = 0 with C > 0 is a real angle: acos(0) = 90 degrees.
    acos_C1_C2 = 0 if C == 0 else acos(C1C)

    H = pi*2 - acos_C1_C2 if C2 > 0 else acos_C1_C2
    S = max(R, G, B) - min(R, G, B)

    return outputs.return_HSW((degrees(H), Y*100, S*100), output=output)


def IHLS_to_RGB(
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
        `depth` (int, optional): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `gamut` (Gamut, optional): What to do with a combination outside the RGB range, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the RGB range and a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
        - https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf
    """
    depth = inputs.check_depth(depth)
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    # Check values integrity
    H, Y, S = inputs.check_HSW(HYS, output=HueOut.HALF_NORMALIZED)
    H = radians(H)

    k = H // (pi/3)
    Hs = H - k * (pi/3)
    C = sqrt(3) * S / (2 * sin(2 * (pi/3) - Hs))
    C1 = C * cos(H)
    C2 = -C * sin(H)

    RGB = hue_kernels.MATRIX_YC1C2_TO_RGB @ (Y, C1, C2)
    # MAP takes the values as sRGB
    if gamut == Gamut.MAP:
        RGB = gamut_kernels.map_encoded_sRGB(RGB, mapping)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=depth)
    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, clamp=False, output=output)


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
            brightest = HSV_to_RGB(H, float(S), 1.0, output=RGBOut.NORMALIZED)
            return RGB_to_HSP(brightest, output=HueOut.NORMALIZED)[2]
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
            return numeric.bisect_largest(lambda saturation: get_max_brightness(H, saturation, model) >= W)
        case ColorModel.HSI:
            # The inverse of get_max_brightness: I x (1 + S x (2 - Z) / (1 + Z)) = 1, solved for S
            if W == 0:
                return 1.0
            Z = 1 - abs((H * 6) % 2 - 1)
            return min((1 / W - 1) * (1 + Z) / (2 - Z), 1.0)
    return 1.0


def get_model_converters(model: ColorModel) -> tuple:
    """### Returns the RGB-to-model and model-to-RGB converters of a hue model (HSL, HSV, HSP or HSI)

    ### Args:
        `model` (ColorModel): HSL, HSV, HSP or HSI

    ### Raises:
        ValueError: If `model` is RGB
    """
    match model:
        case ColorModel.HSL:
            return RGB_to_HSL, HSL_to_RGB
        case ColorModel.HSV:
            return RGB_to_HSV, HSV_to_RGB
        case ColorModel.HSP:
            return RGB_to_HSP, HSP_to_RGB
        case ColorModel.HSI:
            return RGB_to_HSI, HSI_to_RGB
    raise ValueError(f"{model.name} isn't a hue model!")


def HSV_to_HSI(*HSV: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSV values to HSI

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Intensity
    """
    return RGB_to_HSI(HSV_to_RGB(*HSV, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSV_to_HSP(*HSV: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSV values to HSP

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Perceived brightness
    """
    return RGB_to_HSP(HSV_to_RGB(*HSV, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSL_to_HSI(*HSL: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSL values to HSI

    ### Args:
        `HSL` (NumericColor): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Intensity
    """
    return RGB_to_HSI(HSL_to_RGB(*HSL, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSL_to_HSP(*HSL: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSL values to HSP

    ### Args:
        `HSL` (NumericColor): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Perceived brightness
    """
    return RGB_to_HSP(HSL_to_RGB(*HSL, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSI_to_HSV(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSI values to HSV

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Value
    """
    return RGB_to_HSV(HSI_to_RGB(*HSI, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSI_to_HSL(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSI values to HSL

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Lightness
    """
    return RGB_to_HSL(HSI_to_RGB(*HSI, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSI_to_HSP(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSI values to HSP

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Perceived brightness
    """
    return RGB_to_HSP(HSI_to_RGB(*HSI, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSP_to_HSV(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSP values to HSV

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Value
    """
    return RGB_to_HSV(HSP_to_RGB(*HSP, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSP_to_HSL(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSP values to HSL

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Lightness
    """
    return RGB_to_HSL(HSP_to_RGB(*HSP, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSP_to_HSI(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSP values to HSI

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Intensity
    """
    return RGB_to_HSI(HSP_to_RGB(*HSP, output=RGBOut.NORMALIZED), depth=8, output=output)
