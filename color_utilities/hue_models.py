"""Conversions between RGB and the hue models: HSL, HLS, HSV, HSI and HSP, and between two hue models"""
# pylint: disable=invalid-name, unpacking-non-sequence
from ._internal import inputs, numeric, outputs
from ._kernels import gamut as gamut_kernels
from ._kernels import hue_models as hue_kernels
from .options import RGBOut, HueOut, ColorModel, Gamut, GamutMapping
from .types import AnyColor, HexOrTuple, HueTriplet, NumericColor

__all__ = [
    "RGB_to_HSL", "RGB_to_HLS", "HLS_to_RGB", "HSL_to_RGB", "RGB_to_HSV", "HSV_to_RGB",
    "HSV_to_HSL", "HSL_to_HSV", "RGB_to_HSI", "HSI_to_RGB", "RGB_to_HSP", "HSP_to_RGB",
    "HSV_to_HSI", "HSV_to_HSP", "HSL_to_HSI", "HSL_to_HSP", "HSI_to_HSV", "HSI_to_HSL",
    "HSI_to_HSP", "HSP_to_HSV", "HSP_to_HSL", "HSP_to_HSI"]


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
