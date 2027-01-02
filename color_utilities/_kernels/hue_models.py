"""The math of the hue models on normalized floats, with no checks and no formatting

The conversions also take one array for each value of a color, for many colors at once, and return the same form. Each \
    formula for arrays is right after the one for a single color.
"""
# pylint: disable=invalid-name
from collections.abc import Callable
from typing import Final

import numpy
from numpy import ndarray

from .._internal import numeric
from ..data.constants import YCBCR_WEIGHTS
from ..options import ColorModel, YCbCrStandard
from ..types import Triplet


def get_hue(RGB: Triplet) -> float:
    """### Returns the hue of a color, in turns

    ### Args:
        `RGB` (Triplet): Red, Green, Blue in range 0-1

    ### Returns:
        float: The hue in range 0-1 (1 excluded). A gray has no hue and gets 0.

    ### References:
        - Wikipedia, HSL and HSV, hue and chroma: https://en.wikipedia.org/wiki/HSL_and_HSV#Hue_and_chroma
        - CSS Color 4, 7.2 (rgbToHsl): https://www.w3.org/TR/css-color-4/#rgb-to-hsl
    """
    R, G, B = RGB
    if isinstance(R, ndarray):
        Cmax, Cmin = _get_extremes(RGB)
        return _get_hue_array(RGB, Cmax, Cmax - Cmin)
    # Get the minimum, maximum and their delta
    Cmax = max(R, G, B)
    Cmin = min(R, G, B)
    delta = Cmax - Cmin

    if delta == 0:
        return 0.0
    # Calculate Hue depending on the color wheel degree of the given color
    if R == Cmax:
        H = 60 * (((G - B) / delta) % 6)
    elif G == Cmax:
        H = 60 * (((B - R) / delta) + 2)
    else:
        H = 60 * (((R - G) / delta) + 4)

    # Float noise like -1e-17 % 6 = 6.0 can reach 360 degrees (1.0 in turns), which is the same hue as 0
    return numeric.wrap_hue(numeric.wrap_hue(H) / 360, 1)


def _get_hue_array(RGB: tuple[ndarray, ...], Cmax: ndarray, delta: ndarray) -> ndarray:
    """Returns the hues of many colors in turns, as `get_hue` does, from their largest values and the differences \
        between the largest and the smallest ones"""
    R, G, B = RGB
    is_gray = delta == 0
    delta = numpy.where(is_gray, 1.0, delta)
    H = numpy.where(
        R == Cmax, 60 * (((G - B) / delta) % 6),
        numpy.where(G == Cmax, 60 * (((B - R) / delta) + 2), 60 * (((R - G) / delta) + 4)))
    H = numpy.where(is_gray, 0.0, H)
    return numeric.wrap_hue_array(numeric.wrap_hue_array(H) / 360, 1)


def _get_extremes(RGB: tuple[ndarray, ...]) -> tuple[ndarray, ndarray]:
    """Returns the largest and the smallest of R, G and B of many colors"""
    R, G, B = RGB
    return numpy.maximum(numpy.maximum(R, G), B), numpy.minimum(numpy.minimum(R, G), B)


def _order_channels(region: ndarray, largest: ndarray, middle: ndarray, smallest: ndarray) -> tuple[ndarray, ...]:
    """Returns the R, G, B of many colors from their sorted values and the 60-degree region of their hues (0-5)"""
    R = numpy.choose(region, (largest, middle, smallest, smallest, middle, largest))
    G = numpy.choose(region, (middle, largest, largest, middle, smallest, smallest))
    B = numpy.choose(region, (smallest, smallest, middle, largest, largest, middle))
    return R, G, B


def RGB_to_HSL(RGB: Triplet) -> tuple[float, float, float]:
    """### Returns the HSL values of an RGB color

    ### Args:
        `RGB` (Triplet): Red, Green, Blue in range 0-1

    ### Returns:
        tuple[float, float, float]: Hue in turns (1 excluded), Saturation and Lightness, in range 0-1. A gray \
            gets the hue and saturation 0.

    ### References:
        - Wikipedia, HSL and HSV, from RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#From_RGB
        - CSS Color 4, 7.2 (rgbToHsl): https://www.w3.org/TR/css-color-4/#rgb-to-hsl
    """
    R, G, B = RGB
    if isinstance(R, ndarray):
        return _RGB_to_HSL_arrays(RGB)
    Cmax = max(R, G, B)
    Cmin = min(R, G, B)
    L = (Cmax + Cmin) / 2
    if Cmin == Cmax:
        return 0.0, 0.0, L

    # The chroma divided by the largest chroma the lightness allows. Subtracting each channel from 1
    # is more precise than subtracting their sum from 2, which can round to 0 next to white.
    sum_ = Cmax + Cmin
    S = (Cmax - Cmin) / (sum_ if sum_ <= 1 else (1 - Cmax) + (1 - Cmin))
    return get_hue(RGB), S, L


def _RGB_to_HSL_arrays(RGB: tuple[ndarray, ...]) -> tuple[ndarray, ndarray, ndarray]:
    """Returns the HSL values of many colors, as `RGB_to_HSL` does"""
    Cmax, Cmin = _get_extremes(RGB)
    sum_, delta = Cmax + Cmin, Cmax - Cmin
    # 1 takes the place of the divisor for the grays, whose saturation is 0
    divisor = numpy.where(delta == 0, 1.0, numpy.where(sum_ <= 1, sum_, (1 - Cmax) + (1 - Cmin)))
    return _get_hue_array(RGB, Cmax, delta), delta / divisor, sum_ / 2


def HSL_to_RGB(HSL: Triplet) -> tuple[float, float, float]:
    """### Returns the R, G, B values of an HSL color

    ### Args:
        `HSL` (Triplet): Hue in turns (1 excluded), Saturation and Lightness, in range 0-1

    ### Returns:
        tuple[float, float, float]: Red, Green, Blue in range 0-1

    ### References:
        - Wikipedia, HSL and HSV, HSL to RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_RGB
        - The same page, with half the chroma: https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_RGB_alternative
        - CSS Color 4, 7.1 (hslToRgb): https://www.w3.org/TR/css-color-4/#hsl-to-rgb
    """
    H, S, L = HSL
    H6 = H * 6  # The 60-degree region of the hue, in range 0-6 (6 excluded)
    # The smallest and the largest of R, G and B are half the chroma below and above the lightness,
    # and the hue sets where the middle one is between them. Adding to L directly rounds less than
    # building the color from 0 and shifting it to match the lightness.
    is_array = isinstance(H, ndarray)
    half_chroma = S * (numpy.minimum(L, 1 - L) if is_array else min(L, 1 - L))
    smallest = L - half_chroma
    largest = L + half_chroma
    middle = L + half_chroma * (1 - 2 * abs(H6 % 2 - 1))

    if is_array:
        return _order_channels(H6.astype(numpy.intp), largest, middle, smallest)
    if H6 < 1:
        return largest, middle, smallest
    if H6 < 2:
        return middle, largest, smallest
    if H6 < 3:
        return smallest, largest, middle
    if H6 < 4:
        return smallest, middle, largest
    if H6 < 5:
        return middle, smallest, largest
    return largest, smallest, middle


def RGB_to_HLS(RGB: Triplet) -> tuple[float, float, float]:
    """### Returns the HLS values of an RGB color

    ### Args:
        `RGB` (Triplet): Red, Green, Blue in range 0-1

    ### Returns:
        tuple[float, float, float]: Hue in turns (1 excluded), Lightness and Saturation, in range 0-1. A gray \
            gets the hue and saturation 0.

    ### References:
        - Python's colorsys module, rgb_to_hls: https://github.com/python/cpython/blob/3.13/Lib/colorsys.py
    """
    # HLS is HSL in another order
    H, S, L = RGB_to_HSL(RGB)
    return H, L, S


def HLS_to_RGB(HLS: Triplet) -> tuple[float, float, float]:
    """### Returns the R, G, B values of an HLS color

    ### Args:
        `HLS` (Triplet): Hue in turns (1 excluded), Lightness and Saturation, in range 0-1

    ### Returns:
        tuple[float, float, float]: Red, Green, Blue in range 0-1

    ### References:
        - Python's colorsys module, hls_to_rgb: https://github.com/python/cpython/blob/3.13/Lib/colorsys.py
        - Wikipedia, HSL and HSV, HSL to RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_RGB
    """
    H, L, S = HLS
    # m1 and m2 are the smallest and the largest of R, G and B. For a gray, where S = 0, both are L.
    if isinstance(H, ndarray):
        m2 = numpy.where(L < 0.5, L * (1 + S), L + S - (L * S))
        m1 = 2 * L - m2
        return (_get_HLS_channel_array(m1, m2, H + 1/3), _get_HLS_channel_array(m1, m2, H),
                _get_HLS_channel_array(m1, m2, H - 1/3))
    if S == 0:
        return L, L, L

    m2 = L * (1 + S) if L < 0.5 else L + S - (L * S)
    m1 = 2 * L - m2
    return (_get_HLS_channel(m1, m2, H + 1/3), _get_HLS_channel(m1, m2, H),
            _get_HLS_channel(m1, m2, H - 1/3))


def _get_HLS_channel(m1: float, m2: float, H: float) -> float:
    """Returns one of R, G and B between `m1` and `m2`, for the hue `H` in turns, moved by a third for R and B"""
    H %= 1
    if H < 1/6:
        return m1 + (m2 - m1) * H * 6
    if H < 0.5:
        return m2
    if H < 2/3:
        return m1 + (m2 - m1) * (2/3 - H) * 6
    return m1


def _get_HLS_channel_array(m1: ndarray, m2: ndarray, H: ndarray) -> ndarray:
    """Returns one of R, G and B of many colors, as `_get_HLS_channel` does"""
    H = H % 1
    return numpy.where(
        H < 1/6, m1 + (m2 - m1) * H * 6,
        numpy.where(H < 0.5, m2, numpy.where(H < 2/3, m1 + (m2 - m1) * (2/3 - H) * 6, m1)))


def RGB_to_HSV(RGB: Triplet) -> tuple[float, float, float]:
    """### Returns the HSV values of an RGB color

    ### Args:
        `RGB` (Triplet): Red, Green, Blue in range 0-1

    ### Returns:
        tuple[float, float, float]: Hue in turns (1 excluded), Saturation and Value, in range 0-1. A gray gets \
            the hue and saturation 0.

    ### References:
        - Smith, "Color Gamut Transform Pairs", SIGGRAPH 1978: http://alvyray.com/Papers/CG/color78.pdf
        - Wikipedia, HSL and HSV, from RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#From_RGB
    """
    R, G, B = RGB
    if isinstance(R, ndarray):
        Cmax, Cmin = _get_extremes(RGB)
        delta = Cmax - Cmin
        # 1 takes the place of a Cmax of 0, which black has
        return _get_hue_array(RGB, Cmax, delta), delta / numpy.where(Cmax == 0, 1.0, Cmax), Cmax
    Cmax = max(R, G, B)
    Cmin = min(R, G, B)
    if Cmin == Cmax:
        return 0.0, 0.0, Cmax

    return get_hue(RGB), (Cmax - Cmin) / Cmax, Cmax


def HSV_to_RGB(HSV: Triplet) -> tuple[float, float, float]:
    """### Returns the R, G, B values of an HSV color

    ### Args:
        `HSV` (Triplet): Hue in turns (1 excluded), Saturation and Value, in range 0-1

    ### Returns:
        tuple[float, float, float]: Red, Green, Blue in range 0-1

    ### References:
        - Smith, "Color Gamut Transform Pairs", SIGGRAPH 1978: http://alvyray.com/Papers/CG/color78.pdf
        - Smith & Lyons, "HWB", JGT 1996: http://alvyray.com/Papers/CG/HWB_JGTv208.pdf
    """
    H, S, V = HSV
    if isinstance(H, ndarray):
        return _HSV_to_RGB_arrays(HSV)
    if S == 0:
        return V, V, V

    # Find primary and secondary color on the color wheel (Smith's hexcone model)
    primary_color = int(H * 6) % 6  # Red, Green, Blue
    secondary_color = H * 6 - primary_color  # Cyan, Magenta, Yellow
    a = (1 - S) * V
    b = (1 - S * secondary_color) * V
    c = (1 - S * (1 - secondary_color)) * V

    if primary_color == 0:  # Red
        return V, c, a
    if primary_color == 1:  # Yellow
        return b, V, a
    if primary_color == 2:  # Green
        return a, V, c
    if primary_color == 3:  # Cyan
        return a, b, V
    if primary_color == 4:  # Blue
        return c, a, V
    return V, a, b  # Magenta, primary_color == 5 (% 6 allows no other value)


def _HSV_to_RGB_arrays(HSV: tuple[ndarray, ...]) -> tuple[ndarray, ...]:
    """Returns the R, G, B values of many HSV colors, as `HSV_to_RGB` does"""
    H, S, V = HSV
    primary_color = (H * 6).astype(numpy.intp) % 6
    secondary_color = H * 6 - primary_color
    # V is the largest value and a the smallest one. The middle one is b in the odd regions and c in the even ones.
    a = (1 - S) * V
    b = (1 - S * secondary_color) * V
    c = (1 - S * (1 - secondary_color)) * V
    return _order_channels(primary_color, V, numpy.where(primary_color % 2 == 1, b, c), a)


def HSV_to_HSL(HSV: Triplet) -> tuple[float, float, float]:
    """### Returns the HSL values of an HSV color

    ### Args:
        `HSV` (Triplet): Hue in turns (1 excluded), Saturation and Value, in range 0-1

    ### Returns:
        tuple[float, float, float]: Hue (the same as the input's), Saturation, Lightness

    ### References:
        - Joblove & Greenberg (SIGGRAPH 1978): https://doi.org/10.1145/965139.807362
        - CSS Color 4, 7.2 (rgbToHsl): https://www.w3.org/TR/css-color-4/#rgb-to-hsl
    """
    H, S, V = HSV
    # Not through RGB, which would lose the hue of a gray
    L = ((1/2) * V) * (2 - S)
    # Black and white are gray. Joblove & Greenberg leave their saturation undefined.
    # CSS Color 4, 7.2 (rgbToHsl) sets it to 0.
    if isinstance(H, ndarray):
        is_gray = (V == 0) | (S == 0)
        chroma = V * S
        divisor = numpy.where(is_gray, 1.0, 2 * (1 - V) + chroma)
        return H, numpy.where(is_gray, 0.0, numpy.where(L <= 0.5, S / (2 - S), chroma / divisor)), L
    if V == 0 or S == 0:
        return H, 0.0, L

    # The chroma V * S divided by the largest chroma the lightness allows, 2L or 2 - 2L, both written
    # with V and S. That's more precise than using L, whose rounding can make the divisor 0 next to white.
    chroma = V * S
    S = S / (2 - S) if L <= 0.5 else chroma / (2 * (1 - V) + chroma)
    return H, S, L


def HSL_to_HSV(HSL: Triplet) -> tuple[float, float, float]:
    """### Returns the HSV values of an HSL color

    ### Args:
        `HSL` (Triplet): Hue in turns (1 excluded), Saturation and Lightness, in range 0-1

    ### Returns:
        tuple[float, float, float]: Hue (the same as the input's), Saturation, Value

    ### References:
        - Wikipedia, HSL and HSV, HSL to HSV: https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_HSV
    """
    H, S, L = HSL
    # Not through RGB, which would lose the hue of a gray
    V = ((2 * L) + S * (1 - abs(2 * L - 1))) / 2
    # Black (V = 0) is gray, so its saturation is 0, as in Smith & Lyons' RGB_to_HSV (see HSV_to_RGB)
    if isinstance(H, ndarray):
        return H, (2 * (V - L)) / numpy.where(V == 0, 1.0, V), V
    S = 0.0 if V == 0 else (2 * (V - L)) / V
    return H, S, V


def RGB_to_HSI(RGB: Triplet) -> tuple[float, float, float]:
    """### Returns the HSI values of an RGB color

    ### Args:
        `RGB` (Triplet): Red, Green, Blue in range 0-1

    ### Returns:
        tuple[float, float, float]: Hue in turns (1 excluded), Saturation and Intensity, in range 0-1. A gray \
            gets the hue and saturation 0.

    ### References:
        - Wikipedia, HSL and HSV, the intensity: https://en.wikipedia.org/wiki/HSL_and_HSV#Lightness
        - Wikipedia, HSL and HSV, the HSI saturation: https://en.wikipedia.org/wiki/HSL_and_HSV#Saturation
    """
    R, G, B = RGB
    sum_ = R + G + B
    if isinstance(R, ndarray):
        Cmax, Cmin = _get_extremes(RGB)
        S = ((R - Cmin) + (G - Cmin) + (B - Cmin)) / numpy.where(sum_ > 0, sum_, 1.0)
        return _get_hue_array(RGB, Cmax, Cmax - Cmin), S, sum_ / 3
    Cmin = min(R, G, B)
    # The same as 1 - Cmin / I, but that can round to a negative saturation for a gray
    S = ((R - Cmin) + (G - Cmin) + (B - Cmin)) / sum_ if sum_ > 0 else 0.0
    return get_hue(RGB), S, sum_ / 3


def HSI_to_RGB(HSI: Triplet) -> tuple[float, float, float]:
    """### Returns the R, G, B values of an HSI color

    ### Args:
        `HSI` (Triplet): Hue in turns (1 excluded), Saturation and Intensity, in range 0-1

    ### Returns:
        tuple[float, float, float]: Red, Green, Blue, 0 or more. Values above 1 are outside the RGB range: not \
            every intensity fits every hue and saturation.

    ### References:
        - Wikipedia, HSL and HSV, HSI to RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#HSI_to_RGB
    """
    H, S, I = HSI
    H6 = H * 6  # The 60-degree region of the hue, in range 0-6 (6 excluded)
    Z = 1 - abs(H6 % 2 - 1)
    C = (3 * I * S) / (1 + Z) # The chroma
    X = C * Z
    m = I * (1 - S)

    if isinstance(H, ndarray):
        return _order_channels(H6.astype(numpy.intp), C + m, X + m, m)
    if H6 < 1:
        return C + m, X + m, m
    if H6 < 2:
        return X + m, C + m, m
    if H6 < 3:
        return m, C + m, X + m
    if H6 < 4:
        return m, X + m, C + m
    if H6 < 5:
        return X + m, m, C + m
    return C + m, m, X + m


def RGB_to_HSP(RGB: Triplet) -> tuple[float, float, float]:
    """### Returns the HSP values of an RGB color

    ### Args:
        `RGB` (Triplet): Red, Green, Blue in range 0-1

    ### Returns:
        tuple[float, float, float]: Hue in turns (1 excluded), Saturation and Perceived brightness, in range \
            0-1. A gray gets the hue and saturation 0.

    ### References:
        - http://alienryderflex.com/hsp.html
    """
    R, G, B = RGB
    # The perceived brightness is the weighted Euclidean norm of R, G, B
    Pr, Pg, Pb = YCBCR_WEIGHTS[YCbCrStandard.BT_601]
    P = (Pr * R * R + Pg * G * G + Pb * B * B) ** 0.5
    # The hue and saturation are those of HSV
    H, S, _ = RGB_to_HSV(RGB)
    return H, S, P


def HSP_to_RGB(HSP: Triplet) -> tuple[float, float, float]:
    """### Returns the R, G, B values of an HSP color

    ### Args:
        `HSP` (Triplet): Hue in turns (1 excluded), Saturation and Perceived brightness, in range 0-1

    ### Returns:
        tuple[float, float, float]: Red, Green, Blue, 0 or more. Values above 1 are outside the RGB range: not \
            every perceived brightness fits every hue and saturation.

    ### References:
        - http://alienryderflex.com/hsp.html
        - ITU-R BT.601-7, 2.5.1, the weights: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
    """
    H, S, P = HSP
    if isinstance(H, ndarray):
        return _HSP_to_RGB_arrays(HSP)
    Pr, Pg, Pb = YCBCR_WEIGHTS[YCbCrStandard.BT_601]

    if H < 1 / 6:  # R > G > B
        B, R, G = _get_HSP_channels(6 * H, S, P, Pr, Pg, Pb)
    elif H < 2 / 6:  # G > R > B
        B, G, R = _get_HSP_channels(6 * (-H + 2 / 6), S, P, Pg, Pr, Pb)
    elif H < 3 / 6:  # G > B > R
        R, G, B = _get_HSP_channels(6 * (H - 2 / 6), S, P, Pg, Pb, Pr)
    elif H < 4 / 6:  # B > G > R
        R, B, G = _get_HSP_channels(6 * (-H + 4 / 6), S, P, Pb, Pg, Pr)
    elif H < 5 / 6:  # B > R > G
        G, B, R = _get_HSP_channels(6 * (H - 4 / 6), S, P, Pb, Pr, Pg)
    else:            # R > B > G
        G, R, B = _get_HSP_channels(6 * (-H + 1), S, P, Pr, Pb, Pg)
    return R, G, B


def _get_HSP_channels(
    position: float,
    S: float,
    P: float,
    largest_weight: float,
    middle_weight: float,
    smallest_weight: float) -> tuple[float, float, float]:
    """Returns the smallest, the largest and the middle one of R, G and B of an HSP color, from their weights \
        and the position of the middle one between the other two (0-1), which the hue gives"""
    if S >= 1:
        largest = (P ** 2 / (largest_weight + middle_weight * position ** 2)) ** 0.5
        return 0.0, largest, largest * position

    min_over_max = 1 - S
    part = 1 + position * (1 / min_over_max - 1)
    smallest = P / (largest_weight / min_over_max ** 2 + middle_weight * part ** 2 + smallest_weight) ** 0.5
    largest = smallest / min_over_max
    return smallest, largest, smallest + position * (largest - smallest)


def _HSP_to_RGB_arrays(HSP: tuple[ndarray, ...]) -> tuple[ndarray, ...]:
    """Returns the R, G, B values of many HSP colors, as `HSP_to_RGB` does"""
    H, S, P = HSP
    Pr, Pg, Pb = YCBCR_WEIGHTS[YCbCrStandard.BT_601]
    region = numpy.searchsorted((1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6), H, side="right")
    # The weights of the largest, the middle and the smallest of R, G and B in each region
    largest_weight = numpy.array((Pr, Pg, Pg, Pb, Pb, Pr))[region]
    middle_weight = numpy.array((Pg, Pr, Pb, Pg, Pr, Pb))[region]
    smallest_weight = numpy.array((Pb, Pb, Pr, Pr, Pg, Pg))[region]
    # The middle one is at the position 0 at the hues 0, 1/3 and 2/3, and nears 1 halfway between them
    position = 6 * abs(H - numpy.array((0, 2 / 6, 2 / 6, 4 / 6, 4 / 6, 1))[region])

    # The two formulas of _get_HSP_channels. 1 takes the place of a min_over_max of 0 in the second one.
    is_full = S >= 1
    full = (P ** 2 / (largest_weight + middle_weight * position ** 2)) ** 0.5
    min_over_max = numpy.where(is_full, 1.0, 1 - S)
    part = 1 + position * (1 / min_over_max - 1)
    smallest = P / (largest_weight / min_over_max ** 2 + middle_weight * part ** 2 + smallest_weight) ** 0.5
    largest = smallest / min_over_max
    middle = smallest + position * (largest - smallest)
    return _order_channels(region, numpy.where(is_full, full, largest), numpy.where(is_full, full * position, middle),
                           numpy.where(is_full, 0.0, smallest))


def get_max_brightness(H: float, S: float, model: ColorModel) -> float:
    """### Returns the highest lightness, value, perceived brightness or intensity a hue and saturation can \
        have inside the RGB range

    In HSL and HSV every value up to 1 fits. In HSP and HSI the R, G and B values grow in proportion to \
        the brightness at a fixed hue and saturation, and the largest of them reaches 1 before the brightness does.

    ### Args:
        `H` (float): Hue in turns, range 0-1 (1 excluded)
        `S` (float): The saturation of the model in range 0-1
        `model` (ColorModel): HSL, HSV, HSP or HSI

    ### Returns:
        float: The highest brightness in range 0-1
    """
    match model:
        case ColorModel.HSP:
            # HSP's hue and saturation are those of HSV, so the brightest color is the one with V = 1
            V = numpy.ones(len(H)) if isinstance(H, ndarray) else 1.0
            return RGB_to_HSP(HSV_to_RGB((H, S, V)))[2]
        case ColorModel.HSI:
            # From HSI_to_RGB: the largest channel is I x (1 + S x (2 - Z) / (1 + Z)), and it must be at most 1
            Z = 1 - abs((H * 6) % 2 - 1)
            return (1 + Z) / (1 + Z + S * (2 - Z))
    return 1.0


def get_max_saturation(H: float, W: float, model: ColorModel) -> float:
    """### Returns the highest saturation a hue and brightness (L, V, P or I) can have inside the RGB range

    ### Args:
        `H` (float): Hue in turns, range 0-1 (1 excluded)
        `W` (float): The lightness, value, perceived brightness or intensity in range 0-1
        `model` (ColorModel): HSL, HSV, HSP or HSI

    ### Returns:
        float: The highest saturation in range 0-1
    """
    match model:
        case ColorModel.HSP:
            # The brightest P falls as S rises, so search for the S where it reaches W
            if isinstance(H, ndarray):
                fits = get_max_brightness(H, numpy.ones(len(H)), model) >= W
                saturation = numpy.ones(len(H))
                # Only the colors that need the search, since it takes many steps
                H, W = H[~fits], W[~fits]
                saturation[~fits] = numeric.bisect_largest(
                    lambda S: get_max_brightness(H, numpy.broadcast_to(S, H.shape), model) >= W)
                return saturation
            if get_max_brightness(H, 1.0, model) >= W:
                return 1.0
            return numeric.bisect_largest(lambda saturation: get_max_brightness(H, saturation, model) >= W)
        case ColorModel.HSI:
            # The inverse of get_max_brightness: I x (1 + S x (2 - Z) / (1 + Z)) = 1, solved for S
            if isinstance(H, ndarray):
                Z = 1 - abs((H * 6) % 2 - 1)
                saturation = (1 / numpy.where(W == 0, 1, W) - 1) * (1 + Z) / (2 - Z)
                return numpy.where(W == 0, 1.0, numpy.minimum(saturation, 1.0))
            if W == 0:
                return 1.0
            Z = 1 - abs((H * 6) % 2 - 1)
            return min((1 / W - 1) * (1 + Z) / (2 - Z), 1.0)
    return 1.0


# The conversions from and to RGB of each hue model
MODEL_CONVERTERS: Final[dict[ColorModel, tuple[Callable, Callable]]] = {
    ColorModel.HSL: (RGB_to_HSL, HSL_to_RGB),
    ColorModel.HSV: (RGB_to_HSV, HSV_to_RGB),
    ColorModel.HSP: (RGB_to_HSP, HSP_to_RGB),
    ColorModel.HSI: (RGB_to_HSI, HSI_to_RGB)}
