"""Conversions between XYZ, Oklab and OkLCh"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import atan2, copysign, cos, degrees, inf, radians, sin, sqrt

from .adaptation import apply_chromatic_adaptation
from .._internal import inputs, numeric, outputs
from .._kernels import colorimetry as colorimetry_kernels
from ..data.oklab import OKLAB_MATRICES
from ..options import ScaleOut, Adaptation, Illuminant, Observer
from ..settings import settings
from ..types import NumericColor, TupleTriplet

__all__ = ["XYZ_to_Oklab", "Oklab_to_XYZ", "Oklab_to_OkLCh", "OkLCh_to_Oklab"]


def XYZ_to_Oklab(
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

    ### Returns:
        TupleTriplet: L, a, b as floats: L is 0 at black and 1 at white, a and b are about -0.4 to 0.4 for real \
            colors

    ### References:
        - Ottosson, "A perceptual color space for image processing", 2020: https://bottosson.github.io/posts/oklab/
        - CSS Color 4, 9.2 and the sample code of section 19: https://www.w3.org/TR/css-color-4/#ok-lab
    """
    xyz_illuminant, _, _, adaptation, _ = colorimetry_kernels.check_colorimetry(
        illuminant=xyz_illuminant, observer=Observer.DEG_2, adaptation=adaptation)
    X, Y, Z = inputs.check_XYZ(XYZ, normalized=True, big_float=big_float)

    if xyz_illuminant != Illuminant.CSS_D65:
        X, Y, Z = apply_chromatic_adaptation(
            (X, Y, Z), xyz_illuminant, Illuminant.CSS_D65, Observer.DEG_2, adaptation)

    # The cone responses (LMS) and their cube roots. The roots keep the sign, as CSS's Math.cbrt does:
    # XYZ values outside the spectral locus can give a negative response.
    LMS = [row[0] * X + row[1] * Y + row[2] * Z for row in OKLAB_MATRICES["XYZ to LMS"]]
    LMS = [copysign(abs(i) ** (1 / 3), i) for i in LMS]
    L, A, B = (row[0] * LMS[0] + row[1] * LMS[1] + row[2] * LMS[2] for row in OKLAB_MATRICES["LMS to Lab"])
    return float(L), float(A), float(B)


def Oklab_to_XYZ(
    *OKLAB: NumericColor,
    xyz_illuminant = Illuminant.D65,
    adaptation = Adaptation.BRADFORD,
    output = ScaleOut.DIRECT) -> TupleTriplet:
    """### Converts an Oklab color to XYZ, the inverse of `XYZ_to_Oklab`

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

    ### References:
        - Ottosson, "A perceptual color space for image processing", 2020: https://bottosson.github.io/posts/oklab/
        - CSS Color 4, 9.2 and the sample code of section 19: https://www.w3.org/TR/css-color-4/#ok-lab
    """
    L, A, B = inputs.check_numbers(OKLAB, 3, "L, a, b")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((L,), ((0, inf),), ("L",))
    xyz_illuminant, _, _, adaptation, _ = colorimetry_kernels.check_colorimetry(
        illuminant=xyz_illuminant, observer=Observer.DEG_2, adaptation=adaptation)

    # The cube roots of the cone responses (LMS), then the responses
    LMS = [row[0] * L + row[1] * A + row[2] * B for row in OKLAB_MATRICES["Lab to LMS"]]
    LMS = [i ** 3 for i in LMS]
    X, Y, Z = (row[0] * LMS[0] + row[1] * LMS[1] + row[2] * LMS[2] for row in OKLAB_MATRICES["LMS to XYZ"])

    if xyz_illuminant != Illuminant.CSS_D65:
        X, Y, Z = apply_chromatic_adaptation(
            (X, Y, Z), Illuminant.CSS_D65, xyz_illuminant, Observer.DEG_2, adaptation)
    return outputs.return_scale((X, Y, Z), output)


def Oklab_to_OkLCh(*OKLAB: NumericColor) -> TupleTriplet:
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

    ### Returns:
        TupleTriplet: L, C, h as floats: L as in the input, C 0 or more (about 0.4 at most for real colors), and \
            h in degrees (0-360, 360 excluded)

    ### References:
        - CSS Color 4, 9.5, the powerless hue: https://www.w3.org/TR/css-color-4/#lab-to-lch
        - CSS Color 4, the chroma limit in the sample code, section 19: \
            https://www.w3.org/TR/css-color-4/#color-conversion-code
    """
    L, A, B = inputs.check_numbers(OKLAB, 3, "L, a, b")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((L,), ((0, inf),), ("L",))

    # C = (a^2 + b^2)^(1/2) and h = arctan(b/a), in degrees from 0 to 360, as for CIE LCh(ab)
    C = sqrt(A ** 2 + B ** 2)
    # atan2 picks the quadrant from the signs of a and b
    H = numeric.wrap_hue(degrees(atan2(B, A))) if C > 0.000004 else 0.0
    return float(L), C, H


def OkLCh_to_Oklab(*OKLCH: NumericColor) -> TupleTriplet:
    """### Converts an OkLCh color (lightness, chroma, hue angle) to Oklab, the inverse of `Oklab_to_OkLCh`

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

    ### References:
        - CSS Color 4, 9.6: https://www.w3.org/TR/css-color-4/#lch-to-lab
    """
    L, C, H = inputs.check_numbers(OKLCH, 3, "L, C, h")
    inputs.check_limits((C,), ((0, inf),), ("C",))
    if not settings.allow_imaginary_colors:
        inputs.check_limits((L,), ((0, inf),), ("L",))

    # a = C * cos(h) and b = C * sin(h), as for CIE LCh(ab)
    H = radians(H)
    return float(L), C * cos(H), C * sin(H)
