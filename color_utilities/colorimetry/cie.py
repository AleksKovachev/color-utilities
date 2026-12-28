"""Conversions between RGB, XYZ and the CIE color spaces: L*a*b*, LCh(ab), L*u*v*, LCh(uv) and Yxy"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import atan2, cos, degrees, inf, radians, sin, sqrt

from .adaptation import apply_chromatic_adaptation
from .rgb_xyz import RGB_to_XYZ, XYZ_to_RGB
from .._internal import inputs, numeric, outputs
from .._kernels import cie as cie_kernels
from .._kernels import colorimetry as colorimetry_kernels
from ..data.constants import CIE_E, CIE_K
from ..data.illuminants import ILLUMINANTS
from ..options import (RGBOut, ScaleOut, LStarOut, Adaptation, ColorSpace, Gamut, GamutMapping, Illuminant,
                       Observer)
from ..settings import settings
from ..types import AnyColor, HexOrTuple, NumericColor, TupleTriplet, YxyTriplet

__all__ = [
    "XYZ_to_Lab", "Lab_to_XYZ", "Lab_to_LChab", "LChab_to_Lab", "XYZ_to_Luv", "Luv_to_XYZ",
    "Luv_to_LChuv", "LChuv_to_Luv", "get_Luv_saturation", "XYZ_to_Yxy", "Yxy_to_XYZ", "RGB_to_Lab",
    "Lab_to_RGB", "RGB_to_LChab", "LChab_to_RGB", "RGB_to_Luv", "Luv_to_RGB", "RGB_to_LChuv",
    "LChuv_to_RGB", "RGB_to_Yxy", "Yxy_to_RGB"]


def XYZ_to_Lab(
    *XYZ: NumericColor,
    big_float : bool = True,
    xyz_illuminant = Illuminant.D65,
    lab_illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = LStarOut.DIRECT) -> TupleTriplet:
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
        `output` (LStarOut, optional): The output format, see `LStarOut`.

    The illuminants and observers are described in the Illuminant and Observer enums.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If `output` isn't an LStarOut member

    ### Returns:
        TupleTriplet: L* > 0 (white=100, more for brighter colors), a* and b* with no fixed range

    ### References:
        - CIE 015:2018, 8.2.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, XYZ to Lab: http://www.brucelindbloom.com/index.html?Eqn_XYZ_to_Lab.html
    """
    if not isinstance(output, LStarOut):
        raise TypeError("Wrong output type!")
    # Refine arguments to be the correct type and form
    xyz_illuminant, observer, *_ = colorimetry_kernels.check_colorimetry(illuminant=xyz_illuminant, observer=observer)
    lab_illuminant = colorimetry_kernels.check_colorimetry(illuminant=lab_illuminant, observer=observer)[0]

    # Check values integrity
    X, Y, Z = inputs.check_XYZ(XYZ, normalized=True, big_float=big_float)

    # Do chromatic adaptation if the output illuminant or observer aren't the same as the ones of the matrix
    if xyz_illuminant != lab_illuminant:
        X, Y, Z = apply_chromatic_adaptation(
            (X, Y, Z), xyz_illuminant, lab_illuminant, observer, adaptation)

    # Calculate reference white
    X, Y, Z = (val / ILLUMINANTS[observer][lab_illuminant][i] for i, val in enumerate((X, Y, Z)))

    # Calculate function of X, Y, Z. That's f(x), f(y), f(z)
    X, Y, Z = (i ** (1/3) if i > CIE_E else ((CIE_K * i) + 16) / 116 for i in (X, Y, Z))

    # Calculate L*ab based on functions
    L = (116 * Y) - 16
    A = 500 * (X - Y)
    B = 200 * (Y - Z)

    # Lab has no normalized form, so the values are on a scale of 1
    return outputs.return_scale((L, A, B), ScaleOut.ROUND if output == LStarOut.ROUND else ScaleOut.DIRECT, scales=1)


def Lab_to_XYZ(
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

    ### References:
        - CIE 015:2018, 8.2.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, Lab to XYZ, the same inverse with Y taken from L*: \
            http://www.brucelindbloom.com/index.html?Eqn_Lab_to_XYZ.html
        - Wikipedia, CIELAB, from CIELAB to CIEXYZ, the same inverse written with 6/29: \
            https://en.wikipedia.org/wiki/CIELAB_color_space#From_CIELAB_to_CIEXYZ
    """
    # Check values integrity. a* and b* have no fixed range in CIELAB (CIE 015:2018, 8.2.1).
    L, A, B = inputs.check_Lab(LAB)

    # Refine arguments to be the correct type and form
    xyz_illuminant, observer, *_ = colorimetry_kernels.check_colorimetry(illuminant=xyz_illuminant, observer=observer)
    lab_illuminant = colorimetry_kernels.check_colorimetry(illuminant=lab_illuminant, observer=observer)[0]

    # Calculate function of X, Y, Z. That's f(x), f(y), f(z)
    Y = (L + 16) / 116
    X = A / 500 + Y
    Z = Y - B / 200
    # Inverse of CIE 015:2018, 8.2.1 with the exact constants, matching XYZ_to_Lab
    X, Y, Z = [i**3 if i**3 > CIE_E else (116 * i - 16) / CIE_K for i in (X, Y, Z)]

    # Calculate reference white
    X, Y, Z = (val * ILLUMINANTS[observer][lab_illuminant][i] for i, val in enumerate((X, Y, Z)))

    # Do chromatic adaptation if the output illuminant or observer aren't the same as the ones of the matrix
    if xyz_illuminant != lab_illuminant:
        X, Y, Z = apply_chromatic_adaptation(
            (X, Y, Z), lab_illuminant, xyz_illuminant, observer, adaptation)
    return outputs.return_scale((X, Y, Z), output)


def Lab_to_LChab(*LAB: NumericColor, output = LStarOut.DIRECT) -> TupleTriplet:
    """### Converts a CIE L*a*b* color to CIE LCh(ab): lightness, chroma and hue angle

    The color keeps the illuminant and observer of its L*a*b* values.
    A chroma of 0.0015 or less gives the hue 0. CSS Color 4 makes the hue powerless (`none`) there, with the \
        same limit in its sample code.

    ### Args:
        `LAB` (NumericColor): L*a*b* color in 3 consecutive int or float values, L* 0 or more (white=100; \
            below 0 only for imaginary colors), a* and b* with no fixed range, or list/tuple containing the same \
            values
        `output` (LStarOut, optional): The output format, see `LStarOut`. `ROUND` gives the hue in range 0-359. \
            Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't an LStarOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet: L* (the same as the input's), C*ab (0 or more) and hab in degrees (0-360, 360 excluded)

    ### References:
        - CIE 015:2018, 8.2.1.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - CSS Color 4, 9.5, the powerless hue: https://www.w3.org/TR/css-color-4/#lab-to-lch
        - CSS Color 4, the chroma limit in the sample code, section 19: \
            https://www.w3.org/TR/css-color-4/#color-conversion-code
    """
    if not isinstance(output, LStarOut):
        raise TypeError("Wrong output type!")
    L, A, B = inputs.check_Lab(LAB)

    # C*ab = (a*^2 + b*^2)^(1/2) and hab = arctan(b*/a*), in degrees from 0 to 360
    C = sqrt(A ** 2 + B ** 2)
    # atan2 picks the quadrant from the signs of a* and b*
    H = numeric.wrap_hue(degrees(atan2(B, A))) if C > 0.0015 else 0.0
    if output == LStarOut.ROUND:
        H = numeric.wrap_hue(numeric.round_half_up(H)) # 359.6 rounds to 360, which is 0
    return outputs.return_scale((L, C, H), ScaleOut.ROUND if output == LStarOut.ROUND else ScaleOut.DIRECT, scales=1)


def LChab_to_Lab(*LCH: NumericColor, output = LStarOut.DIRECT) -> TupleTriplet:
    """### Converts a CIE LCh(ab) color (lightness, chroma, hue angle) to CIE L*a*b*, the inverse of `Lab_to_LChab`

    ### Args:
        `LCH` (NumericColor): L*, C*ab and hab in 3 consecutive int or float values, or list/tuple containing \
            the same: L* 0 or more (white=100; below 0 only for imaginary colors), C*ab 0 or more, and hab in \
            degrees (any angle)
        `output` (LStarOut, optional): The output format, see `LStarOut`. Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't an LStarOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, C*ab is negative, or L* is below 0 \
            while `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet: L*, a* and b*

    ### References:
        - CIE 015:2018, 8.2.1.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if not isinstance(output, LStarOut):
        raise TypeError("Wrong output type!")
    L, C, H = inputs.check_numbers(LCH, 3, "L*, C*, h")
    inputs.check_limits((C,), ((0, inf),), ("C*",))
    if not settings.allow_imaginary_colors:
        inputs.check_limits((L,), ((0, inf),), ("L*",))

    # a* = C*ab * cos(hab) and b* = C*ab * sin(hab)
    H = radians(H)
    return outputs.return_scale(
        (L, C * cos(H), C * sin(H)), ScaleOut.ROUND if output == LStarOut.ROUND else ScaleOut.DIRECT, scales=1)


def XYZ_to_Luv(
    *XYZ: NumericColor,
    big_float: bool = True,
    xyz_illuminant = Illuminant.D65,
    luv_illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = LStarOut.DIRECT) -> TupleTriplet:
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
        `output` (LStarOut, optional): The output format, see `LStarOut`. Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't an LStarOut member
        ValueError: If there aren't 3 values, or a value is NaN or infinite

    ### Returns:
        TupleTriplet: L* 0 or more (white=100, more for brighter colors), u* and v* with no fixed range. \
            Black gives (0, 0, 0).

    ### References:
        - CIE 015:2018, 8.1 and 8.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if not isinstance(output, LStarOut):
        raise TypeError("Wrong output type!")
    xyz_illuminant, observer, *_ = colorimetry_kernels.check_colorimetry(illuminant=xyz_illuminant, observer=observer)
    luv_illuminant = colorimetry_kernels.check_colorimetry(illuminant=luv_illuminant, observer=observer)[0]
    X, Y, Z = inputs.check_XYZ(XYZ, normalized=True, big_float=big_float)

    if xyz_illuminant != luv_illuminant:
        X, Y, Z = apply_chromatic_adaptation(
            (X, Y, Z), xyz_illuminant, luv_illuminant, observer, adaptation)

    u_prime, v_prime = cie_kernels.get_UCS_chromaticity(X, Y, Z)
    u_white, v_white = cie_kernels.get_UCS_chromaticity(*ILLUMINANTS[observer][luv_illuminant])

    # The same L* as CIELAB: 116 * f(Y/Yn) - 16, which is CIE_K * Y/Yn near black
    Y /= ILLUMINANTS[observer][luv_illuminant][1]
    L = 116 * Y ** (1 / 3) - 16 if Y > CIE_E else CIE_K * Y

    # u* = 13 * L* * (u' - u'n) and v* = 13 * L* * (v' - v'n). Black gives 0, since L* is 0.
    return outputs.return_scale((L, 13 * L * (u_prime - u_white), 13 * L * (v_prime - v_white)),
                                ScaleOut.ROUND if output == LStarOut.ROUND else ScaleOut.DIRECT, scales=1)


def Luv_to_XYZ(
    *LUV: NumericColor,
    luv_illuminant = Illuminant.D65,
    xyz_illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = ScaleOut.DIRECT) -> TupleTriplet:
    """### Converts a CIE L*u*v* (CIELUV) color to XYZ, the inverse of `XYZ_to_Luv`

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

    ### Returns:
        TupleTriplet: X, Y, Z on the 0-100 or 0-1 scale (Y above it for L* > 100). u*, v* outside the colors \
            that exist can give negative values.

    ### References:
        - CIE 015:2018, 8.1 and 8.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    L, U, V = inputs.check_numbers(LUV, 3, "L*, u*, v*")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((L,), ((0, inf),), ("L*",))
    xyz_illuminant, observer, *_ = colorimetry_kernels.check_colorimetry(illuminant=xyz_illuminant, observer=observer)
    luv_illuminant = colorimetry_kernels.check_colorimetry(illuminant=luv_illuminant, observer=observer)[0]

    white = ILLUMINANTS[observer][luv_illuminant]
    if L == 0:
        X = Y = Z = 0.0
    else:
        # u' = u* / (13 * L*) + u'n and v' = v* / (13 * L*) + v'n
        u_white, v_white = cie_kernels.get_UCS_chromaticity(*white)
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
        X, Y, Z = apply_chromatic_adaptation(
            (X, Y, Z), luv_illuminant, xyz_illuminant, observer, adaptation)
    return outputs.return_scale((X, Y, Z), output)


def Luv_to_LChuv(*LUV: NumericColor, output = LStarOut.DIRECT) -> TupleTriplet:
    """### Converts a CIE L*u*v* color to CIE LCh(uv): lightness, chroma and hue angle

    The color keeps the illuminant and observer of its L*u*v* values.
    A chroma of 0.0015 or less gives the hue 0, the same limit as `Lab_to_LChab`: C*uv is on the scale of C*ab.

    ### Args:
        `LUV` (NumericColor): L*u*v* color in 3 consecutive int or float values, L* 0 or more (white=100; \
            below 0 only for imaginary colors), u* and v* with no fixed range, or list/tuple containing the same \
            values
        `output` (LStarOut, optional): The output format, see `LStarOut`. `ROUND` gives the hue in range 0-359. \
            Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't an LStarOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet: L* (the same as the input's), C*uv (0 or more) and huv in degrees (0-360, 360 excluded)

    ### References:
        - CIE 015:2018, 8.2.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if not isinstance(output, LStarOut):
        raise TypeError("Wrong output type!")
    L, U, V = inputs.check_numbers(LUV, 3, "L*, u*, v*")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((L,), ((0, inf),), ("L*",))

    # C*uv = (u*^2 + v*^2)^(1/2) and huv = arctan(v*/u*), in degrees from 0 to 360
    C = sqrt(U ** 2 + V ** 2)
    # atan2 picks the quadrant from the signs of u* and v*
    H = numeric.wrap_hue(degrees(atan2(V, U))) if C > 0.0015 else 0.0
    if output == LStarOut.ROUND:
        H = numeric.wrap_hue(numeric.round_half_up(H)) # 359.6 rounds to 360, which is 0
    return outputs.return_scale(
        (float(L), C, H), ScaleOut.ROUND if output == LStarOut.ROUND else ScaleOut.DIRECT, scales=1)


def LChuv_to_Luv(*LCH: NumericColor, output = LStarOut.DIRECT) -> TupleTriplet:
    """### Converts a CIE LCh(uv) color (lightness, chroma, hue angle) to CIE L*u*v*, the inverse of `Luv_to_LChuv`

    ### Args:
        `LCH` (NumericColor): L*, C*uv and huv in 3 consecutive int or float values, or list/tuple containing \
            the same: L* 0 or more (white=100; below 0 only for imaginary colors), C*uv 0 or more, and huv in \
            degrees (any angle)
        `output` (LStarOut, optional): The output format, see `LStarOut`. Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't an LStarOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, C*uv is negative, or L* is below 0 \
            while `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet: L*, u* and v*

    ### References:
        - CIE 015:2018, 8.2.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if not isinstance(output, LStarOut):
        raise TypeError("Wrong output type!")
    L, C, H = inputs.check_numbers(LCH, 3, "L*, C*, h")
    inputs.check_limits((C,), ((0, inf),), ("C*",))
    if not settings.allow_imaginary_colors:
        inputs.check_limits((L,), ((0, inf),), ("L*",))

    # u* = C*uv * cos(huv) and v* = C*uv * sin(huv)
    H = radians(H)
    return outputs.return_scale(
        (L, C * cos(H), C * sin(H)), ScaleOut.ROUND if output == LStarOut.ROUND else ScaleOut.DIRECT, scales=1)


def get_Luv_saturation(*LUV: NumericColor) -> float:
    """### Returns the CIE 1976 u,v saturation (s_uv) of a CIE L*u*v* color

    Saturation is chroma relative to lightness: colors of the same chromaticity have the same s_uv at any \
        lightness. Black (L* = 0) has no chromaticity and gives 0.

    ### Args:
        `LUV` (NumericColor): L*u*v* color in 3 consecutive int or float values, L* 0 or more \
            (white=100; below 0 only for imaginary colors), u* and v* with no fixed range, or \
            list/tuple containing the same values

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        float: s_uv, 0 or more (0 for white and grays)

    ### References:
        - CIE 015:2018, 8.2.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    L, U, V = inputs.check_numbers(LUV, 3, "L*, u*, v*")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((L,), ((0, inf),), ("L*",))

    # s_uv = 13 * ((u' - u'n)^2 + (v' - v'n)^2)^(1/2), and u*, v* = 13 * L* * (u' - u'n, v' - v'n), so
    # s_uv = (u*^2 + v*^2)^(1/2) / |L*|. The absolute value keeps it 0 or more below L* = 0.
    return sqrt(U ** 2 + V ** 2) / abs(L) if L != 0 else 0.0


def XYZ_to_Yxy(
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

    ### References:
        - CIE 015:2018, 7.3: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, XYZ to xyY, with the white's chromaticity for black: \
            http://www.brucelindbloom.com/index.html?Eqn_XYZ_to_xyY.html
    """
    X, Y, Z = inputs.check_XYZ(XYZ, big_float=big_float, normalized=True)
    illuminant, observer, *_ = colorimetry_kernels.check_colorimetry(illuminant=illuminant, observer=observer)

    # x = X / (X + Y + Z) is undefined for black, so it gets the chromaticity of the reference white.
    # Xc, Yc, Zc are only for the chromaticity: Y stays as it is, since it's part of the output.
    Xc, Yc, Zc = X, Y, Z
    if X + Y + Z == 0:
        if (X, Y, Z) != (0, 0, 0):
            raise ValueError(f"X, Y, Z = {(X, Y, Z)} add up to 0, so they have no chromaticity!")
        Xc, Yc, Zc = ILLUMINANTS[observer][illuminant]
    x, y = Xc / (Xc + Yc + Zc), Yc / (Xc + Yc + Zc)
    # Only Y has the 0-100 scale; x and y are fractions and are never rounded
    return outputs.return_scale((Y, x, y), output, scales=(100, 1, 1), rounded=(True, False, False))


def Yxy_to_XYZ(*Yxy: NumericColor, big_float: bool = True, output = ScaleOut.DIRECT) -> TupleTriplet:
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

    ### References:
        - CIE 015:2018, 7.3: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, xyY to XYZ: http://www.brucelindbloom.com/index.html?Eqn_xyY_to_XYZ.html
    """
    Y, x, y = inputs.check_Yxy(Yxy, big_float=big_float)

    # y can only be 0 for black, where X = Y = Z = 0
    X, Z = (x * Y / y, (1 - x - y) * Y / y) if y else (0.0, 0.0)
    return outputs.return_scale((X, Y, Z), output)


def RGB_to_Lab(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its CIE L*ab values

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the output L*ab color. Defaults to ICC_D50, \
            the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (Observer, optional): The observer of the output L*ab. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3, \
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `sRGB`, `Rec709`, `Rec2020`, `PQ`, \
              `ROMM`, `ECI`, `SMPTE_240M` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`).

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        TupleTriplet: L* > 0 (white=100, more for brighter colors), a* and b* with no fixed range

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    white = {"illuminant": illuminant, "observer": observer, "adaptation": adaptation}
    xyz_val = RGB_to_XYZ(*color, depth=depth, color_space=color_space, output=ScaleOut.DIRECT, **white, **kwargs)
    return XYZ_to_Lab(
        xyz_val, xyz_illuminant=illuminant, lab_illuminant=illuminant, observer=observer, adaptation=adaptation, output=output)


def Lab_to_RGB(
    *LAB: NumericColor,
    depth: int | None = None,
    illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes CIE L*ab color and returns its RGB values in any color space

    ### Args:
        `LAB` (NumericColor): L*ab color in 3 consecutive int or float values, L* > 0 (white=100), \
            a* and b* with no fixed range, or list/tuple containing the same values
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input L*ab color. Defaults to ICC_D50, \
            the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (Observer, optional): The observer of the input L*ab. Defaults to DEG_2.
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
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3, \
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `sRGB`, `Rec709`, `Rec2020`, `PQ`, \
              `ROMM`, `ECI`, `SMPTE_240M` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`).

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    # The L*a*b* values are relative to the white of `illuminant`, so decode them with that white
    white = {"observer": observer, "adaptation": adaptation}
    xyz_val = Lab_to_XYZ(*LAB, lab_illuminant=illuminant, xyz_illuminant=illuminant, **white)
    return XYZ_to_RGB(xyz_val, depth=depth, illuminant=illuminant, color_space=color_space, gamut=gamut,
                      mapping=mapping, output=output, **white, **kwargs)


def RGB_to_LChab(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its CIE LCh(ab) values (lightness, chroma, hue)

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the output LCh color. Defaults to ICC_D50, \
            as in `RGB_to_Lab`.
        `observer` (Observer, optional): The observer of the output LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`. `ROUND` gives the hue in range 0-359.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        TupleTriplet: L* (white=100), C*ab (0 or more) and hab in degrees (0-360, 360 excluded). See `Lab_to_LChab`.
    """
    white = {"illuminant": illuminant, "observer": observer, "adaptation": adaptation}
    lab = RGB_to_Lab(*color, depth=depth, color_space=color_space, output=LStarOut.DIRECT, **white, **kwargs)
    return Lab_to_LChab(lab, output=output)


def LChab_to_RGB(
    *LCH: NumericColor,
    depth: int | None = None,
    illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes a CIE LCh(ab) color and returns its RGB values in any color space

    ### Args:
        `LCH` (NumericColor): L*, C*ab and hab in 3 consecutive int or float values, or list/tuple containing \
            the same: L* 0 or more (white=100), C*ab 0 or more, and hab in degrees (any angle)
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input LCh color. Defaults to ICC_D50, \
            as in `Lab_to_RGB`.
        `observer` (Observer, optional): The observer of the input LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    lab = LChab_to_Lab(*LCH, output=LStarOut.DIRECT)
    return Lab_to_RGB(lab, depth=depth, illuminant=illuminant, observer=observer, adaptation=adaptation,
                      color_space=color_space, gamut=gamut, mapping=mapping, output=output, **kwargs)


def RGB_to_Luv(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its CIE L*u*v* (CIELUV) values

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the output L*u*v* color. Defaults to D65.
        `observer` (Observer, optional): The observer of the output L*u*v* color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        TupleTriplet: L* (white=100), u* and v* with no fixed range. See `XYZ_to_Luv`.
    """
    white = {"illuminant": illuminant, "observer": observer, "adaptation": adaptation}
    xyz_val = RGB_to_XYZ(*color, depth=depth, color_space=color_space, output=ScaleOut.DIRECT, **white, **kwargs)
    return XYZ_to_Luv(xyz_val, xyz_illuminant=illuminant, luv_illuminant=illuminant, observer=observer,
                      adaptation=adaptation, output=output)


def Luv_to_RGB(
    *LUV: NumericColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes a CIE L*u*v* (CIELUV) color and returns its RGB values in any color space

    ### Args:
        `LUV` (NumericColor): L*u*v* color in 3 consecutive int or float values, L* 0 or more (white=100), \
            u* and v* with no fixed range, or list/tuple containing the same values
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input L*u*v* color. Defaults to D65.
        `observer` (Observer, optional): The observer of the input L*u*v* color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # The L*u*v* values are relative to the white of `illuminant`, so decode them with that white
    white = {"observer": observer, "adaptation": adaptation}
    xyz_val = Luv_to_XYZ(*LUV, luv_illuminant=illuminant, xyz_illuminant=illuminant, **white)
    return XYZ_to_RGB(xyz_val, depth=depth, illuminant=illuminant, color_space=color_space, gamut=gamut,
                      mapping=mapping, output=output, **white, **kwargs)


def RGB_to_LChuv(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its CIE LCh(uv) values (lightness, chroma, hue)

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the output LCh color. Defaults to D65, \
            as in `RGB_to_Luv`.
        `observer` (Observer, optional): The observer of the output LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`. `ROUND` gives the hue in range 0-359.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        TupleTriplet: L* (white=100), C*uv (0 or more) and huv in degrees (0-360, 360 excluded). See `Luv_to_LChuv`.
    """
    white = {"illuminant": illuminant, "observer": observer, "adaptation": adaptation}
    luv = RGB_to_Luv(*color, depth=depth, color_space=color_space, output=LStarOut.DIRECT, **white, **kwargs)
    return Luv_to_LChuv(luv, output=output)


def LChuv_to_RGB(
    *LCH: NumericColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes a CIE LCh(uv) color and returns its RGB values in any color space

    ### Args:
        `LCH` (NumericColor): L*, C*uv and huv in 3 consecutive int or float values, or list/tuple containing \
            the same: L* 0 or more (white=100), C*uv 0 or more, and huv in degrees (any angle)
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input LCh color. Defaults to D65, \
            as in `Luv_to_RGB`.
        `observer` (Observer, optional): The observer of the input LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    luv = LChuv_to_Luv(*LCH, output=LStarOut.DIRECT)
    return Luv_to_RGB(luv, depth=depth, illuminant=illuminant, observer=observer, adaptation=adaptation,
                      color_space=color_space, gamut=gamut, mapping=mapping, output=output, **kwargs)


def RGB_to_Yxy(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = ScaleOut.DIRECT,
    **kwargs) -> YxyTriplet:
    """### Takes an RGB color in any color space and returns its Yxy values (where Y is Luminance)

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `illuminant` (Illuminant): The illuminant for the output Yxy values. Defaults to D65.
        `observer` (Observer): The observer of the output Yxy values. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD.
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (ScaleOut, optional): The output format of Y, see `ScaleOut`. The scale is 0-100. \
            x and y are always in range 0-1, and aren't rounded.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3, \
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `sRGB`, `Rec709`, `Rec2020`, `PQ`, \
              `ROMM`, `ECI`, `SMPTE_240M` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        YxyTriplet: Y, x, y

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    white = {"illuminant": illuminant, "observer": observer}
    xyz_ = RGB_to_XYZ(*color, depth=depth, adaptation=adaptation, color_space=color_space,
                      output=ScaleOut.NORMALIZED, **white, **kwargs)
    return XYZ_to_Yxy(xyz_, big_float=False, output=output, **white)


def Yxy_to_RGB(
    *Yxy: NumericColor,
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
    """### Takes a Yxy color and returns its RGB values in any color space

    ### Args:
        `Yxy` (NumericColor): Y as an int(0, 100), float(0, 100) or float(0, 1), and x, y in range 0-1, \
            in 3 consecutive values or a list/tuple containing the same
        `big_float` (bool, optional): Whether a float Y is on the 0-100 scale (an int Y always is). Defaults to True.
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input Yxy color. Defaults to D65.
        `observer` (Observer, optional): The observer of the input Yxy color. Defaults to DEG_2.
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
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3, \
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `sRGB`, `Rec709`, `Rec2020`, `PQ`, \
              `ROMM`, `ECI`, `SMPTE_240M` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    xyz_val = Yxy_to_XYZ(*Yxy, big_float=big_float, output=ScaleOut.NORMALIZED)
    return XYZ_to_RGB(
        xyz_val,
        big_float=False,
        depth=depth,
        illuminant=illuminant,
        observer=observer,
        adaptation=adaptation,
        color_space=color_space,
        gamut=gamut,
        mapping=mapping,
        output=output,
        **kwargs)
