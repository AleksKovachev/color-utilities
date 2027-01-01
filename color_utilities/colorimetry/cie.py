"""Conversions between RGB, XYZ and the CIE color spaces: L*a*b*, LCh(ab), L*u*v*, LCh(uv) and Yxy"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import inf, sqrt

import numpy
from numpy import ndarray

from .._internal import arrays, inputs, outputs
from .._kernels import cie as cie_kernels
from .._kernels import colorimetry as colorimetry_kernels
from .._kernels import rgb_xyz as rgb_xyz_kernels
from .._kernels.transfer_functions import checks
from ..data.color_spaces import COLOR_SPACES as CS
from ..options import (RGBOut, ScaleOut, LStarOut, Adaptation, ColorSpace, Gamut, GamutMapping, Illuminant,
                       Observer)
from ..settings import settings
from ..types import AnyColor, HexOrTuple, NumericColor, Triplet, TupleTriplet, YxyTriplet

__all__ = [
    "XYZ_to_Lab", "Lab_to_XYZ", "Lab_to_LChab", "LChab_to_Lab", "XYZ_to_Luv", "Luv_to_XYZ",
    "Luv_to_LChuv", "LChuv_to_Luv", "get_Luv_saturation", "XYZ_to_Yxy", "Yxy_to_XYZ", "RGB_to_Lab",
    "Lab_to_RGB", "RGB_to_LChab", "LChab_to_RGB", "RGB_to_Luv", "Luv_to_RGB", "RGB_to_LChuv",
    "LChuv_to_RGB", "RGB_to_Yxy", "Yxy_to_RGB"]


def XYZ_to_Lab(
    *XYZ: NumericColor,
    big_float : bool = True,
    xyz_white: Illuminant | Triplet = Illuminant.D65,
    lab_white: Illuminant | Triplet = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = LStarOut.DIRECT) -> TupleTriplet | ndarray:
    """### Takes XYZ color and returns its CIE L*ab values

    ### Args:
        `XYZ` (NumericColor): XYZ color in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) \
            or list/tuple containing the same, or a numpy array of many colors, such as an image, \
            which gives an array of the same shape
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `xyz_white` (Illuminant | Triplet, optional): The white of the input XYZ color, see `Illuminant`. \
            Defaults to D65.
        `lab_white` (Illuminant | Triplet, optional): The white of the output L*ab color, see `Illuminant`. \
            Defaults to ICC_D50, the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (Observer, optional): The observer of the XYZ and L*ab colors. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `output` (LStarOut, optional): The output format, see `LStarOut`.

    The whites and observers are described in the Illuminant and Observer enums.

    ### Raises:
        TypeError: If `output` isn't an LStarOut member

    ### Returns:
        TupleTriplet | ndarray: L* > 0 (white=100, more for brighter colors), a* and b* with no fixed range

    ### References:
        - CIE 015:2018, 8.2.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, XYZ to Lab: http://www.brucelindbloom.com/index.html?Eqn_XYZ_to_Lab.html
    """
    if len(XYZ) == 1 and isinstance(XYZ[0], ndarray):
        return arrays.convert_array(
            XYZ_to_Lab, XYZ[0], big_float=big_float, xyz_white=xyz_white, lab_white=lab_white,
            observer=observer, adaptation=adaptation, output=output)
    # Refine arguments to be the correct type and form
    xyz_white, observer, _, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=xyz_white, observer=observer, adaptation=adaptation)
    lab_white = colorimetry_kernels.check_colorimetry(white=lab_white, observer=observer)[0]

    # Check values integrity
    XYZ = inputs.check_XYZ(XYZ, normalized=True, big_float=big_float)

    XYZ = colorimetry_kernels.adapt_XYZ(XYZ, xyz_white, lab_white, observer, adaptation)
    LAB = cie_kernels.XYZ_to_Lab(XYZ, colorimetry_kernels.get_white_values(lab_white, observer))

    return outputs.return_LStar(LAB, output)


def Lab_to_XYZ(
    *LAB: NumericColor,
    lab_white: Illuminant | Triplet = Illuminant.ICC_D50,
    xyz_white: Illuminant | Triplet = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = ScaleOut.DIRECT) -> TupleTriplet | ndarray:
    """### Converts CIE L*ab color to XYZ.
    L* 0 or more (white=100, more for brighter colors), a* and b* with no fixed range

    ### Args:
        `LAB` (NumericColor): L*ab color in 3 consecutive int or float values, L* 0 or more \
            (white=100; below 0 only for imaginary colors), a* and b* with no fixed range, or \
            list/tuple containing the same values, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `lab_white` (Illuminant | Triplet, optional): The white of the input L*ab color, see `Illuminant`. \
            Defaults to ICC_D50, the ICC PCS white used by Photoshop and other ICC applications.
        `xyz_white` (Illuminant | Triplet, optional): The white of the output XYZ color, see `Illuminant`. \
            Defaults to D65.
        `observer` (Observer, optional): The observer of the L*ab and XYZ colors. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet | ndarray: X, Y, Z on the 0-100 or 0-1 scale (Y above it for L* > 100)

    ### References:
        - CIE 015:2018, 8.2.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, Lab to XYZ, the same inverse with Y taken from L*: \
            http://www.brucelindbloom.com/index.html?Eqn_Lab_to_XYZ.html
        - Wikipedia, CIELAB, from CIELAB to CIEXYZ, the same inverse written with 6/29: \
            https://en.wikipedia.org/wiki/CIELAB_color_space#From_CIELAB_to_CIEXYZ
    """
    if len(LAB) == 1 and isinstance(LAB[0], ndarray):
        return arrays.convert_array(
            Lab_to_XYZ, LAB[0], lab_white=lab_white, xyz_white=xyz_white, observer=observer,
            adaptation=adaptation, output=output)
    # Check values integrity. a* and b* have no fixed range in CIELAB (CIE 015:2018, 8.2.1).
    LAB = inputs.check_Lab(LAB)

    # Refine arguments to be the correct type and form
    xyz_white, observer, _, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=xyz_white, observer=observer, adaptation=adaptation)
    lab_white = colorimetry_kernels.check_colorimetry(white=lab_white, observer=observer)[0]

    XYZ = cie_kernels.Lab_to_XYZ(LAB, colorimetry_kernels.get_white_values(lab_white, observer))
    XYZ = colorimetry_kernels.adapt_XYZ(XYZ, lab_white, xyz_white, observer, adaptation)

    return outputs.return_scale(XYZ, output)


def Lab_to_LChab(*LAB: NumericColor, output = LStarOut.DIRECT) -> TupleTriplet | ndarray:
    """### Converts a CIE L*a*b* color to CIE LCh(ab): lightness, chroma and hue angle

    The color keeps the white and observer of its L*a*b* values.
    A chroma of 0.0015 or less gives the hue 0. CSS Color 4 makes the hue powerless (`none`) there, \
        with the same limit in its sample code.

    ### Args:
        `LAB` (NumericColor): L*a*b* color in 3 consecutive int or float values, L* 0 or more \
            (white=100; below 0 only for imaginary colors), a* and b* with no fixed range, or \
            list/tuple containing the same values, or a numpy array of many colors, such as an \
            image, which gives an array of the same shape
        `output` (LStarOut, optional): The output format, see `LStarOut`. `ROUND` gives the hue in \
            range 0-359. Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't an LStarOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet | ndarray: L* (the same as the input's), C*ab (0 or more) and hab in degrees (0-360, 360 excluded)

    ### References:
        - CIE 015:2018, 8.2.1.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - CSS Color 4, 9.5, the powerless hue: https://www.w3.org/TR/css-color-4/#lab-to-lch
        - CSS Color 4, the chroma limit in the sample code, section 19: \
            https://www.w3.org/TR/css-color-4/#color-conversion-code
    """
    if len(LAB) == 1 and isinstance(LAB[0], ndarray):
        return arrays.convert_array(Lab_to_LChab, LAB[0], output=output)
    LAB = inputs.check_Lab(LAB)
    LCH = cie_kernels.Lab_to_LChab(LAB)

    return outputs.return_LStar(LCH, output, has_hue=True)


def LChab_to_Lab(*LCH: NumericColor, output = LStarOut.DIRECT) -> TupleTriplet | ndarray:
    """### Converts a CIE LCh(ab) color (lightness, chroma, hue angle) to CIE L*a*b*, the inverse of `Lab_to_LChab`

    ### Args:
        `LCH` (NumericColor): L*, C*ab and hab in 3 consecutive int or float values, or list/tuple \
            containing the same: L* 0 or more (white=100; below 0 only for imaginary colors), C*ab \
            0 or more, and hab in degrees (any angle), or a numpy array of many colors, such as an \
            image, which gives an array of the same shape
        `output` (LStarOut, optional): The output format, see `LStarOut`. Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't an LStarOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, C*ab is negative, or L* \
            is below 0 while `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet | ndarray: L*, a* and b*

    ### References:
        - CIE 015:2018, 8.2.1.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if len(LCH) == 1 and isinstance(LCH[0], ndarray):
        return arrays.convert_array(LChab_to_Lab, LCH[0], output=output)
    LCH = inputs.check_numbers(LCH, 3, "L*, C*, h")
    inputs.check_limits((LCH[1],), ((0, inf),), ("C*",))
    if not settings.allow_imaginary_colors:
        inputs.check_limits((LCH[0],), ((0, inf),), ("L*",))
    LAB = cie_kernels.LChab_to_Lab(LCH)

    return outputs.return_LStar(LAB, output)


def XYZ_to_Luv(
    *XYZ: NumericColor,
    big_float: bool = True,
    xyz_white: Illuminant | Triplet = Illuminant.D65,
    luv_white: Illuminant | Triplet = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = LStarOut.DIRECT) -> TupleTriplet | ndarray:
    """### Takes an XYZ color and returns its CIE L*u*v* (CIELUV) values

    L* is the same as CIELAB's. u* and v* come from the CIE 1976 UCS chromaticity (u', v') of the color and of \
        the white of `luv_white`.

    ### Args:
        `XYZ` (NumericColor): XYZ color in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) \
            or list/tuple containing the same, or a numpy array of many colors, such as an image, \
            which gives an array of the same shape
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `xyz_white` (Illuminant | Triplet, optional): The white of the input XYZ color, see `Illuminant`. \
            Defaults to D65.
        `luv_white` (Illuminant | Triplet, optional): The white of the output L*u*v* color, see `Illuminant`. \
            Defaults to D65.
        `observer` (Observer, optional): The observer of the XYZ and L*u*v* colors. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `output` (LStarOut, optional): The output format, see `LStarOut`. Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't an LStarOut member
        ValueError: If there aren't 3 values, or a value is NaN or infinite

    ### Returns:
        TupleTriplet | ndarray: L* 0 or more (white=100, more for brighter colors), u* and v* with no fixed range. \
            Black gives (0, 0, 0).

    ### References:
        - CIE 015:2018, 8.1 and 8.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if len(XYZ) == 1 and isinstance(XYZ[0], ndarray):
        return arrays.convert_array(
            XYZ_to_Luv, XYZ[0], big_float=big_float, xyz_white=xyz_white, luv_white=luv_white,
            observer=observer, adaptation=adaptation, output=output)
    xyz_white, observer, _, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=xyz_white, observer=observer, adaptation=adaptation)
    luv_white = colorimetry_kernels.check_colorimetry(white=luv_white, observer=observer)[0]
    XYZ = inputs.check_XYZ(XYZ, normalized=True, big_float=big_float)

    XYZ = colorimetry_kernels.adapt_XYZ(XYZ, xyz_white, luv_white, observer, adaptation)
    LUV = cie_kernels.XYZ_to_Luv(XYZ, colorimetry_kernels.get_white_values(luv_white, observer))

    return outputs.return_LStar(LUV, output)


def Luv_to_XYZ(
    *LUV: NumericColor,
    luv_white: Illuminant | Triplet = Illuminant.D65,
    xyz_white: Illuminant | Triplet = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    output = ScaleOut.DIRECT) -> TupleTriplet | ndarray:
    """### Converts a CIE L*u*v* (CIELUV) color to XYZ, the inverse of `XYZ_to_Luv`

    ### Args:
        `LUV` (NumericColor): L*u*v* color in 3 consecutive int or float values, L* 0 or more \
            (white=100; below 0 only for imaginary colors), u* and v* with no fixed range, or \
            list/tuple containing the same values, or a numpy array of many colors, such as an \
            image, which gives an array of the same shape
        `luv_white` (Illuminant | Triplet, optional): The white of the input L*u*v* color, see `Illuminant`. \
            Defaults to D65.
        `xyz_white` (Illuminant | Triplet, optional): The white of the output XYZ color, see `Illuminant`. \
            Defaults to D65.
        `observer` (Observer, optional): The observer of the L*u*v* and XYZ colors. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't a ScaleOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, L* is below 0 while \
            `settings.allow_imaginary_colors` is False, or u*, v* give the chromaticity v' = 0, which no color has

    ### Returns:
        TupleTriplet | ndarray: X, Y, Z on the 0-100 or 0-1 scale (Y above it for L* > 100). u*, v* outside the colors \
            that exist can give negative values.

    ### References:
        - CIE 015:2018, 8.1 and 8.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if len(LUV) == 1 and isinstance(LUV[0], ndarray):
        return arrays.convert_array(
            Luv_to_XYZ, LUV[0], luv_white=luv_white, xyz_white=xyz_white, observer=observer,
            adaptation=adaptation, output=output)
    LUV = inputs.check_numbers(LUV, 3, "L*, u*, v*")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((LUV[0],), ((0, inf),), ("L*",))
    xyz_white, observer, _, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=xyz_white, observer=observer, adaptation=adaptation)
    luv_white = colorimetry_kernels.check_colorimetry(white=luv_white, observer=observer)[0]

    XYZ = cie_kernels.Luv_to_XYZ(LUV, colorimetry_kernels.get_white_values(luv_white, observer))
    XYZ = colorimetry_kernels.adapt_XYZ(XYZ, luv_white, xyz_white, observer, adaptation)

    return outputs.return_scale(XYZ, output)


def Luv_to_LChuv(*LUV: NumericColor, output = LStarOut.DIRECT) -> TupleTriplet | ndarray:
    """### Converts a CIE L*u*v* color to CIE LCh(uv): lightness, chroma and hue angle

    The color keeps the white and observer of its L*u*v* values.
    A chroma of 0.0015 or less gives the hue 0, the same limit as `Lab_to_LChab`: C*uv is on the scale of C*ab.

    ### Args:
        `LUV` (NumericColor): L*u*v* color in 3 consecutive int or float values, L* 0 or more \
            (white=100; below 0 only for imaginary colors), u* and v* with no fixed range, or \
            list/tuple containing the same values, or a numpy array of many colors, such as an \
            image, which gives an array of the same shape
        `output` (LStarOut, optional): The output format, see `LStarOut`. `ROUND` gives the hue in \
            range 0-359. Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't an LStarOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet | ndarray: L* (the same as the input's), C*uv (0 or more) and huv in degrees (0-360, 360 excluded)

    ### References:
        - CIE 015:2018, 8.2.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if len(LUV) == 1 and isinstance(LUV[0], ndarray):
        return arrays.convert_array(Luv_to_LChuv, LUV[0], output=output)
    LUV = inputs.check_numbers(LUV, 3, "L*, u*, v*")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((LUV[0],), ((0, inf),), ("L*",))
    LCH = cie_kernels.Luv_to_LChuv(LUV)

    return outputs.return_LStar(LCH, output, has_hue=True)


def LChuv_to_Luv(*LCH: NumericColor, output = LStarOut.DIRECT) -> TupleTriplet | ndarray:
    """### Converts a CIE LCh(uv) color (lightness, chroma, hue angle) to CIE L*u*v*, the inverse of `Luv_to_LChuv`

    ### Args:
        `LCH` (NumericColor): L*, C*uv and huv in 3 consecutive int or float values, or list/tuple \
            containing the same: L* 0 or more (white=100; below 0 only for imaginary colors), C*uv \
            0 or more, and huv in degrees (any angle), or a numpy array of many colors, such as an \
            image, which gives an array of the same shape
        `output` (LStarOut, optional): The output format, see `LStarOut`. Defaults to DIRECT.

    ### Raises:
        TypeError: If a value isn't a number, or `output` isn't an LStarOut member
        ValueError: If there aren't 3 values, a value is NaN or infinite, C*uv is negative, or L* \
            is below 0 while `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet | ndarray: L*, u* and v*

    ### References:
        - CIE 015:2018, 8.2.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if len(LCH) == 1 and isinstance(LCH[0], ndarray):
        return arrays.convert_array(LChuv_to_Luv, LCH[0], output=output)
    LCH = inputs.check_numbers(LCH, 3, "L*, C*, h")
    inputs.check_limits((LCH[1],), ((0, inf),), ("C*",))
    if not settings.allow_imaginary_colors:
        inputs.check_limits((LCH[0],), ((0, inf),), ("L*",))
    LUV = cie_kernels.LChuv_to_Luv(LCH)

    return outputs.return_LStar(LUV, output)


def get_Luv_saturation(*LUV: NumericColor) -> float | ndarray:
    """### Returns the CIE 1976 u,v saturation (s_uv) of a CIE L*u*v* color

    Saturation is chroma relative to lightness: colors of the same chromaticity have the same \
        s_uv at any lightness. Black (L* = 0) has no chromaticity and gives 0.

    ### Args:
        `LUV` (NumericColor): L*u*v* color in 3 consecutive int or float values, L* 0 or more \
            (white=100; below 0 only for imaginary colors), u* and v* with no fixed range, or \
            list/tuple containing the same values, or a numpy array of many colors, such as an \
            image, which gives an array with one value for each color

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        float | ndarray: s_uv, 0 or more (0 for white and grays)

    ### References:
        - CIE 015:2018, 8.2.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if len(LUV) == 1 and isinstance(LUV[0], ndarray):
        return arrays.convert_array(get_Luv_saturation, LUV[0])
    L, U, V = inputs.check_numbers(LUV, 3, "L*, u*, v*")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((L,), ((0, inf),), ("L*",))

    # s_uv = 13 * ((u' - u'n)^2 + (v' - v'n)^2)^(1/2), and u*, v* = 13 * L* * (u' - u'n, v' - v'n), so
    # s_uv = (u*^2 + v*^2)^(1/2) / |L*|. The absolute value keeps it 0 or more below L* = 0.
    if isinstance(L, ndarray):
        saturation = numpy.sqrt(U ** 2.0 + V ** 2.0) / numpy.where(L == 0, 1, abs(L))
        return numpy.where(L == 0, 0.0, saturation)
    return sqrt(U ** 2 + V ** 2) / abs(L) if L != 0 else 0.0


def XYZ_to_Yxy(
    *XYZ: NumericColor,
    big_float: bool = True,
    white: Illuminant | Triplet = Illuminant.D65,
    observer = Observer.DEG_2,
    output = ScaleOut.DIRECT) -> YxyTriplet | ndarray:
    """### Converts XYZ color to Yxy

    #### x and y are chromaticity coordinates (fractions, in range 0-1 for real colors) in every \
        output. Only Y follows the output scale.

    ### Args:
        `XYZ` (NumericColor): XYZ values in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) or \
            list/tuple containing the same, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `white` (Illuminant | Triplet, optional): The white of the XYZ values. Only used for black (X = Y = Z = 0), \
            which has no chromaticity of its own and gets the x, y of this white. Defaults to D65.
        `observer` (Observer, optional): The observer of the white. Defaults to DEG_2.
        `output` (ScaleOut, optional): The output format of Y, see `ScaleOut`. The scale is 0-100. \
            x and y aren't rounded. They are in range 0-1 for colors inside the spectral locus.

    ### Raises:
        ValueError: If X + Y + Z is 0 for a color that isn't black (a color outside the spectral locus with \
            no chromaticity)

    ### Returns:
        YxyTriplet | ndarray: Y, x, y

    ### References:
        - CIE 015:2018, 7.3: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, XYZ to xyY, with the white's chromaticity for black: \
            http://www.brucelindbloom.com/index.html?Eqn_XYZ_to_xyY.html
    """
    if len(XYZ) == 1 and isinstance(XYZ[0], ndarray):
        return arrays.convert_array(
            XYZ_to_Yxy, XYZ[0], big_float=big_float, white=white, observer=observer, output=output)
    XYZ = inputs.check_XYZ(XYZ, big_float=big_float, normalized=True)
    white, observer, *_ = colorimetry_kernels.check_colorimetry(white=white, observer=observer)
    Yxy = cie_kernels.XYZ_to_Yxy(XYZ, colorimetry_kernels.get_white_values(white, observer))

    # Only Y has the 0-100 scale; x and y are fractions and are never rounded
    return outputs.return_scale(Yxy, output, scales=(100, 1, 1), rounded=(True, False, False))


def Yxy_to_XYZ(*Yxy: NumericColor, big_float: bool = True, output = ScaleOut.DIRECT) -> TupleTriplet | ndarray:
    """### Converts Yxy color to XYZ

    ### Args:
        `Yxy` (NumericColor): Y as an int(0, 100), float(0, 100) or float(0, 1), and x, y as \
            chromaticity coordinates in range 0-1, in 3 consecutive values or a list/tuple \
            containing the same. Imaginary colors can have Y below 0 and x, y outside 0-1. A numpy \
            array of many colors, such as an image, gives an array of the same shape.
        `big_float` (bool, optional): Whether a float Y is on the 0-100 scale (an int Y always is). Defaults to True.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If there aren't 3 values, a value is NaN or infinite, y is 0 for a color that isn't black, \
            or, while `settings.allow_imaginary_colors` is False, Y is below 0, x or y is outside 0-1, or \
            x + y is above 1

    ### Returns:
        TupleTriplet | ndarray: X, Y, Z

    ### References:
        - CIE 015:2018, 7.3: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, xyY to XYZ: http://www.brucelindbloom.com/index.html?Eqn_xyY_to_XYZ.html
    """
    if len(Yxy) == 1 and isinstance(Yxy[0], ndarray):
        return arrays.convert_array(Yxy_to_XYZ, Yxy[0], big_float=big_float, output=output)
    Yxy = inputs.check_Yxy(Yxy, big_float=big_float)
    XYZ = cie_kernels.Yxy_to_XYZ(Yxy)

    return outputs.return_scale(XYZ, output)


def RGB_to_Lab(
    *color: AnyColor,
    depth: int | None = None,
    white: Illuminant | Triplet = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    options: dict | None = None) -> TupleTriplet | ndarray:
    """### Takes an RGB color in any color space and returns its CIE L*ab values

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges, or \
                a numpy array of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `white` (Illuminant | Triplet, optional): The white of the output L*ab color, see `Illuminant`. \
            Defaults to ICC_D50, the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (Observer, optional): The observer of the output L*ab. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    The whites and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`).

    ### Returns:
        TupleTriplet | ndarray: L* > 0 (white=100, more for brighter colors), a* and b* with no fixed range

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            RGB_to_Lab, color[0], depth=depth, white=white, observer=observer,
            adaptation=adaptation, color_space=color_space, output=output, options=options)
    white, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white, observer=observer, color_space=color_space, adaptation=adaptation)
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)
    # Values outside 0-1 are colors outside the gamut (see Gamut.KEEP)
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)

    XYZ = rgb_xyz_kernels.RGB_to_XYZ(
        RGB, color_space, white, observer, adaptation, settings.matrix_source, **options)
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    LAB = cie_kernels.XYZ_to_Lab(XYZ, colorimetry_kernels.get_white_values(white, observer))

    return outputs.return_LStar(LAB, output)


def Lab_to_RGB(
    *LAB: NumericColor,
    depth: int | None = None,
    white: Illuminant | Triplet = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    options: dict | None = None) -> HexOrTuple | ndarray:
    """### Takes CIE L*ab color and returns its RGB values in any color space

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `LAB` (NumericColor): L*ab color in 3 consecutive int or float values, L* > 0 (white=100), \
            a* and b* with no fixed range, or list/tuple containing the same values, or a numpy \
            array of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `white` (Illuminant | Triplet, optional): The white of the input L*ab color, see `Illuminant`. \
            Defaults to ICC_D50, the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (Observer, optional): The observer of the input L*ab. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    The whites and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`).

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    if len(LAB) == 1 and isinstance(LAB[0], ndarray):
        return arrays.convert_array(
            Lab_to_RGB, LAB[0], depth=depth, white=white, observer=observer, adaptation=adaptation,
            color_space=color_space, gamut=gamut, mapping=mapping, output=output, options=options)
    LAB = inputs.check_Lab(LAB)
    white, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white, observer=observer, color_space=color_space, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)

    # The L*a*b* values are relative to the white of `white`, so decode them with that white
    XYZ = cie_kernels.Lab_to_XYZ(LAB, colorimetry_kernels.get_white_values(white, observer))
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    RGB = rgb_xyz_kernels.XYZ_to_RGB(
        XYZ, color_space, white, observer, adaptation, gamut, mapping, settings.matrix_source, **options)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=8 if depth is None else depth)

    return outputs.return_RGB(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)


def RGB_to_LChab(
    *color: AnyColor,
    depth: int | None = None,
    white: Illuminant | Triplet = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    options: dict | None = None) -> TupleTriplet | ndarray:
    """### Takes an RGB color in any color space and returns its CIE LCh(ab) values (lightness, chroma, hue)

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges, or \
                a numpy array of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `white` (Illuminant | Triplet, optional): The white of the output LCh color, see `Illuminant`. \
            Defaults to ICC_D50, as in `RGB_to_Lab`.
        `observer` (Observer, optional): The observer of the output LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`. `ROUND` gives the hue in range 0-359.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Returns:
        TupleTriplet | ndarray: L* (white=100), C*ab (0 or more) and hab in degrees (0-360, 360 excluded). \
            See `Lab_to_LChab`.
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            RGB_to_LChab, color[0], depth=depth, white=white, observer=observer,
            adaptation=adaptation, color_space=color_space, output=output, options=options)
    white, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white, observer=observer, color_space=color_space, adaptation=adaptation)
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)
    # Values outside 0-1 are colors outside the gamut (see Gamut.KEEP)
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)

    XYZ = rgb_xyz_kernels.RGB_to_XYZ(
        RGB, color_space, white, observer, adaptation, settings.matrix_source, **options)
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    LAB = cie_kernels.XYZ_to_Lab(XYZ, colorimetry_kernels.get_white_values(white, observer))
    LCH = cie_kernels.Lab_to_LChab(LAB)

    return outputs.return_LStar(LCH, output, has_hue=True)


def LChab_to_RGB(
    *LCH: NumericColor,
    depth: int | None = None,
    white: Illuminant | Triplet = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    options: dict | None = None) -> HexOrTuple | ndarray:
    """### Takes a CIE LCh(ab) color and returns its RGB values in any color space

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `LCH` (NumericColor): L*, C*ab and hab in 3 consecutive int or float values, or list/tuple \
            containing the same: L* 0 or more (white=100), C*ab 0 or more, and hab in degrees (any angle), \
            or a numpy array of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `white` (Illuminant | Triplet, optional): The white of the input LCh color, see `Illuminant`. \
            Defaults to ICC_D50, as in `Lab_to_RGB`.
        `observer` (Observer, optional): The observer of the input LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue
    """
    if len(LCH) == 1 and isinstance(LCH[0], ndarray):
        return arrays.convert_array(
            LChab_to_RGB, LCH[0], depth=depth, white=white, observer=observer,
            adaptation=adaptation, color_space=color_space, gamut=gamut, mapping=mapping,
            output=output, options=options)
    LCH = inputs.check_numbers(LCH, 3, "L*, C*, h")
    inputs.check_limits((LCH[1],), ((0, inf),), ("C*",))
    if not settings.allow_imaginary_colors:
        inputs.check_limits((LCH[0],), ((0, inf),), ("L*",))
    white, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white, observer=observer, color_space=color_space, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)

    # The values are relative to the white of `white`, so decode them with that white
    LAB = cie_kernels.LChab_to_Lab(LCH)
    XYZ = cie_kernels.Lab_to_XYZ(LAB, colorimetry_kernels.get_white_values(white, observer))
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    RGB = rgb_xyz_kernels.XYZ_to_RGB(
        XYZ, color_space, white, observer, adaptation, gamut, mapping, settings.matrix_source, **options)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=8 if depth is None else depth)

    return outputs.return_RGB(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)


def RGB_to_Luv(
    *color: AnyColor,
    depth: int | None = None,
    white: Illuminant | Triplet = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    options: dict | None = None) -> TupleTriplet | ndarray:
    """### Takes an RGB color in any color space and returns its CIE L*u*v* (CIELUV) values

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges, or \
                a numpy array of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `white` (Illuminant | Triplet, optional): The white of the output L*u*v* color, see `Illuminant`. \
            Defaults to D65.
        `observer` (Observer, optional): The observer of the output L*u*v* color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Returns:
        TupleTriplet | ndarray: L* (white=100), u* and v* with no fixed range. See `XYZ_to_Luv`.
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            RGB_to_Luv, color[0], depth=depth, white=white, observer=observer,
            adaptation=adaptation, color_space=color_space, output=output, options=options)
    white, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white, observer=observer, color_space=color_space, adaptation=adaptation)
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)
    # Values outside 0-1 are colors outside the gamut (see Gamut.KEEP)
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)

    XYZ = rgb_xyz_kernels.RGB_to_XYZ(
        RGB, color_space, white, observer, adaptation, settings.matrix_source, **options)
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    LUV = cie_kernels.XYZ_to_Luv(XYZ, colorimetry_kernels.get_white_values(white, observer))

    return outputs.return_LStar(LUV, output)


def Luv_to_RGB(
    *LUV: NumericColor,
    depth: int | None = None,
    white: Illuminant | Triplet = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    options: dict | None = None) -> HexOrTuple | ndarray:
    """### Takes a CIE L*u*v* (CIELUV) color and returns its RGB values in any color space

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `LUV` (NumericColor): L*u*v* color in 3 consecutive int or float values, L* 0 or more (white=100), \
            u* and v* with no fixed range, or list/tuple containing the same values, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `white` (Illuminant | Triplet, optional): The white of the input L*u*v* color, see `Illuminant`. \
            Defaults to D65.
        `observer` (Observer, optional): The observer of the input L*u*v* color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue
    """
    if len(LUV) == 1 and isinstance(LUV[0], ndarray):
        return arrays.convert_array(
            Luv_to_RGB, LUV[0], depth=depth, white=white, observer=observer, adaptation=adaptation,
            color_space=color_space, gamut=gamut, mapping=mapping, output=output, options=options)
    LUV = inputs.check_numbers(LUV, 3, "L*, u*, v*")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((LUV[0],), ((0, inf),), ("L*",))
    white, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white, observer=observer, color_space=color_space, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)

    # The L*u*v* values are relative to the white of `white`, so decode them with that white
    XYZ = cie_kernels.Luv_to_XYZ(LUV, colorimetry_kernels.get_white_values(white, observer))
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    RGB = rgb_xyz_kernels.XYZ_to_RGB(
        XYZ, color_space, white, observer, adaptation, gamut, mapping, settings.matrix_source, **options)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=8 if depth is None else depth)

    return outputs.return_RGB(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)


def RGB_to_LChuv(
    *color: AnyColor,
    depth: int | None = None,
    white: Illuminant | Triplet = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    options: dict | None = None) -> TupleTriplet | ndarray:
    """### Takes an RGB color in any color space and returns its CIE LCh(uv) values (lightness, chroma, hue)

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges, or \
                a numpy array of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `white` (Illuminant | Triplet, optional): The white of the output LCh color, see `Illuminant`. \
            Defaults to D65, as in `RGB_to_Luv`.
        `observer` (Observer, optional): The observer of the output LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`. `ROUND` gives the hue in range 0-359.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Returns:
        TupleTriplet | ndarray: L* (white=100), C*uv (0 or more) and huv in degrees (0-360, 360 excluded). \
            See `Luv_to_LChuv`.
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            RGB_to_LChuv, color[0], depth=depth, white=white, observer=observer,
            adaptation=adaptation, color_space=color_space, output=output, options=options)
    white, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white, observer=observer, color_space=color_space, adaptation=adaptation)
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)
    # Values outside 0-1 are colors outside the gamut (see Gamut.KEEP)
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)

    XYZ = rgb_xyz_kernels.RGB_to_XYZ(
        RGB, color_space, white, observer, adaptation, settings.matrix_source, **options)
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    LUV = cie_kernels.XYZ_to_Luv(XYZ, colorimetry_kernels.get_white_values(white, observer))
    LCH = cie_kernels.Luv_to_LChuv(LUV)

    return outputs.return_LStar(LCH, output, has_hue=True)


def LChuv_to_RGB(
    *LCH: NumericColor,
    depth: int | None = None,
    white: Illuminant | Triplet = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    options: dict | None = None) -> HexOrTuple | ndarray:
    """### Takes a CIE LCh(uv) color and returns its RGB values in any color space

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `LCH` (NumericColor): L*, C*uv and huv in 3 consecutive int or float values, or list/tuple \
            containing the same: L* 0 or more (white=100), C*uv 0 or more, and huv in degrees (any angle), \
            or a numpy array of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `white` (Illuminant | Triplet, optional): The white of the input LCh color, see `Illuminant`. Defaults to D65, \
            as in `Luv_to_RGB`.
        `observer` (Observer, optional): The observer of the input LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue
    """
    if len(LCH) == 1 and isinstance(LCH[0], ndarray):
        return arrays.convert_array(
            LChuv_to_RGB, LCH[0], depth=depth, white=white, observer=observer,
            adaptation=adaptation, color_space=color_space, gamut=gamut, mapping=mapping,
            output=output, options=options)
    LCH = inputs.check_numbers(LCH, 3, "L*, C*, h")
    inputs.check_limits((LCH[1],), ((0, inf),), ("C*",))
    if not settings.allow_imaginary_colors:
        inputs.check_limits((LCH[0],), ((0, inf),), ("L*",))
    white, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white, observer=observer, color_space=color_space, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)

    # The values are relative to the white of `white`, so decode them with that white
    LUV = cie_kernels.LChuv_to_Luv(LCH)
    XYZ = cie_kernels.Luv_to_XYZ(LUV, colorimetry_kernels.get_white_values(white, observer))
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    RGB = rgb_xyz_kernels.XYZ_to_RGB(
        XYZ, color_space, white, observer, adaptation, gamut, mapping, settings.matrix_source, **options)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=8 if depth is None else depth)

    return outputs.return_RGB(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)


def RGB_to_Yxy(
    *color: AnyColor,
    depth: int | None = None,
    white: Illuminant | Triplet = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = ScaleOut.DIRECT,
    options: dict | None = None) -> YxyTriplet | ndarray:
    """### Takes an RGB color in any color space and returns its Yxy values (where Y is Luminance)

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges, or \
                a numpy array of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `white` (Illuminant | Triplet): The white of the output Yxy values, see `Illuminant`. Defaults to D65.
        `observer` (Observer): The observer of the output Yxy values. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD.
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (ScaleOut, optional): The output format of Y, see `ScaleOut`. The scale is 0-100. \
            x and y are always in range 0-1, and aren't rounded.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    The whites and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    ### Returns:
        YxyTriplet | ndarray: Y, x, y

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            RGB_to_Yxy, color[0], depth=depth, white=white, observer=observer,
            adaptation=adaptation, color_space=color_space, output=output, options=options)
    white, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white, observer=observer, color_space=color_space, adaptation=adaptation)
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)
    # Values outside 0-1 are colors outside the gamut (see Gamut.KEEP)
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)

    XYZ = rgb_xyz_kernels.RGB_to_XYZ(
        RGB, color_space, white, observer, adaptation, settings.matrix_source, **options)
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    Yxy = cie_kernels.XYZ_to_Yxy(XYZ, colorimetry_kernels.get_white_values(white, observer))

    # Only Y has the 0-100 scale; x and y are fractions and are never rounded
    return outputs.return_scale(Yxy, output, scales=(100, 1, 1), rounded=(True, False, False))


def Yxy_to_RGB(
    *Yxy: NumericColor,
    big_float: bool = True,
    depth: int | None = None,
    white: Illuminant | Triplet = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    options: dict | None = None) -> HexOrTuple | ndarray:
    """### Takes a Yxy color and returns its RGB values in any color space

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `Yxy` (NumericColor): Y as an int(0, 100), float(0, 100) or float(0, 1), and x, y in  \
            range 0-1, in 3 consecutive values or a list/tuple containing the same, or a numpy \
            array of many colors, such as an image, which gives an array of the same shape
        `big_float` (bool, optional): Whether a float Y is on the 0-100 scale (an int Y always is). Defaults to True.
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `white` (Illuminant | Triplet, optional): The white of the input Yxy color, see `Illuminant`. Defaults to D65.
        `observer` (Observer, optional): The observer of the input Yxy color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    The whites and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    if len(Yxy) == 1 and isinstance(Yxy[0], ndarray):
        return arrays.convert_array(
            Yxy_to_RGB, Yxy[0], big_float=big_float, depth=depth, white=white, observer=observer,
            adaptation=adaptation, color_space=color_space, gamut=gamut, mapping=mapping,
            output=output, options=options)
    Yxy = inputs.check_Yxy(Yxy, big_float=big_float)
    white, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white, observer=observer, color_space=color_space, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)

    XYZ = cie_kernels.Yxy_to_XYZ(Yxy)
    RGB = rgb_xyz_kernels.XYZ_to_RGB(
        XYZ, color_space, white, observer, adaptation, gamut, mapping, settings.matrix_source, **options)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=8 if depth is None else depth)

    return outputs.return_RGB(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)
