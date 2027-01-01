"""The math of the CIE color spaces, with no checks and no formatting

X, Y, Z are on the 0-1 scale (Y = 1 at the white), and `white` is the X, Y, Z of the reference \
    white with Y = 1, a value of `ILLUMINANTS`.

The conversions also take one array for each value of a color, for many colors at once, and return \
    the same form. `numpy.where` picks between the parts of a formula.
"""
# pylint: disable=invalid-name
from typing import Final

import numpy
from numpy import ndarray, where

from .._internal import numeric
from .._internal.arrays import ArrayValueError
from ..data.constants import CIE_E, CIE_K
from ..types import Triplet

# The largest chroma that has no hue. CSS Color 4 makes the hue powerless there: the limit of the sample code
# in section 19, https://www.w3.org/TR/css-color-4/#color-conversion-code. C*uv is on the scale of C*ab.
POWERLESS_CHROMA: Final[float] = 0.0015


def XYZ_to_Lab(XYZ: Triplet, white: Triplet) -> tuple[float, float, float]:
    """### Converts XYZ to CIE L*a*b*

    ### Args:
        `XYZ` (Triplet): The color, adapted to `white`
        `white` (Triplet): The X, Y, Z of the reference white

    ### Returns:
        tuple[float, float, float]: L* (100 at the white), a* and b*

    ### References:
        - CIE 015:2018, 8.2.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, XYZ to Lab: http://www.brucelindbloom.com/index.html?Eqn_XYZ_to_Lab.html
    """
    # Relative to the reference white
    X, Y, Z = XYZ[0] / white[0], XYZ[1] / white[1], XYZ[2] / white[2]

    # Calculate function of X, Y, Z. That's f(x), f(y), f(z)
    if isinstance(X, ndarray):
        X, Y, Z = [where(i > CIE_E, numpy.maximum(i, CIE_E) ** (1/3), ((CIE_K * i) + 16) / 116)
                   for i in (X, Y, Z)]
    else:
        X, Y, Z = [i ** (1/3) if i > CIE_E else ((CIE_K * i) + 16) / 116 for i in (X, Y, Z)]

    # Calculate L*ab based on functions
    return (116 * Y) - 16, 500 * (X - Y), 200 * (Y - Z)


def Lab_to_XYZ(LAB: Triplet, white: Triplet) -> tuple[float, float, float]:
    """### Converts CIE L*a*b* to XYZ, the inverse of `XYZ_to_Lab`

    ### Args:
        `LAB` (Triplet): L* (100 at the white), a* and b*
        `white` (Triplet): The X, Y, Z of the reference white

    ### Returns:
        tuple[float, float, float]: X, Y, Z, relative to `white`

    ### References:
        - CIE 015:2018, 8.2.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, Lab to XYZ, the same inverse with Y taken from L*: \
            http://www.brucelindbloom.com/index.html?Eqn_Lab_to_XYZ.html
    """
    L, A, B = LAB
    # Calculate function of X, Y, Z. That's f(x), f(y), f(z)
    Y = (L + 16) / 116
    X = A / 500 + Y
    Z = Y - B / 200
    # Inverse of CIE 015:2018, 8.2.1 with the exact constants, matching XYZ_to_Lab
    if isinstance(X, ndarray):
        X, Y, Z = [where(i**3 > CIE_E, i**3, (116 * i - 16) / CIE_K) for i in (X, Y, Z)]
    else:
        X, Y, Z = [i**3 if i**3 > CIE_E else (116 * i - 16) / CIE_K for i in (X, Y, Z)]

    # The values are relative to the reference white
    return X * white[0], Y * white[1], Z * white[2]


def Lab_to_LChab(LAB: Triplet) -> tuple[float, float, float]:
    """### Converts CIE L*a*b* to CIE LCh(ab)

    ### Args:
        `LAB` (Triplet): L* (100 at the white), a* and b*

    ### Returns:
        tuple[float, float, float]: L*, C*ab and hab in degrees (0-360, 360 excluded). A chroma of \
            `POWERLESS_CHROMA` or less gives the hue 0.

    ### References:
        - CIE 015:2018, 8.2.1.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - CSS Color 4, 9.5, the powerless hue: https://www.w3.org/TR/css-color-4/#lab-to-lch
    """
    L, A, B = LAB
    # C*ab = (a*^2 + b*^2)^(1/2) and hab = arctan(b*/a*)
    C, H = numeric.rectangular_to_polar(A, B, POWERLESS_CHROMA)
    return L, C, H


def LChab_to_Lab(LCH: Triplet) -> tuple[float, float, float]:
    """### Converts CIE LCh(ab) to CIE L*a*b*, the inverse of `Lab_to_LChab`

    ### Args:
        `LCH` (Triplet): L* (100 at the white), C*ab and hab in degrees (any angle)

    ### Returns:
        tuple[float, float, float]: L*, a* and b*

    ### References:
        - CIE 015:2018, 8.2.1.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    L, C, H = LCH
    # a* = C*ab * cos(hab) and b* = C*ab * sin(hab)
    A, B = numeric.polar_to_rectangular(C, H)
    return L, A, B


def XYZ_to_Luv(XYZ: Triplet, white: Triplet) -> tuple[float, float, float]:
    """### Converts XYZ to CIE L*u*v*

    ### Args:
        `XYZ` (Triplet): The color, adapted to `white`
        `white` (Triplet): The X, Y, Z of the reference white

    ### Returns:
        tuple[float, float, float]: L* (100 at the white), u* and v*. Black gives (0, 0, 0).

    ### References:
        - CIE 015:2018, 8.1 and 8.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    u_prime, v_prime = get_UCS_chromaticity(XYZ)
    u_white, v_white = get_UCS_chromaticity(white)

    # The same L* as CIELAB: 116 * f(Y/Yn) - 16, which is CIE_K * Y/Yn near black
    Y = XYZ[1] / white[1]
    if isinstance(Y, ndarray):
        L = where(Y > CIE_E, 116 * numpy.maximum(Y, CIE_E) ** (1 / 3) - 16, CIE_K * Y)
    else:
        L = 116 * Y ** (1 / 3) - 16 if Y > CIE_E else CIE_K * Y

    # u* = 13 * L* * (u' - u'n) and v* = 13 * L* * (v' - v'n). Black gives 0, since L* is 0.
    return L, 13 * L * (u_prime - u_white), 13 * L * (v_prime - v_white)


def Luv_to_XYZ(LUV: Triplet, white: Triplet) -> tuple[float, float, float]:
    """### Converts CIE L*u*v* to XYZ, the inverse of `XYZ_to_Luv`

    ### Args:
        `LUV` (Triplet): L* (100 at the white), u* and v*
        `white` (Triplet): The X, Y, Z of the reference white

    ### Raises:
        ValueError: If the values give the chromaticity v' = 0, which no color has and which can't be divided by

    ### Returns:
        tuple[float, float, float]: X, Y, Z, relative to `white`

    ### References:
        - CIE 015:2018, 8.1 and 8.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    L, U, V = LUV
    if isinstance(L, ndarray):
        return _Luv_to_XYZ_arrays(LUV, white)
    if L == 0:
        return 0.0, 0.0, 0.0

    # u' = u* / (13 * L*) + u'n and v' = v* / (13 * L*) + v'n
    u_white, v_white = get_UCS_chromaticity(white)
    u_prime = U / (13 * L) + u_white
    v_prime = V / (13 * L) + v_white
    if v_prime == 0:
        raise ValueError(f"L*, u*, v* = {(L, U, V)} give the chromaticity v' = 0, which no color has!")

    # The inverse of L* = 116 * f(Y/Yn) - 16. CIE_K * CIE_E is 8, the L* where the two parts meet.
    Y = (((L + 16) / 116) ** 3 if L > CIE_K * CIE_E else L / CIE_K) * white[1]
    # From u' = 4X / (X + 15Y + 3Z) and v' = 9Y / (X + 15Y + 3Z)
    return Y * 9 * u_prime / (4 * v_prime), Y, Y * (12 - 3 * u_prime - 20 * v_prime) / (4 * v_prime)


def _Luv_to_XYZ_arrays(LUV: tuple[ndarray, ...], white: Triplet) -> tuple[ndarray, ndarray, ndarray]:
    """Converts many CIE L*u*v* colors to XYZ, as `Luv_to_XYZ` does"""
    L, U, V = LUV
    is_black = L == 0
    # 1 takes the place of the divisors of black, whose X, Y and Z are all 0
    divisor = where(is_black, 1, 13 * L)
    u_white, v_white = get_UCS_chromaticity(white)
    u_prime = U / divisor + u_white
    v_prime = where(is_black, 1.0, V / divisor + v_white)
    is_wrong = v_prime == 0
    if is_wrong.any():
        index = int(is_wrong.argmax())
        color = tuple(i[index].item() for i in LUV)
        raise ArrayValueError(f"L*, u*, v* = {color} give the chromaticity v' = 0, which no color has!", index)

    Y = where(L > CIE_K * CIE_E, ((L + 16) / 116) ** 3, L / CIE_K) * white[1]
    X = Y * 9 * u_prime / (4 * v_prime)
    Z = Y * (12 - 3 * u_prime - 20 * v_prime) / (4 * v_prime)
    return where(is_black, 0.0, X), Y, where(is_black, 0.0, Z)


def Luv_to_LChuv(LUV: Triplet) -> tuple[float, float, float]:
    """### Converts CIE L*u*v* to CIE LCh(uv)

    ### Args:
        `LUV` (Triplet): L* (100 at the white), u* and v*

    ### Returns:
        tuple[float, float, float]: L*, C*uv and huv in degrees (0-360, 360 excluded). A chroma of \
            `POWERLESS_CHROMA` or less gives the hue 0.

    ### References:
        - CIE 015:2018, 8.2.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    L, U, V = LUV
    # C*uv = (u*^2 + v*^2)^(1/2) and huv = arctan(v*/u*)
    C, H = numeric.rectangular_to_polar(U, V, POWERLESS_CHROMA)
    return L, C, H


def LChuv_to_Luv(LCH: Triplet) -> tuple[float, float, float]:
    """### Converts CIE LCh(uv) to CIE L*u*v*, the inverse of `Luv_to_LChuv`

    ### Args:
        `LCH` (Triplet): L* (100 at the white), C*uv and huv in degrees (any angle)

    ### Returns:
        tuple[float, float, float]: L*, u* and v*

    ### References:
        - CIE 015:2018, 8.2.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    L, C, H = LCH
    # u* = C*uv * cos(huv) and v* = C*uv * sin(huv)
    U, V = numeric.polar_to_rectangular(C, H)
    return L, U, V


def XYZ_to_Yxy(XYZ: Triplet, white: Triplet) -> tuple[float, float, float]:
    """### Converts XYZ to Yxy

    ### Args:
        `XYZ` (Triplet): The color
        `white` (Triplet): The X, Y, Z of the reference white, whose chromaticity black gets

    ### Raises:
        ValueError: If X + Y + Z is 0 for a color that isn't black, which has no chromaticity

    ### Returns:
        tuple[float, float, float]: Y (the same as the input's), x and y

    ### References:
        - CIE 015:2018, 7.3: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, XYZ to xyY, with the white's chromaticity for black: \
            http://www.brucelindbloom.com/index.html?Eqn_XYZ_to_xyY.html
    """
    X, Y, Z = XYZ
    # x = X / (X + Y + Z) is undefined for black, so it gets the chromaticity of the reference white.
    # Xc, Yc, Zc are only for the chromaticity: Y stays as it is, since it's part of the output.
    Xc, Yc, Zc = X, Y, Z
    if isinstance(X, ndarray):
        has_no_sum = X + Y + Z == 0
        is_black = (X == 0) & (Y == 0) & (Z == 0)
        is_wrong = has_no_sum & ~is_black
        if is_wrong.any():
            index = int(is_wrong.argmax())
            color = tuple(i[index].item() for i in XYZ)
            raise ArrayValueError(f"X, Y, Z = {color} add up to 0, so they have no chromaticity!", index)
        Xc, Yc, Zc = [where(is_black, i, j) for i, j in zip(white, XYZ)]
    elif X + Y + Z == 0:
        if (X, Y, Z) != (0, 0, 0):
            raise ValueError(f"X, Y, Z = {(X, Y, Z)} add up to 0, so they have no chromaticity!")
        Xc, Yc, Zc = white
    return Y, Xc / (Xc + Yc + Zc), Yc / (Xc + Yc + Zc)


def Yxy_to_XYZ(Yxy: Triplet) -> tuple[float, float, float]:
    """### Converts Yxy to XYZ, the inverse of `XYZ_to_Yxy`

    ### Args:
        `Yxy` (Triplet): Y (1 at the white), x and y. y can only be 0 for black.

    ### Returns:
        tuple[float, float, float]: X, Y, Z

    ### References:
        - CIE 015:2018, 7.3: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, xyY to XYZ: http://www.brucelindbloom.com/index.html?Eqn_xyY_to_XYZ.html
    """
    Y, x, y = Yxy
    # y can only be 0 for black, where X = Y = Z = 0
    if isinstance(y, ndarray):
        divisor = where(y == 0, 1.0, y)
        return where(y == 0, 0.0, x * Y / divisor), Y, where(y == 0, 0.0, (1 - x - y) * Y / divisor)
    X, Z = (x * Y / y, (1 - x - y) * Y / y) if y else (0.0, 0.0)
    return X, Y, Z


def get_UCS_chromaticity(XYZ: Triplet) -> tuple[float, float]:
    """### Returns the CIE 1976 UCS chromaticity u', v' of X, Y, Z (CIE 015:2018, 8.1)

    Black has no chromaticity and gives (0, 0): CIELUV multiplies it by L*, which is 0 there.

    ### References:
        - CIE 015:2018, 8.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    X, Y, Z = XYZ
    # u' = 4X / (X + 15Y + 3Z) and v' = 9Y / (X + 15Y + 3Z)
    denominator = X + 15 * Y + 3 * Z
    if isinstance(denominator, ndarray):
        has_none = denominator == 0
        denominator = where(has_none, 1.0, denominator)
        return where(has_none, 0.0, 4 * X / denominator), where(has_none, 0.0, 9 * Y / denominator)
    if denominator == 0:
        return 0.0, 0.0
    return 4 * X / denominator, 9 * Y / denominator
