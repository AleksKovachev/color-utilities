"""The math of the CIE color spaces, with no checks and no formatting

X, Y, Z are on the 0-1 scale (Y = 1 at the white), and `white` is the X, Y, Z of the reference \
    white with Y = 1, a value of `ILLUMINANTS`.
"""
# pylint: disable=invalid-name
from typing import Final

from .._internal import numeric
from ..data.constants import CIE_E, CIE_K
from ..types import Triplet

# The largest chroma that has no hue. CSS Color 4 makes the hue powerless there: the limit of the sample code in
# section 19, https://www.w3.org/TR/css-color-4/#color-conversion-code. C*uv is on the scale of C*ab.
POWERLESS_CHROMA: Final[float] = 0.0015


def XYZ_to_Lab(X: float, Y: float, Z: float, white: Triplet) -> tuple[float, float, float]:
    """### Converts XYZ to CIE L*a*b*

    ### Args:
        `X`, `Y`, `Z` (float): The color, adapted to `white`
        `white` (Triplet): The X, Y, Z of the reference white

    ### Returns:
        tuple[float, float, float]: L* (100 at the white), a* and b*

    ### References:
        - CIE 015:2018, 8.2.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, XYZ to Lab: http://www.brucelindbloom.com/index.html?Eqn_XYZ_to_Lab.html
    """
    # Relative to the reference white
    X, Y, Z = X / white[0], Y / white[1], Z / white[2]

    # Calculate function of X, Y, Z. That's f(x), f(y), f(z)
    X, Y, Z = (i ** (1/3) if i > CIE_E else ((CIE_K * i) + 16) / 116 for i in (X, Y, Z))

    # Calculate L*ab based on functions
    return (116 * Y) - 16, 500 * (X - Y), 200 * (Y - Z)


def Lab_to_XYZ(L: float, A: float, B: float, white: Triplet) -> tuple[float, float, float]:
    """### Converts CIE L*a*b* to XYZ, the inverse of `XYZ_to_Lab`

    ### Args:
        `L`, `A`, `B` (float): L* (100 at the white), a* and b*
        `white` (Triplet): The X, Y, Z of the reference white

    ### Returns:
        tuple[float, float, float]: X, Y, Z, relative to `white`

    ### References:
        - CIE 015:2018, 8.2.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, Lab to XYZ, the same inverse with Y taken from L*: \
            http://www.brucelindbloom.com/index.html?Eqn_Lab_to_XYZ.html
    """
    # Calculate function of X, Y, Z. That's f(x), f(y), f(z)
    Y = (L + 16) / 116
    X = A / 500 + Y
    Z = Y - B / 200
    # Inverse of CIE 015:2018, 8.2.1 with the exact constants, matching XYZ_to_Lab
    X, Y, Z = [i**3 if i**3 > CIE_E else (116 * i - 16) / CIE_K for i in (X, Y, Z)]

    # The values are relative to the reference white
    return X * white[0], Y * white[1], Z * white[2]


def Lab_to_LChab(L: float, A: float, B: float) -> tuple[float, float, float]:
    """### Converts CIE L*a*b* to CIE LCh(ab)

    ### Returns:
        tuple[float, float, float]: L*, C*ab and hab in degrees (0-360, 360 excluded). A chroma of \
            `POWERLESS_CHROMA` or less gives the hue 0.

    ### References:
        - CIE 015:2018, 8.2.1.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - CSS Color 4, 9.5, the powerless hue: https://www.w3.org/TR/css-color-4/#lab-to-lch
    """
    # C*ab = (a*^2 + b*^2)^(1/2) and hab = arctan(b*/a*)
    C, H = numeric.rectangular_to_polar(A, B, POWERLESS_CHROMA)
    return L, C, H


def LChab_to_Lab(L: float, C: float, H: float) -> tuple[float, float, float]:
    """### Converts CIE LCh(ab), with the hue in degrees (any angle), to CIE L*a*b*, the inverse of `Lab_to_LChab`

    ### References:
        - CIE 015:2018, 8.2.1.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    # a* = C*ab * cos(hab) and b* = C*ab * sin(hab)
    A, B = numeric.polar_to_rectangular(C, H)
    return L, A, B


def XYZ_to_Luv(X: float, Y: float, Z: float, white: Triplet) -> tuple[float, float, float]:
    """### Converts XYZ to CIE L*u*v*

    ### Args:
        `X`, `Y`, `Z` (float): The color, adapted to `white`
        `white` (Triplet): The X, Y, Z of the reference white

    ### Returns:
        tuple[float, float, float]: L* (100 at the white), u* and v*. Black gives (0, 0, 0).

    ### References:
        - CIE 015:2018, 8.1 and 8.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    u_prime, v_prime = get_UCS_chromaticity(X, Y, Z)
    u_white, v_white = get_UCS_chromaticity(*white)

    # The same L* as CIELAB: 116 * f(Y/Yn) - 16, which is CIE_K * Y/Yn near black
    Y /= white[1]
    L = 116 * Y ** (1 / 3) - 16 if Y > CIE_E else CIE_K * Y

    # u* = 13 * L* * (u' - u'n) and v* = 13 * L* * (v' - v'n). Black gives 0, since L* is 0.
    return L, 13 * L * (u_prime - u_white), 13 * L * (v_prime - v_white)


def Luv_to_XYZ(L: float, U: float, V: float, white: Triplet) -> tuple[float, float, float]:
    """### Converts CIE L*u*v* to XYZ, the inverse of `XYZ_to_Luv`

    ### Args:
        `L`, `U`, `V` (float): L* (100 at the white), u* and v*
        `white` (Triplet): The X, Y, Z of the reference white

    ### Raises:
        ValueError: If the values give the chromaticity v' = 0, which no color has and which can't be divided by

    ### Returns:
        tuple[float, float, float]: X, Y, Z, relative to `white`

    ### References:
        - CIE 015:2018, 8.1 and 8.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if L == 0:
        return 0.0, 0.0, 0.0

    # u' = u* / (13 * L*) + u'n and v' = v* / (13 * L*) + v'n
    u_white, v_white = get_UCS_chromaticity(*white)
    u_prime = U / (13 * L) + u_white
    v_prime = V / (13 * L) + v_white
    if v_prime == 0:
        raise ValueError(f"L*, u*, v* = {(L, U, V)} give the chromaticity v' = 0, which no color has!")

    # The inverse of L* = 116 * f(Y/Yn) - 16. CIE_K * CIE_E is 8, the L* where the two parts meet.
    Y = (((L + 16) / 116) ** 3 if L > CIE_K * CIE_E else L / CIE_K) * white[1]
    # From u' = 4X / (X + 15Y + 3Z) and v' = 9Y / (X + 15Y + 3Z)
    return Y * 9 * u_prime / (4 * v_prime), Y, Y * (12 - 3 * u_prime - 20 * v_prime) / (4 * v_prime)


def Luv_to_LChuv(L: float, U: float, V: float) -> tuple[float, float, float]:
    """### Converts CIE L*u*v* to CIE LCh(uv)

    ### Returns:
        tuple[float, float, float]: L*, C*uv and huv in degrees (0-360, 360 excluded). A chroma of \
            `POWERLESS_CHROMA` or less gives the hue 0.

    ### References:
        - CIE 015:2018, 8.2.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    # C*uv = (u*^2 + v*^2)^(1/2) and huv = arctan(v*/u*)
    C, H = numeric.rectangular_to_polar(U, V, POWERLESS_CHROMA)
    return L, C, H


def LChuv_to_Luv(L: float, C: float, H: float) -> tuple[float, float, float]:
    """### Converts CIE LCh(uv), with the hue in degrees (any angle), to CIE L*u*v*, the inverse of `Luv_to_LChuv`

    ### References:
        - CIE 015:2018, 8.2.2.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    # u* = C*uv * cos(huv) and v* = C*uv * sin(huv)
    U, V = numeric.polar_to_rectangular(C, H)
    return L, U, V


def XYZ_to_Yxy(X: float, Y: float, Z: float, white: Triplet) -> tuple[float, float, float]:
    """### Converts XYZ to Yxy

    ### Args:
        `X`, `Y`, `Z` (float): The color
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
    # x = X / (X + Y + Z) is undefined for black, so it gets the chromaticity of the reference white.
    # Xc, Yc, Zc are only for the chromaticity: Y stays as it is, since it's part of the output.
    Xc, Yc, Zc = X, Y, Z
    if X + Y + Z == 0:
        if (X, Y, Z) != (0, 0, 0):
            raise ValueError(f"X, Y, Z = {(X, Y, Z)} add up to 0, so they have no chromaticity!")
        Xc, Yc, Zc = white
    return Y, Xc / (Xc + Yc + Zc), Yc / (Xc + Yc + Zc)


def Yxy_to_XYZ(Y: float, x: float, y: float) -> tuple[float, float, float]:
    """### Converts Yxy to XYZ, the inverse of `XYZ_to_Yxy`. y can only be 0 for black.

    ### References:
        - CIE 015:2018, 7.3: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, xyY to XYZ: http://www.brucelindbloom.com/index.html?Eqn_xyY_to_XYZ.html
    """
    # y can only be 0 for black, where X = Y = Z = 0
    X, Z = (x * Y / y, (1 - x - y) * Y / y) if y else (0.0, 0.0)
    return X, Y, Z


def get_UCS_chromaticity(X: float, Y: float, Z: float) -> tuple[float, float]:
    """### Returns the CIE 1976 UCS chromaticity u', v' of X, Y, Z (CIE 015:2018, 8.1)

    Black has no chromaticity and gives (0, 0): CIELUV multiplies it by L*, which is 0 there.

    ### References:
        - CIE 015:2018, 8.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    # u' = 4X / (X + 15Y + 3Z) and v' = 9Y / (X + 15Y + 3Z)
    denominator = X + 15 * Y + 3 * Z
    if denominator == 0:
        return 0.0, 0.0
    return 4 * X / denominator, 9 * Y / denominator
