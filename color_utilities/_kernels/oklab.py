"""The math of Oklab and OkLCh, with no checks and no formatting

X, Y, Z are on the 0-1 scale, relative to Oklab's white, `Illuminant.CSS_D65`. L is 0 at black and 1 at that white.

The conversions also take one array for each value of a color, for many colors at once, and return the same form.
"""
# pylint: disable=invalid-name
from math import copysign
from typing import Final

import numpy
from numpy import ndarray

from .._internal import numeric
from ..data.oklab import OKLAB_MATRICES
from ..types import Triplet

# The largest chroma that has no hue. CSS Color 4 makes the hue powerless there: the limit of the sample code in
# section 19, https://www.w3.org/TR/css-color-4/#color-conversion-code
POWERLESS_CHROMA: Final[float] = 0.000004


def XYZ_to_Oklab(XYZ: Triplet) -> tuple[float, float, float]:
    """### Converts XYZ to Oklab

    ### Args:
        `XYZ` (Triplet): The color, adapted to `Illuminant.CSS_D65`

    ### Returns:
        tuple[float, float, float]: L (1 at the white), a and b

    ### References:
        - Ottosson, "A perceptual color space for image processing", 2020: https://bottosson.github.io/posts/oklab/
        - CSS Color 4, 9.2 and the sample code of section 19: https://www.w3.org/TR/css-color-4/#ok-lab
    """
    # The cone responses (LMS) and their cube roots. The roots keep the sign, as CSS's Math.cbrt does:
    # XYZ values outside the spectral locus can give a negative response.
    LMS = numeric.apply_matrix(OKLAB_MATRICES["XYZ to LMS"], XYZ)
    if isinstance(LMS[0], ndarray):
        LMS = [numpy.copysign(abs(i) ** (1 / 3), i) for i in LMS]
    else:
        LMS = [copysign(abs(i) ** (1 / 3), i) for i in LMS]
    return numeric.apply_matrix(OKLAB_MATRICES["LMS to Lab"], LMS)


def Oklab_to_XYZ(OKLAB: Triplet) -> tuple[float, float, float]:
    """### Converts Oklab to XYZ, the inverse of `XYZ_to_Oklab`

    ### Args:
        `OKLAB` (Triplet): L (1 at the white), a and b

    ### Returns:
        tuple[float, float, float]: X, Y, Z, relative to `Illuminant.CSS_D65`

    ### References:
        - Ottosson, "A perceptual color space for image processing", 2020: https://bottosson.github.io/posts/oklab/
        - CSS Color 4, 9.2 and the sample code of section 19: https://www.w3.org/TR/css-color-4/#ok-lab
    """
    # The cube roots of the cone responses (LMS), then the responses
    LMS = numeric.apply_matrix(OKLAB_MATRICES["Lab to LMS"], OKLAB)
    LMS = [i ** 3 for i in LMS]
    return numeric.apply_matrix(OKLAB_MATRICES["LMS to XYZ"], LMS)


def Oklab_to_OkLCh(OKLAB: Triplet) -> tuple[float, float, float]:
    """### Converts Oklab to OkLCh

    The gamut mapping has its own OkLCh, with the hue in radians and no powerless hue.

    ### Args:
        `OKLAB` (Triplet): L (1 at the white), a and b

    ### Returns:
        tuple[float, float, float]: L, C and h in degrees (0-360, 360 excluded). A chroma of `POWERLESS_CHROMA` \
            or less gives the hue 0.

    ### References:
        - CSS Color 4, 9.5, the powerless hue: https://www.w3.org/TR/css-color-4/#lab-to-lch
    """
    L, A, B = OKLAB
    # C = (a^2 + b^2)^(1/2) and h = arctan(b/a), as for CIE LCh(ab)
    C, H = numeric.rectangular_to_polar(A, B, POWERLESS_CHROMA)
    return L, C, H


def OkLCh_to_Oklab(OKLCH: Triplet) -> tuple[float, float, float]:
    """### Converts OkLCh to Oklab, the inverse of `Oklab_to_OkLCh`

    ### Args:
        `OKLCH` (Triplet): L (1 at the white), C and h in degrees (any angle)

    ### Returns:
        tuple[float, float, float]: L, a and b

    ### References:
        - CSS Color 4, 9.6: https://www.w3.org/TR/css-color-4/#lch-to-lab
    """
    L, C, H = OKLCH
    # a = C * cos(h) and b = C * sin(h), as for CIE LCh(ab)
    A, B = numeric.polar_to_rectangular(C, H)
    return L, A, B
