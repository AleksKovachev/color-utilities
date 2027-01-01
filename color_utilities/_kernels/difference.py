"""The math of the color differences, with no checks and no formatting"""
# pylint: disable=invalid-name
import math

import numpy
from numpy import ndarray, where

from .._internal.numeric import rectangular_to_polar
from ..types import Triplet


def get_DeltaE2000(LAB1: Triplet, LAB2: Triplet, kL: float, kC: float, kH: float) -> float | ndarray:
    """### Returns the CIEDE2000 color difference (delta E00) of two L*a*b* colors with the same white and observer

    ### Args:
        `LAB1` (Triplet): The first L*a*b* color, or one array for each of its values, for many colors at once
        `LAB2` (Triplet): The second L*a*b* color, in either form too
        `kL` (float): The weight of the lightness difference, above 0
        `kC` (float): The same for the chroma difference
        `kH` (float): The same for the hue difference

    ### Returns:
        float | ndarray: The difference, 0 or more

    ### References:
        - CIE 015:2018, 8.3.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Sharma, Wu and Dalal 2005, the implementation notes and test data: \
            https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/
    """
    L1, A1, B1 = LAB1
    L2, A2, B2 = LAB2
    is_array = isinstance(L1, ndarray) or isinstance(L2, ndarray)
    # The functions have the same names in both modules
    module = numpy if is_array else math
    sqrt, sin, cos, exp, radians = module.sqrt, module.sin, module.cos, module.exp, module.radians

    # a' = (1 + G) * a*, with G = 0.5 * (1 - (C^7 / (C^7 + 25^7))^(1/2)) for the mean C*ab of the two
    # colors. It stretches the a* axis near gray. L' = L* and b' = b*.
    mean_chroma = (sqrt(A1 ** 2 + B1 ** 2) + sqrt(A2 ** 2 + B2 ** 2)) / 2
    G = 0.5 * (1 - sqrt(mean_chroma ** 7 / (mean_chroma ** 7 + 25 ** 7)))
    A1, A2 = (1 + G) * A1, (1 + G) * A2
    # C' and h' in degrees from 0 to 360, with h' = 0 for a chroma of 0
    C1, H1 = rectangular_to_polar(A1, B1, powerless_chroma=0)
    C2, H2 = rectangular_to_polar(A2, B2, powerless_chroma=0)

    # The hue change dh' is h2' - h1' on the shorter arc (-180 to 180), and 0 when a chroma is 0.
    # The hue difference dH' = 2 * (C1' * C2')^(1/2) * sin(dh' / 2)
    hue_change = H2 - H1
    if is_array:
        hue_change = hue_change + where(hue_change > 180, -360, where(hue_change < -180, 360, 0))
        hue_change = where(C1 * C2 == 0, 0.0, hue_change)
    elif C1 * C2 == 0:
        hue_change = 0.0
    elif hue_change > 180:
        hue_change -= 360
    elif hue_change < -180:
        hue_change += 360
    delta_L, delta_C = L2 - L1, C2 - C1
    delta_H = 2 * sqrt(C1 * C2) * sin(radians(hue_change) / 2)

    # The means of L', C' and h'. The mean hue is on the shorter arc, and the sum of the hues when a chroma is 0.
    mean_L, mean_C = (L1 + L2) / 2, (C1 + C2) / 2
    if is_array:
        turn = where(abs(H1 - H2) <= 180, 0, where(H1 + H2 < 360, 360, -360))
        mean_H = where(C1 * C2 == 0, H1 + H2, (H1 + H2 + turn) / 2)
    elif C1 * C2 == 0:
        mean_H = H1 + H2
    elif abs(H1 - H2) <= 180:
        mean_H = (H1 + H2) / 2
    elif H1 + H2 < 360:
        mean_H = (H1 + H2 + 360) / 2
    else:
        mean_H = (H1 + H2 - 360) / 2

    # The weighting functions:
    # SL = 1 + 0.015 * (L' - 50)^2 / (20 + (L' - 50)^2)^(1/2), SC = 1 + 0.045 * C', SH = 1 + 0.015 * C' * T, with
    # T = 1 - 0.17 * cos(h' - 30) + 0.24 * cos(2h') + 0.32 * cos(3h' + 6) - 0.20 * cos(4h' - 63)
    T = (1 - 0.17 * cos(radians(mean_H - 30)) + 0.24 * cos(radians(2 * mean_H))
         + 0.32 * cos(radians(3 * mean_H + 6)) - 0.20 * cos(radians(4 * mean_H - 63)))
    S_L = 1 + 0.015 * (mean_L - 50) ** 2 / sqrt(20 + (mean_L - 50) ** 2)
    S_C = 1 + 0.045 * mean_C
    S_H = 1 + 0.015 * mean_C * T
    # The rotation term for blues: RT = -sin(2 * d_theta) * RC, with d_theta = 30 * exp(-((h' - 275) / 25)^2)
    # degrees and RC = 2 * (C'^7 / (C'^7 + 25^7))^(1/2)
    rotation = 30 * exp(-((mean_H - 275) / 25) ** 2)
    R_T = -sin(radians(2 * rotation)) * 2 * sqrt(mean_C ** 7 / (mean_C ** 7 + 25 ** 7))

    # delta E00 = (l^2 + c^2 + h^2 + RT * c * h)^(1/2), with the weighted differences
    # l = dL' / (kL * SL), c = dC' / (kC * SC) and h = dH' / (kH * SH)
    lightness, chroma, hue = delta_L / (kL * S_L), delta_C / (kC * S_C), delta_H / (kH * S_H)
    return sqrt(lightness ** 2 + chroma ** 2 + hue ** 2 + R_T * chroma * hue)
