"""Color differences: CIEDE2000 and deltaEOK"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import atan2, cos, degrees, dist, exp, inf, radians, sin, sqrt

from .._internal import inputs, numeric
from ..settings import settings
from ..types import NumericColor

__all__ = ["get_DeltaE2000", "get_DeltaE_OK"]


def get_DeltaE2000(
    LAB1: NumericColor,
    LAB2: NumericColor,
    kL: int | float = 1,
    kC: int | float = 1,
    kH: int | float = 1) -> float:
    """### Returns the CIEDE2000 color difference (delta E00) of two CIE L*a*b* colors

    How different the two colors look: 0 for the same color, and more the more they differ. \
        CSS Color 4 takes 2 as a difference just big enough to see. The order of the colors doesn't \
        matter. Both colors need the same illuminant and observer.

    ### Args:
        `LAB1` (NumericColor): The first L*a*b* color, a tuple/list of 3 int or float values: L* 0 \
            or more (white=100; below 0 only for imaginary colors), a* and b* with no fixed range
        `LAB2` (NumericColor): The second L*a*b* color, in the same form
        `kL` (int | float, optional): The weight of the lightness difference, above 0. A larger value makes it \
            count less, for an industry that judges lightness differences differently. Defaults to 1.
        `kC` (int | float, optional): The same for the chroma difference, above 0. Defaults to 1.
        `kH` (int | float, optional): The same for the hue difference, above 0. Defaults to 1.

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If a color doesn't have 3 values, a value is NaN or infinite, a weight isn't \
            above 0, or an L* is below 0 while `settings.allow_imaginary_colors` is False

    ### Returns:
        float: The difference, 0 or more

    ### References:
        - CIE 015:2018, 8.3.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Sharma, Wu and Dalal 2005, the implementation notes and test data: \
            https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/
        - CSS Color 4, 14.2.1, a difference of 2 as just big enough to see: \
            https://www.w3.org/TR/css-color-4/#GMA-Binary-local-MINDE
    """
    L1, A1, B1 = inputs.check_Lab(LAB1)
    L2, A2, B2 = inputs.check_Lab(LAB2)
    weights = inputs.check_numbers((kL, kC, kH), 3, "kL, kC, kH")
    if not all(i > 0 for i in weights):
        raise ValueError(f"kL, kC and kH must be above 0, got {weights}!")
    kL, kC, kH = weights

    # a' = (1 + G) * a*, with G = 0.5 * (1 - (C^7 / (C^7 + 25^7))^(1/2)) for the mean C*ab of the two
    # colors. It stretches the a* axis near gray. L' = L* and b' = b*.
    mean_chroma = (sqrt(A1 ** 2 + B1 ** 2) + sqrt(A2 ** 2 + B2 ** 2)) / 2
    G = 0.5 * (1 - sqrt(mean_chroma ** 7 / (mean_chroma ** 7 + 25 ** 7)))
    A1, A2 = (1 + G) * A1, (1 + G) * A2
    C1, C2 = sqrt(A1 ** 2 + B1 ** 2), sqrt(A2 ** 2 + B2 ** 2)
    # h' in degrees from 0 to 360, and 0 for a chroma of 0
    H1 = numeric.wrap_hue(degrees(atan2(B1, A1))) if C1 > 0 else 0.0
    H2 = numeric.wrap_hue(degrees(atan2(B2, A2))) if C2 > 0 else 0.0

    # The hue change dh' is h2' - h1' on the shorter arc (-180 to 180), and 0 when a chroma is 0.
    # The hue difference dH' = 2 * (C1' * C2')^(1/2) * sin(dh' / 2)
    hue_change = H2 - H1
    if C1 * C2 == 0:
        hue_change = 0.0
    elif hue_change > 180:
        hue_change -= 360
    elif hue_change < -180:
        hue_change += 360
    delta_L, delta_C = L2 - L1, C2 - C1
    delta_H = 2 * sqrt(C1 * C2) * sin(radians(hue_change) / 2)

    # The means of L', C' and h'. The mean hue is on the shorter arc, and the sum of the hues when a chroma is 0.
    mean_L, mean_C = (L1 + L2) / 2, (C1 + C2) / 2
    if C1 * C2 == 0:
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


def get_DeltaE_OK(OKLAB1: NumericColor, OKLAB2: NumericColor) -> float:
    """### Returns the deltaEOK color difference of two Oklab colors, as CSS Color 4 defines it

    How different the two colors look: 0 for the same color, and about 0.02 for a difference just \
        big enough to see (CSS's gamut mapping uses that). The order of the colors doesn't matter.

    ### Args:
        `OKLAB1` (NumericColor): The first Oklab color, a tuple/list of 3 int or float values: L 0 or \
            more (0 at black, 1 at white; below 0 only for imaginary colors), a and b with no fixed range
        `OKLAB2` (NumericColor): The second Oklab color, in the same form

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If a color doesn't have 3 values, a value is NaN or infinite, or an L is below \
            0 while `settings.allow_imaginary_colors` is False

    ### Returns:
        float: The difference, 0 or more

    ### References:
        - CSS Color 4, 20.3: https://www.w3.org/TR/css-color-4/#color-difference-OK
    """
    OKLAB1 = inputs.check_numbers(OKLAB1, 3, "L, a, b")
    OKLAB2 = inputs.check_numbers(OKLAB2, 3, "L, a, b")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((OKLAB1[0], OKLAB2[0]), ((0, inf), (0, inf)), ("L", "L"))

    # deltaEOK = (dL^2 + da^2 + db^2)^(1/2), the Euclidean distance in Oklab
    return dist(OKLAB1, OKLAB2)
