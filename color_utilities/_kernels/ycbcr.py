"""The math of Y'CbCr on normalized floats, with no checks and no formatting

The signals are E'Y in range 0-1 and E'CB, E'CR in range -0.5 to 0.5, before their quantization to code values. The
functions also take one array for each value of a color, for many colors at once, and return the same form.
"""
# pylint: disable=invalid-name
from ..data.constants import YCBCR_WEIGHTS
from ..options import YCbCrStandard
from ..types import Triplet


def RGB_to_YCbCr(RGB: Triplet, standard: YCbCrStandard) -> tuple[float, float, float]:
    """### Returns the Y'CbCr signals of an R'G'B' color

    ### Args:
        `RGB` (Triplet): Red, Green, Blue in range 0-1
        `standard` (YCbCrStandard): The standard, which sets the luma weights

    ### Returns:
        tuple[float, float, float]: E'Y in range 0-1, E'CB and E'CR in range -0.5 to 0.5. A gray gets its own \
            value as E'Y, and E'CB and E'CR of 0, exactly.

    ### References:
        - ITU-T H.273, 8.3: https://www.itu.int/rec/T-REC-H.273
        - ITU-R BT.601-7, 2.5: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
        - ITU-R BT.709-6, items 3.2 and 3.3: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
        - ITU-R BT.2020-2, Table 4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
    """
    R, G, B = RGB
    Kr, _, Kb = YCBCR_WEIGHTS[standard]
    # Luma,E'Y = Kr E'R + Kg E'G + Kb E'B with Kg = 1 - Kr - Kb, written with the differences from G. They're 0 for
    # a gray, so its luma is exact, while the sum of the three products is off by a rounding error for many grays.
    Y = G + Kr * (R - G) + Kb * (B - G)
    # The colour-difference signals. E'CB = (E'B - E'Y) / (2 (1 - Kb)) and
    # E'CR = (E'R - E'Y) / (2 (1 - Kr)) are BT.601's 1.772 and 1.402, BT.709's 1.8556 and 1.5748 and
    # BT.2020's 1.8814 and 1.4746.
    # In this form the rounding errors never put a signal outside its range, so there's nothing to clip.
    return Y, (B - Y) / (2 * (1 - Kb)), (R - Y) / (2 * (1 - Kr))


def YCbCr_to_RGB(YCbCr: Triplet, standard: YCbCrStandard) -> tuple[float, float, float]:
    """### Returns the R', G', B' values of a Y'CbCr color

    ### Args:
        `YCbCr` (Triplet): E'Y in range 0-1, E'CB and E'CR in range -0.5 to 0.5
        `standard` (YCbCrStandard): The standard, which sets the luma weights

    ### Returns:
        tuple[float, float, float]: Red, Green, Blue. Not every E'CB and E'CR fit every E'Y, so the values can be \
            outside the RGB range. Without a color difference (E'CB = E'CR = 0) all three are exactly E'Y.

    ### References:
        - ITU-T H.273, 8.3: https://www.itu.int/rec/T-REC-H.273
    """
    Y, Cb, Cr = YCbCr
    Kr, Kg, Kb = YCBCR_WEIGHTS[standard]

    # Invert the colour-difference signals of RGB_to_YCbCr, to E'R - E'Y and E'B - E'Y
    R_minus_Y = 2 * (1 - Kr) * Cr
    B_minus_Y = 2 * (1 - Kb) * Cb
    # The weights add up to 1, so E'Y = Kr E'R + Kg E'G + Kb E'B is the same as
    # Kr (E'R - E'Y) + Kg (E'G - E'Y) + Kb (E'B - E'Y) = 0, which gives E'G - E'Y
    return Y + R_minus_Y, Y - (Kr * R_minus_Y + Kb * B_minus_Y) / Kg, Y + B_minus_Y
