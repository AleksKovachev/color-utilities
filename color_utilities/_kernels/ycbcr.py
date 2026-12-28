"""The luma weights of the Y'CbCr standards"""
# pylint: disable=invalid-name
from fractions import Fraction
from functools import cache
from math import lcm

from ..data.constants import YCBCR_WEIGHTS
from ..options import YCbCrStandard


def check_YCbCr_standard(standard: YCbCrStandard) -> tuple[float, float]:
    """### Returns the luma weights (Kr, Kb) of a Y'CbCr standard from `YCBCR_WEIGHTS`

    ### Args:
        `standard` (YCbCrStandard): The standard

    ### Raises:
        TypeError: If the standard isn't a YCbCrStandard member
    """
    if not isinstance(standard, YCbCrStandard):
        raise TypeError(f"Standard must be a YCbCrStandard member, one of: {[i.name for i in YCbCrStandard]}")
    return YCBCR_WEIGHTS[standard]


@cache
def get_YCbCr_integer_weights(standard: YCbCrStandard) -> tuple[int, int, int]:
    """### Returns the luma weights of a Y'CbCr standard as integers kr, kb over a common denominator

    The weights are read as the decimals the standards print (0.2126 = 1063/5000), not as binary floats.

    ### Args:
        `standard` (YCbCrStandard): The standard

    ### Raises:
        TypeError: If the standard isn't a YCbCrStandard member

    ### Returns:
        tuple[int, int, int]: kr, kb and the denominator, with Kr = kr / denominator and Kb = kb / denominator
    """
    Kr, Kb = (Fraction(repr(k)) for k in check_YCbCr_standard(standard))
    denom = lcm(Kr.denominator, Kb.denominator)
    return Kr.numerator * (denom // Kr.denominator), Kb.numerator * (denom // Kb.denominator), denom
