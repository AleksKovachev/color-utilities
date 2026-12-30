"""The helpers that apply the curves of the transfer functions"""
# pylint: disable=invalid-name
from typing import Final

from ..options import Negatives
from ..types import Triplet, TupleTriplet

# The error for encoded values whose linear values are above the largest float. The curves catch the
# overflow instead of checking the values first, which would slow every conversion down.
TOO_LARGE: Final[str] = ("The encoded values are too large to decode! Floats should be on the 0-1 scale, "
                         "and only ints are code values.")


def apply_curve(values: Triplet, curve, negatives: Negatives, linear_segment: bool = True) -> TupleTriplet:
    """### Applies a transfer curve to values of any sign

    ### Args:
        `values` (Triplet): The values on the 0-1 scale, possibly outside it
        `curve` (Callable[[float], float]): The curve's formula for one value, as the standard writes it \
            for 0 and up
        `negatives` (Negatives): What values below 0 get, see `Negatives`
        `linear_segment` (bool, optional): Whether the formula has a linear segment near 0. Without one, \
            `LINEAR` mirrors. Defaults to True.

    ### Raises:
        ValueError: If a value is too large for the curve

    ### Returns:
        TupleTriplet: The values the curve gives
    """
    mirror = negatives == Negatives.MIRROR or (negatives == Negatives.LINEAR and not linear_segment)

    def apply(value: float) -> float:
        if value >= 0:
            return curve(value)
        if negatives == Negatives.CLAMP:
            return curve(0.0)
        return -curve(-value) if mirror else curve(value)

    try:
        return tuple(apply(value) for value in values)
    except OverflowError:
        raise ValueError(TOO_LARGE) from None


def apply_BT1886(
    values: Triplet, negatives: Negatives, decode: bool, LW: int | float = 1, LB: int | float = 0) -> TupleTriplet:
    """### Applies the reference display EOTF of ITU-R BT.1886 (Annex 1), or its inverse, to values of any sign

    The signal 0 gives the luminance `LB` and 1 gives `LW`.

    ### Args:
        `values` (Triplet): The normalized signal V (decoding) or the luminance L on the scale of `LW` (encoding)
        `negatives` (Negatives): What values below 0 get, see `Negatives`. The curve has no linear segment, \
            so `LINEAR` mirrors. With `LB` above 0, V = 0 gives LB, so `MIRROR` gives -LB just below 0.
        `decode` (bool): Apply the EOTF (V to L) or, if False, its inverse (L to V)
        `LW` (int | float, optional): The screen luminance for white. Defaults to 1.
        `LB` (int | float, optional): The screen luminance for black, 0 or more and below `LW`. Defaults to 0.

    ### Returns:
        TupleTriplet: L (decoding) or V (encoding) for each value

    ### References:
        - BT.1886, Annex 1: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1886-0-201103-I!!PDF-E.pdf
    """
    gamma = 2.4
    # L = a * max(V + b, 0) ** 2.4, with a = (LW^(1/2.4) - LB^(1/2.4)) ** 2.4 and
    # b = LB^(1/2.4) / (LW^(1/2.4) - LB^(1/2.4)), so that V = 0 gives LB and V = 1 gives LW.
    # a is the user gain (legacy "contrast") and b the black level lift (legacy "brightness")
    LW, LB = float(LW), float(LB)   # numpy numbers would give numpy results
    a = (LW ** (1 / gamma) - LB ** (1 / gamma)) ** gamma
    b = LB ** (1 / gamma) / (LW ** (1 / gamma) - LB ** (1 / gamma))
    if decode:
        return apply_curve(values, lambda V: a * max(V + b, 0) ** gamma, negatives, False)
    return apply_curve(values, lambda L: (L / a) ** (1 / gamma) - b, negatives, False)
