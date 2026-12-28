"""The helpers that apply the curves of the transfer functions"""
# pylint: disable=invalid-name
from math import inf

from . import inputs
from ..constants import Negatives
from ..types import Triplet, TupleTriplet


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
        TypeError: If `negatives` isn't a Negatives member

    ### Returns:
        TupleTriplet: The values the curve gives
    """
    if not isinstance(negatives, Negatives):
        raise TypeError("negatives must be a Negatives member!")
    mirror = negatives == Negatives.MIRROR or (negatives == Negatives.LINEAR and not linear_segment)

    def apply(value: float) -> float:
        if value >= 0:
            return curve(value)
        if negatives == Negatives.CLAMP:
            return curve(0.0)
        return -curve(-value) if mirror else curve(value)

    return tuple(apply(value) for value in values)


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

    ### Raises:
        TypeError: If `LW` or `LB` isn't a number, or `negatives` isn't a Negatives member
        ValueError: If `LB` is below 0 or `LW` isn't above it

    ### Returns:
        TupleTriplet: L (decoding) or V (encoding) for each value

    ### References:
        - BT.1886, Annex 1: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1886-0-201103-I!!PDF-E.pdf
    """
    LW, LB = inputs.check_numbers((LW, LB), 2, "LW, LB")
    inputs.check_limits((LB,), ((0, inf),), ("LB",))
    if LW <= LB:
        raise ValueError(f"LW = {LW} must be above LB = {LB}!")
    gamma = 2.4
    # L = a * max(V + b, 0) ** 2.4, with a = (LW^(1/2.4) - LB^(1/2.4)) ** 2.4 and
    # b = LB^(1/2.4) / (LW^(1/2.4) - LB^(1/2.4)), so that V = 0 gives LB and V = 1 gives LW.
    # a is the user gain (legacy "contrast") and b the black level lift (legacy "brightness")
    a = (LW ** (1 / gamma) - LB ** (1 / gamma)) ** gamma
    b = LB ** (1 / gamma) / (LW ** (1 / gamma) - LB ** (1 / gamma))
    if decode:
        return apply_curve(values, lambda V: a * max(V + b, 0) ** gamma, negatives, False)
    return apply_curve(values, lambda L: (L / a) ** (1 / gamma) - b, negatives, False)
