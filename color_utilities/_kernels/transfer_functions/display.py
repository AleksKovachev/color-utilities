"""The transfer functions of displays, SDR video and computer graphics, the power curve and the linear one"""
# Every kernel takes the depth, see the docstring of the package
# The results are built as lists, since a generator takes longer for 3 values
# pylint: disable=invalid-name, unused-argument, consider-using-generator
from typing import Final

from numpy import where

from ..._internal import curves
from ...options import Negatives
from ...types import Triplet, TupleTriplet

# sRGB transfer function constants from IEC 61966-2-1, as quoted in the ICC sRGB specification:
# https://registry.color.org/rgb-registry/files/sRGB.pdf
# Derivation and history: https://en.wikipedia.org/wiki/SRGB#Deriving_the_transfer_function

# Slope of the linear segment near black. The 1996 sRGB draft joins this segment to the power
# segment ((V + 0.055) / 1.055) ** 2.4 with matching value and slope, which gives the breakpoint
# 0.055 / (2.4 - 1) = 0.0392857 and the slope 12.9232102. The draft rounds the slope to 12.92.
SRGB_SLOPE: Final[float] = 12.92

# Decoding: encoded values at or below this use the linear segment (V / 12.92).
# With the rounded slope, the two segments cross at 0.0381548 and 0.0404482.
# IEC 61966-2-1 sets the breakpoint to 0.04045, the upper crossing rounded to 5 decimals.
SRGB_ENCODED_THRESHOLD: Final[float] = 0.04045

# Encoding: linear values at or below this use the linear segment (12.92 * L).
# It is the IEC 61966-2-1 decoding breakpoint in linear light: 0.04045 / 12.92 = 0.00313080.
SRGB_LINEAR_THRESHOLD: Final[float] = 0.0031308


def sRGB(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 8,
    *,
    pure_gamma: bool = False,
    negatives = Negatives.MIRROR) -> TupleTriplet:
    """Encodes to sRGB, or decodes from it"""
    if decode: # EOTF
        # Linear values have no standard digital range, so they stay on the 0-1 scale
        if pure_gamma:
            # Encoded V to linear L: L = V ** 2.2
            return curves.apply_curve(RGB, lambda i: i ** 2.2, negatives, False)
        return curves.apply_curve(
            RGB, lambda i: ((i + 0.055) / 1.055) ** 2.4 if i > SRGB_ENCODED_THRESHOLD else i / SRGB_SLOPE, negatives,
            array_curve=lambda i: where(i > SRGB_ENCODED_THRESHOLD, ((i + 0.055) / 1.055) ** 2.4, i / SRGB_SLOPE))
    # Inverse EOTF
    if pure_gamma:
        # Linear L to encoded V: V = L ** (1 / 2.2)
        return curves.apply_curve(RGB, lambda i: i ** (1 / 2.2), negatives, False)
    return curves.apply_curve(
        RGB, lambda i: 1.055 * (i ** (1 / 2.4)) - 0.055 if i > SRGB_LINEAR_THRESHOLD else i * SRGB_SLOPE, negatives,
        array_curve=lambda i: where(i > SRGB_LINEAR_THRESHOLD, 1.055 * (i ** (1 / 2.4)) - 0.055, i * SRGB_SLOPE))


def Rec709(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 8,
    *,
    negatives = Negatives.MIRROR,
    **kwargs) -> TupleTriplet:
    """Encodes to Rec. 709 / Rec. 601, or decodes from it. `kwargs` are the options of BT.1886."""
    if kwargs.pop("bt1886", False): # EOTF, or its inverse
        return curves.apply_BT1886(RGB, negatives, decode=decode, **kwargs)
    if decode: # Inverse OETF
        # 0.08124794403514046 = Rec709((0.018, 0.018, 0.018))[0], the encoded breakpoint
        return curves.apply_curve(
            RGB, lambda i: i / 4.5 if i < 0.08124794403514046 else ((i + 0.099) / 1.099) ** (1 / 0.45), negatives,
            array_curve=lambda i: where(i < 0.08124794403514046, i / 4.5, ((i + 0.099) / 1.099) ** (1 / 0.45)))
    # OETF
    # Full range: BT.709's narrow-range codes, D = INT[(219 * E' + 16) * 2^(n - 8)], aren't applied
    return curves.apply_curve(
        RGB, lambda i: i * 4.5 if i < 0.018 else 1.099 * i ** 0.45 - 0.099, negatives,
        array_curve=lambda i: where(i < 0.018, i * 4.5, 1.099 * i ** 0.45 - 0.099))


def Rec2020(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    *,
    negatives = Negatives.MIRROR,
    **kwargs) -> TupleTriplet:
    """Encodes to Rec. 2020 SDR, or decodes from it. `kwargs` are the options of BT.1886."""
    if kwargs.pop("bt1886", False): # EOTF, or its inverse
        return curves.apply_BT1886(RGB, negatives, decode=decode, **kwargs)

    # BT.2020-2 defines alpha and beta for 12-bit precision as follows
    beta = 0.018053968510807
    alpha = 1 + 5.5 * beta # ~1.099296826809442 # 10 * BETA ** 0.55

    if decode: # Inverse OETF
        # 0.0812428582986352 = Rec2020((beta, beta, beta))[0], the encoded breakpoint
        return curves.apply_curve(
            RGB, lambda E: E / 4.5 if E < 0.0812428582986352 else ((E + (alpha - 1)) / alpha) ** (1 / 0.45), negatives,
            array_curve=lambda E: where(E < 0.0812428582986352, E / 4.5, ((E + (alpha - 1)) / alpha) ** (1 / 0.45)))
    # OETF
    return curves.apply_curve(
        RGB, lambda E: E * 4.5 if E < beta else alpha * (E ** 0.45) - (alpha - 1), negatives,
        array_curve=lambda E: where(E < beta, E * 4.5, alpha * (E ** 0.45) - (alpha - 1)))


def SMPTE_240M(RGB: Triplet, decode: bool = False, depth: int = 8, *, negatives = Negatives.MIRROR) -> TupleTriplet:
    """Encodes to SMPTE 240M, or decodes from it"""
    if decode:  # Decoding: inverse OETF; 0.0913 = SMPTE_240M((0.0228, 0.0228, 0.0228))[0]
        return curves.apply_curve(
            RGB, lambda V: V / 4. if V < 0.0913 else ((V + 0.1115) / 1.1115) ** (1 / 0.45), negatives,
            array_curve=lambda V: where(V < 0.0913, V / 4., ((V + 0.1115) / 1.1115) ** (1 / 0.45)))

    # Encoding: OETF
    return curves.apply_curve(
        RGB, lambda L: 4. * L if L < 0.0228 else 1.1115 * (L** 0.45) - 0.1115, negatives,
        array_curve=lambda L: where(L < 0.0228, 4. * L, 1.1115 * (L** 0.45) - 0.1115))


def linear(RGB: Triplet, decode: bool = False, depth: int = 8) -> TupleTriplet:
    """Returns the values as they are, for color spaces with linear encoding"""
    return tuple(RGB)


def scRGB(RGB: Triplet, decode: bool = False, depth: int = 16) -> TupleTriplet:
    """Encodes to 16-bit scRGB, or decodes from it"""
    max_value = (2 ** depth) - 1

    # The standard's codes are 8192 x + 4096; the values here are those codes divided by 65535
    if decode:
        return tuple([i * max_value / 8192 - 0.5 for i in RGB])
    return tuple([(i + 0.5) * 8192 / max_value for i in RGB])


def gamma_function(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 8,
    *,
    gamma: int | float,
    negatives = Negatives.MIRROR) -> TupleTriplet:
    """Encodes with a pure power curve, or decodes from it"""
    if decode:  # Linearize, encoded V to linear L: L = V ** gamma
        return curves.apply_curve(RGB, lambda i: i ** gamma, negatives, False)
    # Apply gamma, linear L to encoded V: V = L ** (1 / gamma)
    return curves.apply_curve(RGB, lambda i: i ** (1 / gamma), negatives, False)
