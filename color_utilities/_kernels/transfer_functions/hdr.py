"""The transfer functions of HDR video (PQ and HLG) and digital cinema (DCDM)"""
# Every kernel takes the depth, see the docstring of the package
# The results are built as lists, since a generator takes longer for 3 values
# pylint: disable=invalid-name, unused-argument, consider-using-generator
from math import log, exp, sqrt

import numpy
from numpy import ndarray, where

from ..._internal import curves
from ..._internal.arrays import ArrayValueError
from ...options import Negatives
from ...types import Triplet, TupleTriplet


def PQ(RGB: Triplet, decode: bool = False, depth: int = 10, *, negatives = Negatives.MIRROR) -> TupleTriplet:
    """Encodes to PQ (SMPTE ST 2084), or decodes from it, with linear 1.0 at 10000 cd/m^2"""
    # PQ constants: started with Barten's CSF which predicts the smallest luminance change a human eye
    # can detect (JND) from below 0.001 up to 10_000 cd/m^2 (BT.2390 section 5.2). Then use a modified
    # Naka-Rushton equation wrapped in an outer power function. c1 + c2 = 1 + c3 => c3 = c1 + c2 - 1.
    m1 = 0.1593017578125 # 2610 / 16384; Inner exponent - controls mid-tones and highlights
    m2 = 78.84375        # (2523 / 4096) * 128; Outer exponent - shapes the steepness of the curve.
    c1 = 0.8359375       # 3424 / 4096; Black offset ensuring deep shadow codes near zero.
    c2 = 18.8515625      # (2413 / 4096) * 32; Numerator weight - control the saturation/asymptote.
    c3 = 18.6875         # (2392 / 4096) * 32; Denominator weight - control the saturation/asymptote.

    if decode: # EOTF, without the 10_000 cd/m^2 scale
        # Linear values approach (c2 / c3)^m2 as they grow, so higher encoded values have no linear value
        highest = (c2 / c3) ** m2
        if isinstance(RGB[0], ndarray):
            for E in RGB:
                is_too_high = abs(E) >= highest
                if is_too_high.any():
                    index = int(is_too_high.argmax())
                    raise ArrayValueError(
                        f"PQ can't decode {E[index]}: encoded values must be below {highest}!", index)
        else:
            for E in RGB:
                if abs(E) >= highest:
                    raise ValueError(f"PQ can't decode {E}: encoded values must be below {highest}!")
        return curves.apply_curve(
            RGB, lambda E: (max(E ** (1 / m2) - c1, 0) / (c2 - c3 * E ** (1 / m2))) ** (1 / m1), negatives, False,
            array_curve=lambda E: (numpy.maximum(E ** (1 / m2) - c1, 0) / (c2 - c3 * E ** (1 / m2))) ** (1 / m1))
    # Inverse EOTF
    return curves.apply_curve(RGB, lambda Y: ((c1 + c2 * Y ** m1) / (1 + c3 * Y ** m1)) ** m2, negatives, False)


def HLG(RGB: Triplet, decode: bool = False, depth: int = 10, *, negatives = Negatives.MIRROR) -> TupleTriplet:
    """Encodes to HLG (BT.2100), or decodes from it"""
    # HLG constants: A single curve that behaves like traditional SDR gamma in the shadows/mid-tones
    # and like a logarithmic curve in the highlights with no visible seam where the two pieces meet.
    a = 0.17883277 # A free design parameter controlling the total dynamic range of the curve.
    b = 0.28466892             # 1 - 4 * a
    c = 0.5 - a * log(4 * a) # ~0.55991073

    if decode: # Inverse OETF
        return curves.apply_curve(
            RGB, lambda E: (E ** 2) / 3 if E <= 0.5 else (exp((E - c) / a) + b) / 12, negatives, False,
            array_curve=lambda E: where(E <= 0.5, (E ** 2) / 3, (numpy.exp((E - c) / a) + b) / 12))
    # OETF
    return curves.apply_curve(
        RGB, lambda E: sqrt(3 * E) if E <= 1/12 else a * log(12 * E - b) + c, negatives, False,
        array_curve=lambda E: where(E <= 1/12, numpy.sqrt(3 * E), a * numpy.log(12 * E - b) + c))


def DCDM(XYZ: Triplet, decode: bool = False, depth: int = 12) -> TupleTriplet:
    """Encodes X, Y, Z in cd/m^2 to DCDM, or decodes from it"""
    if decode:  # Decoding: EOTF
        if isinstance(XYZ[0], ndarray):
            return curves.apply_array_curve(XYZ, lambda i: 52.37 * i ** 2.6)
        try:
            return tuple([52.37 * i ** 2.6 for i in XYZ])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding: inverse EOTF
    # Arrays go the same way, since this can't overflow
    return tuple([(i / 52.37) ** (1 / 2.6) for i in XYZ])
