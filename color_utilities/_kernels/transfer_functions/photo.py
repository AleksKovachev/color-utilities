"""The transfer functions of photography and printing: ROMM, RIMM, ERIMM and ECI"""
# Every kernel takes the depth, see the docstring of the package
# The results are built as lists, since a generator takes longer for 3 values
# pylint: disable=invalid-name, unused-argument, consider-using-generator
from math import log, exp, e
from typing import Final

import numpy
from numpy import ndarray, where

from ..._internal import curves, inputs
from ...data.constants import CIE_E, CIE_K
from ...options import Negatives
from ...types import Triplet, TupleTriplet

# ROMM RGB encoding: linear values below this use the linear segment (16 * L).
# The ROMM RGB specification (ISO 22028-2:2013) gives 0.001953, which is 1/512.
ROMM_LINEAR_THRESHOLD: Final[float] = 1 / 512  # KODAK_E


def ROMM(RGB: Triplet, decode: bool = False, depth: int = 8, *, negatives = Negatives.MIRROR) -> TupleTriplet:
    """Encodes to ROMM (ProPhoto), or decodes from it"""
    if decode:  # Linearize / Decoding CCTF
        return curves.apply_curve(
            RGB, lambda i: i / 16 if i < 16 * ROMM_LINEAR_THRESHOLD else i ** 1.8, negatives,
            array_curve=lambda i: where(i < 16 * ROMM_LINEAR_THRESHOLD, i / 16, i ** 1.8))
    # Encoding CCTF
    return curves.apply_curve(
        RGB, lambda i: i * 16 if i < ROMM_LINEAR_THRESHOLD else i ** (1/1.8), negatives,
        array_curve=lambda i: where(i < ROMM_LINEAR_THRESHOLD, i * 16, i ** (1/1.8)))


def ECI(RGB: Triplet, decode: bool = False, depth: int = 8, *, negatives = Negatives.MIRROR) -> TupleTriplet:
    """Encodes to eciRGB v2, or decodes from it"""
    if decode:  # Linearize / Decoding CCTF
        def decode_value(i: float) -> float:
            YYN = (i*100 + 16) / 116
            return YYN**3 if YYN > 24 / 116 else (YYN - 16 / 116) * (108 / 841)

        def decode_array(i: ndarray) -> ndarray:
            YYN = (i*100 + 16) / 116
            return where(YYN > 24 / 116, YYN**3, (YYN - 16 / 116) * (108 / 841))
        return curves.apply_curve(RGB, decode_value, negatives, array_curve=decode_array)

    # Encoding CCTF
    return curves.apply_curve(
        RGB, lambda i: (116 * i** (1/3) - 16) / 100 if i > CIE_E else (i * CIE_K) / 100, negatives,
        array_curve=lambda i: where(i > CIE_E, (116 * i** (1/3) - 16) / 100, (i * CIE_K) / 100))


def RIMM(RGB: Triplet, decode: bool = False, depth: int = 8, *, exposure: int = 2) -> TupleTriplet:
    """Encodes to RIMM, or decodes from it"""
    clip = 1.099 * exposure ** 0.45 - 0.099
    if decode:  # Linearize / Decoding CCTF
        # Encoded values must be in range 0-1, linear values can go up to `exposure`. The conversions don't
        # know this limit, so it's checked here.
        is_array = isinstance(RGB[0], ndarray)
        check_limits = inputs.check_array_limits if is_array else inputs.check_limits
        check_limits(RGB, ((0, 1),) * 3, ("R", "G", "B"))
        # 0.08124794403514046 / clip = RIMM((0.018, 0.018, 0.018))[0], the encoded breakpoint
        check = 0.08124794403514046 / clip
        if is_array:
            return curves.apply_array_curve(
                RGB, lambda i: where(i < check, i * clip / 4.5, ((i * clip + 0.099) / 1.099) ** (1 / 0.45)))
        return tuple([i * clip / 4.5 if i < check else ((i * clip + 0.099) / 1.099) ** (1 / 0.45) for i in RGB])
    # Encoding CCTF. Linear values are clipped to range 0-exposure, which encodes to 0-1
    if isinstance(RGB[0], ndarray):
        RGB = [numpy.clip(i, 0., exposure) for i in RGB]
        return curves.apply_array_curve(
            RGB, lambda i: where(i < 0.018, (i * 4.5) / clip, (1.099 * i ** 0.45 - 0.099) / clip))
    RGB = [max(0., min(i, exposure)) for i in RGB]
    return tuple([(i * 4.5) / clip if i < 0.018 else (1.099 * i ** 0.45 - 0.099) / clip for i in RGB])


def ERIMM(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 8,
    *,
    exp_min: float = 0.001,
    exp_max: float = 316.2) -> TupleTriplet:
    """Encodes to ERIMM, or decodes from it"""
    clip = exp_max
    euler_min = e * exp_min
    lg = log(euler_min)
    exp_min = log(exp_min)
    exp_max = log(exp_max)

    if decode:  # Decoding CCTF
        check = (lg - exp_min) / (exp_max - exp_min)
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(RGB, lambda i: where(
                i > check, numpy.exp(i * (exp_max - exp_min) + exp_min),
                ((exp_max - exp_min) / (lg - exp_min)) * (i * euler_min)))
        try:
            return tuple([exp(i * (exp_max - exp_min) + exp_min) if i > check else
                          ((exp_max - exp_min) / (lg - exp_min)) * (i * euler_min) for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding CCTF. Linear values are clipped to range 0-exp_max, which encodes to 0-1
    if isinstance(RGB[0], ndarray):
        RGB = [numpy.clip(i, 0., clip) for i in RGB]
        return curves.apply_array_curve(RGB, lambda i: where(
            i > euler_min, (numpy.log(i) - exp_min) / (exp_max - exp_min),
            ((lg - exp_min) / (exp_max - exp_min)) * i / euler_min))
    RGB = [max(0., min(i, clip)) for i in RGB]
    # ROMM RGB's encoding, not ERIMM's (see `ROMM`)
    # RGB = [16 * i if i < 0.001953 else i ** (1/1.8) for i in RGB]
    return tuple([(log(i) - exp_min) / (exp_max - exp_min) if i > euler_min else
                  ((lg - exp_min) / (exp_max - exp_min)) * i / euler_min for i in RGB])
