"""The logarithmic transfer functions of ACES: ACEScc, ACEScct and ACESproxy"""
# Every kernel takes the depth, see the docstring of the package
# The results are built as lists, since a generator takes longer for 3 values
# pylint: disable=invalid-name, unused-argument, consider-using-generator
from math import log2

import numpy
from numpy import ndarray, where

from ..._internal import curves
from ...types import Triplet, TupleTriplet


def ACEScc(RGB: Triplet, decode: bool = False, depth: int = 10) -> TupleTriplet:
    """Encodes to ACEScc, or decodes from it"""
    if decode:  # Decoding: log to linear
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(RGB, lambda i: where(
                i >= (log2(65504) + 9.72) / 17.52, 65504.0,
                where(i >= (9.72 - 15) / 17.52, 2 ** (i * 17.52 - 9.72),
                      (2 ** (i * 17.52 - 9.72) - 2** - 16) * 2)))
        return tuple([65504.0 if i >= (log2(65504) + 9.72) / 17.52 else
                      2 ** (i * 17.52 - 9.72) if i >= (9.72 - 15) / 17.52 else
                      (2 ** (i * 17.52 - 9.72) - 2** - 16) * 2 for i in RGB])

    # Encoding: linear to log
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(RGB, lambda i: (numpy.log2(
            where(i < 2** - 15, 2** - 16 + numpy.maximum(i, 0) * 0.5, i)) + 9.72) / 17.52)
    res = [(log2(2** - 16) + 9.72) / 17.52 if i < 0 else (log2(2** - 16 + i * 0.5) + 9.72) / 17.52 for i in RGB]
    return tuple([res[i] if k < 2** - 15 else (log2(k) + 9.72) / 17.52 for i, k in enumerate(RGB)])


def ACEScct(RGB: Triplet, decode: bool = False, depth: int = 10) -> TupleTriplet:
    """Encodes to ACEScct, or decodes from it"""
    A = 10.5402377416545
    B = 0.0729055341958355

    if decode:  # Decoding: log to linear
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(
                RGB, lambda i: where(i > 0.155251141552511, 2 ** (i * 17.52 - 9.72), (i - B) / A))
        try:
            return tuple([2 ** (i * 17.52 - 9.72) if i > 0.155251141552511 else (i - B) / A for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding: linear to log
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(
            RGB, lambda i: where(i > 0.0078125, (numpy.log2(i) + 9.72) / 17.52, A * i + B))
    return tuple([(log2(i) + 9.72) / 17.52 if i > 0.0078125 else A * i + B for i in RGB])


def ACESproxy(RGB: Triplet, decode: bool = False, depth: int = 10) -> TupleTriplet:
    """Encodes to ACESproxy, or decodes from it"""
    max_value = (2 ** depth) - 1
    multiplier = 1 if depth == 10 else 4
    CV_min = 64 * multiplier
    CV_max = 940 * multiplier
    steps_per_stop = 50 * multiplier
    mid_CV_offset = 425 * multiplier

    if decode:  # Decoding: log to linear
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(
                RGB, lambda i: 2 ** ((i * max_value - mid_CV_offset) / steps_per_stop - 2.5))
        RGB = [i * max_value for i in RGB]
        try:
            return tuple([2 ** ((i - mid_CV_offset) / steps_per_stop - 2.5) for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding: linear to log
    # ACESproxy is an integer encoding, so the code values are rounded like in the reference CTL
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(RGB, lambda i: where(i > 2** -9.72, numpy.clip(numpy.rint(
            (numpy.log2(i) + 2.5) * steps_per_stop + mid_CV_offset), CV_min, CV_max), CV_min) / max_value)
    res = [max(CV_min, min(CV_max, round((log2(i) + 2.5) * steps_per_stop + mid_CV_offset))) if i > 2** -9.72 else CV_min
        for i in RGB]
    return tuple([i / max_value for i in res])
