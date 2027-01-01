"""The logarithmic transfer functions of cameras and grading systems"""
# Every kernel takes the depth, see the docstring of the package
# The results are built as lists, since a generator takes longer for 3 values
# pylint: disable=invalid-name, unused-argument, consider-using-generator
from math import log, log2, log10, log1p, copysign, exp
from typing import Final

import numpy
from numpy import ndarray, where

from ..._internal import curves
from ...data.arri_logc3 import DATA_ALEXA_LOG_C_CURVE_CONVERSION
from ...types import Triplet, TupleTriplet


def BlackmagicFilmGen5(RGB: Triplet, decode: bool = False, depth: int = 12) -> TupleTriplet:
    """Encodes to Blackmagic Film Gen 5, or decodes from it"""
    A = 0.08692876065491224
    B = 0.005494072432257808
    C = 0.5300133392291939
    D = 8.283605932402494
    E = 0.09246575342465753
    LIN_CUT = 0.005

    if decode:  # Decoding: inverse OETF
        LOG_CUT = D * LIN_CUT + E
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(
                RGB, lambda i: where(i < LOG_CUT, (i - E) / D, numpy.exp((i - C) / A) - B))
        try:
            return tuple([(i - E) / D if i < LOG_CUT else exp((i - C) / A) - B for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding: OETF
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(RGB, lambda i: where(i < LIN_CUT, D * i + E, A * numpy.log(i + B) + C))
    return tuple([D * i + E if i < LIN_CUT else A * log(i + B) + C for i in RGB])


def DaVinciIntermediate(RGB: Triplet, decode: bool = False, depth: int = 10) -> TupleTriplet:
    """Encodes to DaVinci Intermediate, or decodes from it"""
    DI_A, DI_B, DI_C, DI_M, DI_LIN_CUT = 0.0075, 7.0, 0.07329248, 10.44426855, 0.00262409

    if decode:  # Decoding: inverse OETF
        DI_LOG_CUT = 0.02740668
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(
                RGB, lambda i: where(i > DI_LOG_CUT, 2 ** ((i / DI_C) - DI_B) - DI_A, i / DI_M))
        try:
            return tuple([2 ** ((i / DI_C) - DI_B) - DI_A if i > DI_LOG_CUT else i / DI_M for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding: OETF
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(
            RGB, lambda i: where(i > DI_LIN_CUT, DI_C * (numpy.log2(i + DI_A) + DI_B), i * DI_M))
    return tuple([DI_C * (log2(i + DI_A) + DI_B) if i > DI_LIN_CUT else i * DI_M for i in RGB])


def SLog(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> TupleTriplet:
    """Encodes to S-Log, or decodes from it"""
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = (2 ** depth) - 1

    if decode:  # Decoding: inverse OETF
        RGB = [((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB] if norm_range else RGB
        # 0.030001222851889303 = SLog((0, 0, 0), norm_range=False)[0], the curve value of linear 0 where
        # the two segments meet. It has to be the value without the code value scaling, which is undone above.
        check = 0.030001222851889303
        try:
            if isinstance(RGB[0], ndarray):
                RGB = curves.apply_array_curve(RGB, lambda i: where(
                    i < check, (i - check) / 5.0, 10 ** ((i - 0.616596 - 0.03) / 0.432699) - 0.037584))
            else:
                RGB = [(i - check) / 5.0 if i < check else 10 ** ((i - 0.616596 - 0.03) / 0.432699) - 0.037584
                       for i in RGB]

            return tuple([i * 0.9 for i in RGB]) if reflection else tuple(RGB)
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    RGB = [i / 0.9 for i in RGB] if reflection else RGB
    # Encoding: OETF
    if isinstance(RGB[0], ndarray):
        RGB = curves.apply_array_curve(RGB, lambda i: where(
            i < 0, i * 5 + 0.030001222851889303, (0.432699 * numpy.log10(i + 0.037584) + 0.616596) + 0.03))
    else:
        RGB = [i * 5 + 0.030001222851889303 if i < 0 else ((0.432699 * log10(i + 0.037584) + 0.616596) + 0.03)
               for i in RGB]

    return tuple([((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB]) if norm_range else tuple(RGB)


def SLog2(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> TupleTriplet:
    """Encodes to S-Log2, or decodes from it"""
    if decode:  # Decoding: inverse OETF
        RGB = SLog(RGB, reflection=reflection, decode=True, depth=depth, norm_range=norm_range)
        return tuple([219 * i / 155 for i in RGB])

    # Encoding: OETF
    return SLog([i * 155 / 219 for i in RGB], reflection=reflection, depth=depth, norm_range=norm_range)


def SLog3(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> TupleTriplet:
    """Encodes to S-Log3, or decodes from it"""
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = (2 ** depth) - 1

    if decode:  # Decoding: inverse OETF
        RGB = RGB if norm_range else [((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB]
        try:
            if isinstance(RGB[0], ndarray):
                RGB = curves.apply_array_curve(RGB, lambda i: where(
                    i < 171.2102946929 / 1023, (i * 1023 - 95) * 0.01125000 / (171.2102946929 - 95),
                    (10 ** ((i * 1023 - 420) / 261.5)) * (0.18 + 0.01) - 0.01))
            else:
                RGB = [(i * 1023 - 95) * 0.01125000 / (171.2102946929 - 95) if i < 171.2102946929 / 1023
                        else ((10 ** ((i * 1023 - 420) / 261.5)) * (0.18 + 0.01) - 0.01) for i in RGB]

            return tuple(RGB) if reflection else tuple([i / 0.9 for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    RGB = RGB if reflection else [i * 0.9 for i in RGB]

    # Encoding: OETF
    if isinstance(RGB[0], ndarray):
        RGB = curves.apply_array_curve(RGB, lambda i: where(
            i < 0.01125, (i * (171.2102946929 - 95) / 0.01125 + 95) / 1023,
            (420 + numpy.log10((i + 0.01) / (0.18 + 0.01)) * 261.5) / 1023))
    else:
        RGB = [(i * (171.2102946929 - 95) / 0.01125 + 95) / 1023 if i < 0.01125 else
                (420 + log10((i + 0.01) / (0.18 + 0.01)) * 261.5) / 1023 for i in RGB]

    return tuple(RGB) if norm_range else tuple([((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB])


def VLog(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> TupleTriplet:
    """Encodes to V-Log, or decodes from it"""
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = (2 ** depth) - 1

    b, c, d = 0.00873, 0.241514, 0.598206

    if decode:  # Decoding: inverse OETF
        RGB = RGB if norm_range else [((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB]
        try:
            if isinstance(RGB[0], ndarray):
                RGB = curves.apply_array_curve(
                    RGB, lambda i: where(i < 0.181, (i - 0.125) / 5.6, 10 ** ((i - d) / c) - b))
            else:
                RGB = [(i - 0.125) / 5.6 if i < 0.181 else 10 ** ((i - d) / c) - b for i in RGB]

            return tuple(RGB) if reflection else tuple([i / 0.9 for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    RGB = RGB if reflection else [i * 0.9 for i in RGB]

    # Encoding: OETF
    if isinstance(RGB[0], ndarray):
        RGB = curves.apply_array_curve(
            RGB, lambda i: where(i < 0.01, 5.6 * i + 0.125, c * numpy.log10(i + b) + d))
    else:
        RGB = [5.6 * i + 0.125 if i < 0.01 else c * log10(i + b) + d for i in RGB]

    return tuple(RGB) if norm_range else tuple([((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB])


def FLog(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> TupleTriplet:
    """Encodes to F-Log, or decodes from it"""
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = (2 ** depth) - 1

    a, b, c, d, _e, f = 0.555556, 0.009468, 0.344676, 0.790453, 8.735631, 0.092864

    if decode:  # Decoding: inverse OETF
        RGB = RGB if norm_range else [((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB]
        try:
            if isinstance(RGB[0], ndarray):
                RGB = curves.apply_array_curve(RGB, lambda i: where(
                    i < 0.100537775223865, (i - f) / _e, (10 ** ((i - d) / c)) / a - b / a))
            else:
                RGB = [(i - f) / _e if i < 0.100537775223865 else (10 ** ((i - d) / c)) / a - b / a for i in RGB]

            return tuple(RGB) if reflection else tuple([i / 0.9 for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    RGB = RGB if reflection else [i * 0.9 for i in RGB]

    # Encoding: OETF
    if isinstance(RGB[0], ndarray):
        RGB = curves.apply_array_curve(
            RGB, lambda i: where(i < 0.00089, _e * i + f, c * numpy.log10(a * i + b) + d))
    else:
        RGB = [_e * i + f if i < 0.00089 else c * log10(a * i + b) + d for i in RGB]
    return tuple(RGB) if norm_range else tuple([((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB])


def NLog(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> TupleTriplet:
    """Encodes to N-Log, or decodes from it"""
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = (2 ** depth) - 1

    a, b, c, d = 650 / 1023, 0.0075, 150 / 1023, 619 / 1023

    if decode:  # Decoding: inverse OETF
        RGB = RGB if norm_range else [((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB]
        try:
            if isinstance(RGB[0], ndarray):
                RGB = curves.apply_array_curve(
                    RGB, lambda i: where(i < 452 / 1023, (i / a) ** 3 - b, numpy.exp((i - d) / c)))
            else:
                RGB = [(i / a) ** 3 - b if i < 452 / 1023 else exp((i - d) / c) for i in RGB]

            return tuple(RGB) if reflection else tuple([i / 0.9 for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    RGB = RGB if reflection else [i * 0.9 for i in RGB]
    # Encoding: OETF. The cube root keeps the sign, since ** gives a complex number for a negative base
    if isinstance(RGB[0], ndarray):
        RGB = curves.apply_array_curve(RGB, lambda i: where(
            i < 0.328, a * numpy.copysign(abs(i + b) ** (1/3), i + b), c * numpy.log(i) + d))
    else:
        RGB = [a * copysign(abs(i + b) ** (1/3), i + b) if i < 0.328 else c * log(i) + d for i in RGB]
    return tuple(RGB) if norm_range else tuple([((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB])


def DJI_DLog(RGB: Triplet, decode: bool = False, depth: int = 10) -> TupleTriplet:
    """Encodes to DJI D-Log, or decodes from it"""
    slope, offset, cut = 0.256663, 0.584555, 0.0078
    if decode:  # Linearize / Decoding
        # The white paper rounds the inverse to 10 ** (3.89616 y - 2.27752), with the breakpoint 0.14.
        # These are computed from the encoding instead, so that decoding is its exact inverse.
        encoded_cut = log10(cut * 0.9892 + 0.0108) * slope + offset
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(RGB, lambda i: where(
                i > encoded_cut, (10 ** ((i - offset) / slope) - 0.0108) / 0.9892, (i - 0.0929) / 6.025))
        try:
            return tuple([(10 ** ((i - offset) / slope) - 0.0108) / 0.9892 if i > encoded_cut else (i - 0.0929) / 6.025
                          for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None
    # Encoding
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(RGB, lambda i: where(
            i > cut, numpy.log10(i * 0.9892 + 0.0108) * slope + offset, 6.025 * i + 0.0929))
    return tuple([log10(i * 0.9892 + 0.0108) * slope + offset if i > cut else 6.025 * i + 0.0929 for i in RGB])


def FilmLight_TLog(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    *,
    w: int = 128,
    g: int = 16,
    o: float = 0.075) -> TupleTriplet:
    """Encodes to FilmLight T-Log, or decodes from it"""
    b = 1 / (0.7107 + 1.2359 * log(w * g))
    gs = g / (1 - o)
    C = b / gs                              # A, B, C are constants calculated from
    a = 1 - b * log(w + C)                  # w = x value for y = 1.0
    s = (1 - o) / (1 - (a + b * log(C)))    # g = The gradient at x = 0
    A = 1 + (a - 1) * s                     # o = y value for x = 0.0
    B = b * s
    G = gs * s

    if decode:  # Linearize / Decoding
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(
                RGB, lambda i: where(i < o, (i - o) / G, numpy.exp((i - A) / B) - C))
        try:
            return tuple([(i - o) / G if i < o else exp((i - A) / B) - C for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(RGB, lambda i: where(i < 0, G * i + o, numpy.log(i + C) * B + A))
    return tuple([G * i + o if i < 0 else log(i + C) * B + A for i in RGB])


def ARRI_LogC3(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    *,
    firmware: int = 3,
    linear: bool = True,
    EI: int = 800) -> TupleTriplet:
    """Encodes to ARRI LogC3, or decodes from it"""
    method = "Linear Scene Exposure Factor" if linear else "Normalised Sensor Signal"
    cut, a, b, c, d, _e, f, _ = DATA_ALEXA_LOG_C_CURVE_CONVERSION[firmware][method][EI]

    if decode:  # Decoding: inverse OETF
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(RGB, lambda i: where(
                i > _e * cut + f, (10 ** ((i - d) / c) - b) / a, (i - f) / _e))
        try:
            return tuple([(10 ** ((i - d) / c) - b) / a if i > _e * cut + f else (i - f) / _e for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding: OETF
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(
            RGB, lambda i: where(i > cut, c * numpy.log10(a * i + b) + d, _e * i + f))
    return tuple([c * log10(a * i + b) + d if i > cut else _e * i + f for i in RGB])


def ARRI_LogC4(RGB: Triplet, decode: bool = False, depth: int = 12) -> TupleTriplet:
    """Encodes to ARRI LogC4, or decodes from it"""
    a = (2**18 - 16) / 117.45
    b = (1023 - 95) / 1023
    c = 95 / 1023
    s = (7 * log(2) * 2 ** (7 - 14 * c / b)) / (a * b)
    t = (2 ** (14 * (-c / b) + 6) - 64) / a

    if decode:  # Decoding: inverse OETF
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(RGB, lambda i: where(
                i < 0, i * s + t, (2 ** (14 * ((i - c) / b) + 6) - 64) / a))
        try:
            return tuple([i * s + t if i < 0 else (2 ** (14 * ((i - c) / b) + 6) - 64) / a for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding: OETF
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(RGB, lambda i: where(
            i < t, (i - t) / s, (numpy.log2(a * i + 64) - 6) / 14 * b + c))
    return tuple([(i - t) / s if i < t else (log2(a * i + 64) - 6) / 14 * b + c for i in RGB])


# RED log black offsets: the linear value of black, which makes linear 0 encode to the black code value.
# REDlog (1023 + 511 * log10): black is code 0 of 1023.
# REDlogFilm (Cineon, 685 + 300 * log10): black is code 95 of 1023.
# Reference: https://github.com/imageworks/OpenColorIO-Configs/blob/master/nuke-default/make.py
REDLOG_BLACK_OFFSET: Final[float] = 10 ** ((0 - 1023) / 511)
REDLOGFILM_BLACK_OFFSET: Final[float] = 10 ** ((95 - 685) / 300)


def REDlog(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    *,
    black_offset: float = REDLOG_BLACK_OFFSET) -> TupleTriplet:
    """Encodes to REDlog, or decodes from it"""
    # The code of linear 0 and the curve's slope there, for the straight line below 0. The published
    # formula only reaches linear -black_offset / (1 - black_offset), where log10 gets 0.
    black = (1023 + 511 * log10(black_offset)) / 1023
    gradient = 511 * (1 - black_offset) / (1023 * log(10) * black_offset)

    if decode:  # Decoding: inverse OETF
        # Encoded V to linear L: L = (10 ** ((1023 * V - 1023) / 511) - black_offset) / (1 - black_offset)
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(RGB, lambda i: where(
                i >= black, ((10 ** ((1023 * i - 1023) / 511)) - black_offset) / (1 - black_offset),
                (i - black) / gradient))
        try:
            return tuple([((10 ** ((1023 * i - 1023) / 511)) - black_offset) / (1 - black_offset) if i >= black
                          else (i - black) / gradient for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding: OETF. Linear L to encoded V: V = (1023 + 511 * log10(L * (1 - black_offset) + black_offset)) / 1023
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(RGB, lambda i: where(
            i >= 0, (1023 + 511 * numpy.log10(i * (1 - black_offset) + black_offset)) / 1023,
            black + gradient * i))
    return tuple([(1023 + 511 * log10(i * (1 - black_offset) + black_offset)) / 1023 if i >= 0 else black + gradient * i
                  for i in RGB])


def REDlogFilm(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    *,
    black_offset: float = REDLOGFILM_BLACK_OFFSET) -> TupleTriplet:
    """Encodes to REDlogFilm, or decodes from it"""
    # The code of linear 0 and the curve's slope there, for the straight line below 0. The published formula
    # only reaches linear -black_offset / (1 - black_offset), where log10 gets 0.
    black = (685 + 300 * log10(black_offset)) / 1023
    gradient = 300 * (1 - black_offset) / (1023 * log(10) * black_offset)

    if decode:  # Decoding: inverse OETF
        # Encoded V to linear L: L = (10 ** ((1023 * V - 685) / 300) - black_offset) / (1 - black_offset)
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(RGB, lambda i: where(
                i >= black, (10 ** ((1023 * i - 685) / 300) - black_offset) / (1 - black_offset),
                (i - black) / gradient))
        try:
            return tuple([(10 ** ((1023 * i - 685) / 300) - black_offset) / (1 - black_offset) if i >= black
                          else (i - black) / gradient for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding: OETF. Linear L to encoded V: V = (685 + 300 * log10(L * (1 - black_offset) + black_offset)) / 1023
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(RGB, lambda i: where(
            i >= 0, (685 + 300 * numpy.log10(i * (1 - black_offset) + black_offset)) / 1023,
            black + gradient * i))
    return tuple([(685 + 300 * log10(i * (1 - black_offset) + black_offset)) / 1023 if i >= 0 else black + gradient * i
                  for i in RGB])


def Log3G10(RGB: Triplet, decode: bool = False, depth: int = 10, *, method: int = 3) -> TupleTriplet:
    """Encodes to RED Log3G10, or decodes from it"""
    if isinstance(RGB[0], ndarray):
        return _apply_Log3G10(RGB, decode, method)
    if decode:  # Decoding: inverse OETF
        try:
            if method == 1:  # Used in REDCINE-X PRO Beta 42 and Resolve 12.5.2.
                return tuple([copysign(1, i) * (10.0 ** (abs(i) / 0.222497) - 1) / 169.379333 for i in RGB])
            if method == 2:  # The current curve in REDCINE-X PRO
                return tuple([(copysign(1, i) * (10.0 ** (abs(i) / 0.224282) - 1) / 155.975327) - 0.01 for i in RGB])
            # Version 3: the curve described in the RedLog3G10 whitepaper.
            a, b, c, g = 0.224282, 155.975327, 0.01, 15.1927
            return tuple([(i / g) - c if i < 0.0 else copysign(1, i) * (10 ** (abs(i) / a) - 1.0) / b - c for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding: OETF
    if method == 1:  # Used in REDCINE-X PRO Beta 42 and Resolve 12.5.2.
        return tuple([copysign(1, i) * 0.222497 * log10((abs(i) * 169.379333) + 1) for i in RGB])
    if method == 2:  # The current curve in REDCINE-X PRO
        return tuple([(copysign(1, i + 0.01) * 0.224282 * log10((abs(i + 0.01) * 155.975327) + 1)) for i in RGB])
    # Version 3: the curve described in the RedLog3G10 whitepaper.
    a, b, c, g = 0.224282, 155.975327, 0.01, 15.1927
    return tuple([(i + c) * g if i + c < 0.0 else copysign(1, i + c) * a * log10((abs(i + c) * b) + 1.0) for i in RGB])


def _apply_Log3G10(RGB: tuple[ndarray, ...], decode: bool, method: int) -> tuple[ndarray, ...]:
    """Encodes many colors to RED Log3G10, or decodes them from it, as `Log3G10` does"""
    if method == 1:
        if decode:
            return curves.apply_array_curve(
                RGB, lambda i: numpy.copysign(1, i) * (10.0 ** (abs(i) / 0.222497) - 1) / 169.379333)
        return curves.apply_array_curve(
            RGB, lambda i: numpy.copysign(1, i) * 0.222497 * numpy.log10((abs(i) * 169.379333) + 1))
    if method == 2:
        if decode:
            return curves.apply_array_curve(
                RGB, lambda i: (numpy.copysign(1, i) * (10.0 ** (abs(i) / 0.224282) - 1) / 155.975327) - 0.01)
        return curves.apply_array_curve(
            RGB, lambda i: numpy.copysign(1, i + 0.01) * 0.224282 * numpy.log10((abs(i + 0.01) * 155.975327) + 1))
    a, b, c, g = 0.224282, 155.975327, 0.01, 15.1927
    if decode:
        return curves.apply_array_curve(RGB, lambda i: where(
            i < 0.0, (i / g) - c, numpy.copysign(1, i) * (10 ** (abs(i) / a) - 1.0) / b - c))
    return curves.apply_array_curve(RGB, lambda i: where(
        i + c < 0.0, (i + c) * g, numpy.copysign(1, i + c) * a * numpy.log10((abs(i + c) * b) + 1.0)))


def Log3G12(RGB: Triplet, decode: bool = False, depth: int = 10) -> TupleTriplet:
    """Encodes to RED Log3G12, or decodes from it"""
    if decode:  # Decoding: inverse OETF
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(
                RGB, lambda i: numpy.copysign(1, i) * (10.0 ** (abs(i) / 0.184904) - 1) / 347.189667)
        try:
            return tuple([copysign(1, i) * (10.0 ** (abs(i) / 0.184904) - 1) / 347.189667 for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None

    # Encoding: OETF
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(
            RGB, lambda i: numpy.copysign(1, i) * 0.184904 * numpy.log10((abs(i) * 347.189667) + 1))
    return tuple([copysign(1, i) * 0.184904 * log10((abs(i) * 347.189667) + 1) for i in RGB])


def Protune(RGB: Triplet, decode: bool = False, depth: int = 10) -> TupleTriplet:
    """Encodes to GoPro Protune, or decodes from it"""
    # Linear 0 encodes to 0, and the curve's slope there, 112 / ln(113), gives the straight line below 0
    gradient = 112 / log(113)

    if decode:  # Decoding: inverse OETF, encoded V to linear L: L = (113 ** V - 1) / 112
        if isinstance(RGB[0], ndarray):
            return curves.apply_array_curve(
                RGB, lambda i: where(i >= 0, (113**i - 1) / 112, i / gradient))
        try:
            return tuple([(113**i - 1) / 112 if i >= 0 else i / gradient for i in RGB])
        except OverflowError:
            raise ValueError(curves.TOO_LARGE) from None
    # Encoding: OETF, linear L to encoded V: V = ln(1 + 112 * L) / ln(113)
    if isinstance(RGB[0], ndarray):
        return curves.apply_array_curve(
            RGB, lambda i: where(i >= 0, numpy.log1p(i * 112) / log(113), i * gradient))
    return tuple([log1p(i * 112) / log(113) if i >= 0 else i * gradient for i in RGB])
