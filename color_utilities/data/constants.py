"""The constants of CIELAB, the luma weights of the Y'CbCr standards and the path of the default CMYK profile"""
from collections.abc import Mapping
from os.path import abspath, dirname, join
from types import MappingProxyType
from typing import Final

from ..options import YCbCrStandard

__all__ = ["CIE_E", "CIE_K", "YCBCR_WEIGHTS", "DEFAULT_CMYK_PROFILE"]

#= More info: http://www.brucelindbloom.com/index.html?Eqn_XYZ_to_Lab.html
#= More info: https://en.wikipedia.org/wiki/CIELAB_color_space
#= More info: http://www.russellcottrell.com/photo/matrixCalculator.htm

# CIELAB constants, CIE 015:2018, 8.2.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
# f(t) = t ** (1/3) above (24/116) ** 3, and (841/108) * t + 16/116 at or below it, which secures the
# continuity of the two segments. Older editions printed the rounded 0.008856, 903.3 and 7.787, with
# which the segments don't quite meet.

# Epsilon: the t (X/Xn, Y/Yn or Z/Zn) where the cube root segment starts.
# (24/116) ** 3 = (6/29) ** 3 = 216/24389 ~ 0.008856
CIE_E: Final[float] = 216 / 24389

# Kappa: the slope of L* against Y/Yn near black, L* = 903.3 * Y/Yn.
# 116 * 841/108 = (29/3) ** 3 = 24389/27 ~ 903.296
CIE_K: Final[float] = 24389 / 27

# Y'CbCr luma weights (Kr, Kg, Kb). They add up to 1, so Kg = 1 - Kr - Kb. It's written out because
# floats give a noisy 0.5870000000000001 for BT.601's 0.587.
#   ITU-R BT.601-7, 2.5.1: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
#   ITU-R BT.709-6, item 3.2: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
#   ITU-R BT.2020-2, Table 4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
#   ITU-R BT.470-6, Table 2, item 2.4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.470-6-199811-S!!PDF-E.pdf
#   SMPTE-240M: SMPTE ST 240 is paywalled. These are its values as listed by ITU-T H.273, Table 4 (value 7),
#       which also lists BT.470-6 System B, G with the BT.601 weights (value 5). FFmpeg uses the same.
#       https://www.itu.int/rec/T-REC-H.273
YCBCR_WEIGHTS: Final[Mapping[YCbCrStandard, tuple[float, float, float]]] = MappingProxyType({
    YCbCrStandard.BT_601:     (0.299,  0.587,  0.114),
    YCbCrStandard.BT_709:     (0.2126, 0.7152, 0.0722),
    YCbCrStandard.BT_2020:    (0.2627, 0.678,  0.0593),
    YCbCrStandard.BT_470_6:   (0.299,  0.587,  0.114),
    YCbCrStandard.SMPTE_240M: (0.212,  0.701,  0.087)
})

# The CMYK profile that the functions use when none is given: offset printing on coated paper, by Fogra's measurements
# FOGRA39. Its origin and license are in the file beside it.
DEFAULT_CMYK_PROFILE: Final[str] = join(dirname(abspath(__file__)), "profiles", "FOGRA39L_coated.icc")
