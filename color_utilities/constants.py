"""Constants used throughout the library"""

from enum import Enum
from typing import Final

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

# ROMM RGB encoding: linear values below this use the linear segment (16 * L).
# The ROMM RGB specification (ISO 22028-2:2013) gives 0.001953, which is 1/512.
KODAK_E: Final[float] = 1 / 512

# Y'CbCr luma weights (Kr, Kb); Kg = 1 - Kr - Kb
#   ITU-R BT.601-7, 2.5.1: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
#   ITU-R BT.709-6, item 3.2: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
#   ITU-R BT.2020-2, Table 4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
#   ITU-R BT.470-6, Table 2, item 2.4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.470-6-199811-S!!PDF-E.pdf
#   SMPTE-240M: SMPTE ST 240 is paywalled. These are its values as listed by ITU-T H.273, Table 4 (value 7),
#       which also lists BT.470-6 System B, G with the BT.601 weights (value 5). FFmpeg uses the same.
#       https://www.itu.int/rec/T-REC-H.273
YCBCR_WEIGHTS: Final[dict[str, tuple[float, float]]] = {
    "ITU-R BT.601": (0.299, 0.114),
    "ITU-R BT.709": (0.2126, 0.0722),
    "ITU-R BT.2020": (0.2627, 0.0593),
    "ITU BT.470-6": (0.299, 0.114),
    "SMPTE-240M": (0.212, 0.087)
}


class Adaptation(Enum):
    """Chromatic adaptation transforms (CATs) for converting XYZ values between illuminants

    The matrices are in `xyz.ADAPTATION_MATRICES`. `BRADFORD` (the default) is the one the ICC recommends.
    """
    XYZ_SCALING = 0
    BRADFORD = 1
    VON_KRIES = 2
    FAIRCHILD = 3
    CAT02 = 4
    SHARP = 5
    CMCCAT2000 = 6
    CAT02_BRILL2008 = 7
    CAT16 = 8
    BIANCO2010 = 9
    PC_BIANCO2010 = 10
    HUNT_POINTER_ESTEVEZ = 11


class BrightnessChange(Enum):
    """Whether a function makes a color darker or brighter"""
    DARKEN = 0
    BRIGHTEN = 1


class BrightnessMethod(Enum):
    """Methods for measuring how bright a color is, used by `color_utils.get_color_brightness`

    * `HSV_VALUE`         : the largest of R, G and B (V in HSV)
    * `HSI_INTENSITY`     : the average of R, G and B (I in HSI)
    * `HSL_LIGHTNESS`     : the average of the smallest and the largest of R, G and B (L in HSL)
    * `HSP_BRIGHTNESS`    : perceived brightness (P in HSP), with the ITU-R BT.601 weights
    * `HSP_BRIGHTNESS_OLD`: perceived brightness with the first HSP weights (0.241, 0.691, 0.068)
    * `EUCLIDEAN_NORM`    : the length of the (R, G, B) vector, scaled so white is 1
    * `GEOMETRIC_MEAN`    : the cube root of R * G * B
    * `LUMA_BT709`        : luma with the ITU-R BT.709 weights (HDTV; sRGB has the same primaries)
    * `LUMA_SMPTE_240M`   : luma with the SMPTE 240M weights
    * `LUMA_BT2020`       : luma with the ITU-R BT.2020 weights (UHDTV, HDR)
    * `RELATIVE_LUMINANCE`: relative luminance (Y) of the decoded (linear) sRGB values
    * `CIE_LIGHTNESS`     : CIE L*, the perceived lightness of L*a*b*
    * `PDF_GRAY`          : DeviceRGB to DeviceGray in PDF and PostScript (0.3 R + 0.59 G + 0.11 B)
    """
    HSV_VALUE = 1
    HSI_INTENSITY = 2
    HSL_LIGHTNESS = 3
    HSP_BRIGHTNESS = 4
    HSP_BRIGHTNESS_OLD = 5
    EUCLIDEAN_NORM = 6
    GEOMETRIC_MEAN = 7
    LUMA_BT709 = 8
    LUMA_SMPTE_240M = 9
    LUMA_BT2020 = 10
    RELATIVE_LUMINANCE = 11
    CIE_LIGHTNESS = 12
    PDF_GRAY = 13


class CMYKFormula(Enum):
    """Formulas for converting between RGB and CMYK without an ICC profile. Both start from
    K = 1 - max(R, G, B), so K is the same; they differ in C, M and Y.

    * `MULTIPLICATIVE`: C = (1 - R - K) / (1 - K), back with R = (1 - C)(1 - K). C, M and Y are relative to
        the part of the color that isn't black, so dark colors keep their full hue in them.
    * `POSTSCRIPT`: C = (1 - R) - K, back with R = 1 - min(1, C + K). C, M and Y are the ink left after black
        replaces the grey part (black generation and undercolor removal both equal to K). PDF uses the same
        formulas. The black generation and undercolor removal functions are device settings; returning K
        unchanged is one of the choices both documents allow.
        - Adobe PostScript Language Reference, 3rd edition, 7.2.3 and 7.2.4:
            https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        - ISO 32000-1:2008 (PDF 1.7), 10.3.4 and 10.3.5:
            https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
    """
    MULTIPLICATIVE = 0
    POSTSCRIPT = 1


class ColorModel(Enum):
    """Color models a function can work in. Each function lists the ones it supports.

    * `RGB`: red, green and blue
    * `HSL`: hue, saturation and lightness
    * `HSV`: hue, saturation and value
    * `HSP`: hue, saturation and perceived brightness
    * `HSI`: hue, saturation and intensity
    """
    RGB = 0
    HSL = 1
    HSV = 2
    HSP = 3
    HSI = 4


class MixSpace(Enum):
    """Color spaces for averaging or mixing sRGB colors. Each gives different results, CSS Color 4, 13.3:
        https://www.w3.org/TR/css-color-4/#interpolation-space

    * `SRGB`       : the gamma-encoded sRGB values as they are. CSS keeps it for compatibility, even
                     though it gives "overly dark or greyish mixes".
    * `SRGB_LINEAR`: linear-light sRGB, which mixes colors as colored lights physically mix
    * `LAB`        : CIE L*a*b* with the CSS D50 white, as in CSS, for mixes that look evenly spaced
    """
    SRGB = 0
    SRGB_LINEAR = 1
    LAB = 2


class RGBOut(Enum):
    """Defines the output type of a given function

    * `hex` returns a hex string color in the form of `decade`
    * `hexp` returns a hex string color in the form of `#facade`
    * `normalized` returns a tuple(R, G, B) where the values are floats in range 0-1
    * `round` returns a tuple(R, G, B) where the values are integers in range 0-255
    * `direct` returns a tuple(R, G, B) where the values are floats in range 0-255
    """
    HEX = 0
    HEXP = 1
    ROUND = 2
    NORMALIZED = 3
    DIRECT = 4


class HueOut(Enum):
    """Defines the output type of a given function

    * `round` returns a tuple(R, G, B) where the values are integers in range 0-100
    * `normalized` returns a tuple(R, G, B) where the values are floats in range 0-1
    * `half-normalized` returns a tuple(R, G, B) where the first value is an int in range 0-359
                        and the rest are floats in range 0-1
    * `direct` returns a tuple(R, G, B) where the values are floats in range 0-100
    """
    ROUND = 0
    NORMALIZED = 1
    HALF_NORMALIZED = 2
    DIRECT = 3


class ScaleOut(Enum):
    """Defines the output type of a given function

    * `round` returns a tuple(R, G, B) where the values are integers in range 0-100
    * `normalized` returns a tuple(R, G, B) where the values are floats in range 0-1
    * `direct` returns a tuple(R, G, B) where the values are floats in range 0-100
    """
    ROUND = 0
    NORMALIZED = 1
    DIRECT = 2
