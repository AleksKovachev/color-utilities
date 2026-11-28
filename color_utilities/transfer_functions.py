"""This module contains transfer functions for various color spaces"""
# pylint: disable=invalid-name, unsubscriptable-object, unused-argument
from math import log, log2, log10, log1p, copysign, exp, e, sqrt

from . import internal_helpers as ih
from . import alexa_transfer_function_helpers as atfh
from .constants import (RGBOut, SRGB_SLOPE, SRGB_LINEAR_THRESHOLD, SRGB_ENCODED_THRESHOLD, CIE_E, CIE_K,
                        KODAK_E)


def srgb(RGB: tuple | list, depth: int = 8, decode: bool = False, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and Gamma-corrected sRGB values. \
        This is the sRGB electro-optical transfer function (EOTF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference (IEC 61966-2-1, as quoted by the ICC): https://registry.color.org/rgb-registry/files/sRGB.pdf

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats in range 0-1. \
            When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True)
    if decode: # EOTF
        # Linear values have no standard digital range, so they stay in range 0-1
        return tuple(((i + 0.055) / 1.055) ** 2.4 if i > SRGB_ENCODED_THRESHOLD else i / SRGB_SLOPE for i in RGB)
    # Inverse EOTF
    RGB = (1.055 * (i ** (1 / 2.4)) - 0.055 if i > SRGB_LINEAR_THRESHOLD else i * SRGB_SLOPE for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def rec709(RGB: tuple | list, decode: bool = False, depth: int = 8, output: RGBOut = RGBOut.NORMALIZED, **kwargs) -> str | tuple:
    """### Converts between Linear and Gamma-corrected Rec. 709 / Rec. 601 values \
        This is the Rec. 709 opto-electronic transfer function (OETF) and its inverse. \
        Rec. 601 defines the same OETF (BT.601-7 item 2.6.4), so this function covers both.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference 1 https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
    Reference 2 http://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
    Reference 3 https://en.wikipedia.org/wiki/Rec._709
    Reference 4 https://www.color.org/chardata/rgb/bt601.xalter

    NOTE: BT.709 item 3.4 quantizes the encoded values as D = INT[(219 * E' + 16) * 2^(n - 8)], \
        which puts 8-bit black at 16 and white at 235 (narrow range). This function uses full-range \
        values (0-(2^depth - 1)) and doesn't apply that mapping.

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats in range 0-1. \
            When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True)
    if decode: # Inverse OETF
        # 0.08124794403514046 = rec709((0.018, 0.018, 0.018))[0], the encoded breakpoint
        return tuple(i / 4.5 if i < 0.08124794403514046 else ((i + 0.099) / 1.099) ** (1 / 0.45) for i in RGB)
    # OETF
    RGB = (i * 4.5 if i < 0.018 else 1.099 * i ** 0.45 - 0.099 for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def rec2020(RGB: tuple | list, decode: bool = False, depth: int = 10, output: RGBOut = RGBOut.NORMALIZED, **kwargs) -> str | tuple:
    """### Converts between Linear and Gamma-corrected Rec.2020 SDR values \
        This is the Rec. 2020 opto-electronic transfer function (OETF) and its inverse. \
        For HDR, use PQ (SMPTE ST 2084) or HLG (BT.2100).

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference 1 https://en.wikipedia.org/wiki/Rec._2020
    Reference 2 https://www.color.org/chardata/rgb/BT2020.xalter

    NOTE: The reference electro-optical transfer function (EOTF) for a Rec.2020 display is defined in ITU-R BT.1886.
    Some implementors use the inverse of the (OETF) as defined in BT.2020 (BT.2087 case #2) in place of ITU-R BT.1886.

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats in range 0-1. \
            When encoding, the encoded values in the form set by `output`
    """
    if depth not in (10, 10., 12, 12.):
        raise ValueError("The depth for Rec. 2020 can either be 10 or 12 bits!")
    RGB = ih.check_color(RGB, depth=depth, normalized=True)

    # BT.2020-2 defines alpha and beta for 12-bit precision as follows
    beta = 0.018053968510807
    alpha = 1 + 5.5 * beta # ~1.099296826809442 # 10 * BETA ** 0.55

    if decode: # Inverse OETF
        # 0.0812428582986352 = rec2020((beta, beta, beta))[0], the encoded breakpoint
        return tuple(E / 4.5 if E < 0.0812428582986352 else ((E + (alpha - 1)) / alpha) ** (1 / 0.45) for E in RGB)
    # OETF
    RGB = (E * 4.5 if E < beta else alpha * (E ** 0.45) - (alpha - 1) for E in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def pq(
    RGB: tuple | list, decode: bool = False, depth: int = 10, output: RGBOut = RGBOut.NORMALIZED, **kwargs) -> str | tuple:
    """### Converts between linear and PQ-encoded SMPTE ST 2084 values \
        This is the SMPTE ST 2084 electro-optical transfer function (EOTF) and its inverse, \
        using PQ (Perceptual Quantizer). Absolute / display-referred (fixed luminance up to 10000 cd/m^2).

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted. Linear values are in range 0-1, \
            where 1.0 is 10000 cd/m^2.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference 1 (ITU-R BT.2100, Table 4): https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-3-202502-I!!PDF-E.pdf
    Reference 2 (Miller, Nezamabadi, Daly, SMPTE 2012): https://pdfs.semanticscholar.org/e946/68cd54571e419a4440b85bc6e3f23ab99cb3.pdf

    NOTE: Linear values are normalized: multiply the decoded values by 10000 to get them in cd/m^2, \
        and divide values in cd/m^2 by 10000 before encoding them.

    NOTE: Static HDR10 or dynamic Dolby Vision / HDR10+ metadata needed for tone-mapping.

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats in range 0-1 (multiply by 10000 \
            for cd/m^2). When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True)

    # PQ constants: started with Barten's CSF which predicts the smallest luminance change a human eye
    # can detect (JND) from below 0.001 up to 10_000 cd/m^2 (BT.2390 section 5.2). Then use a modified
    # Naka-Rushton equation wrapped in an outer power function. c1 + c2 = 1 + c3 => c3 = c1 + c2 - 1.
    m1 = 0.1593017578125 # 2610 / 16384; Inner exponent - controls mid-tones and highlights
    m2 = 78.84375        # (2523 / 4096) * 128; Outer exponent - shapes the steepness of the curve.
    c1 = 0.8359375       # 3424 / 4096; Black offset ensuring deep shadow codes near zero.
    c2 = 18.8515625      # (2413 / 4096) * 32; Numerator weight - control the saturation/asymptote.
    c3 = 18.6875         # (2392 / 4096) * 32; Denominator weight - control the saturation/asymptote.

    if decode: # EOTF, without the 10_000 cd/m^2 scale
        RGB = (E ** (1 / m2) for E in RGB)
        return tuple((max(E - c1, 0) / (c2 - c3 * E)) ** (1 / m1) for E in RGB)
    # Inverse EOTF
    RGB = (((c1 + c2 * Y ** m1) / (1 + c3 * Y ** m1)) ** m2 for Y in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def hlg(RGB: tuple | list, decode: bool = False, depth: int = 10, output: RGBOut = RGBOut.NORMALIZED, **kwargs) -> str | tuple:
    """### Converts between linear and HLG-encoded values \
        This is the BT.2100 HLG (Hybrid Log-Gamma, ARIB STD-B67) opto-electronic transfer function (OETF) \
        and its inverse. Relative / scene-referred (scales to the display's brightness).

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference 1: https://www.itu.int/rec/r-rec-bt.2100
    Reference 2 Table 5: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-3-202502-I!!PDF-E.pdf
    Reference 3: https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2390-10-2021-PDF-E.pdf

    NOTE: To go from HLG's decoded scene light E to actual display light F_D, BT.2100 applies a
    separate OOTF (opto-optical transfer function) with a system gamma of 1.2 for a display with a
    nominal peak luminance (L_W) of 1000 cd/m^2, adjusted for other peak luminances.

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats in range 0-1. \
            When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True)

    # HLG constants: A single curve that behaves like traditional SDR gamma in the shadows/mid-tones
    # and like a logarithmic curve in the highlights with no visible seam where the two pieces meet.
    a = 0.17883277 # A free design parameter controlling the total dynamic range of the curve.
    b = 0.28466892             # 1 - 4 * a
    c = 0.5 - a * log(4 * a) # ~0.55991073

    if decode: # Inverse OETF
        return tuple((E ** 2) / 3 if E <= 0.5 else (exp((E - c) / a) + b) / 12 for E in RGB)
    # OETF
    RGB = (sqrt(3 * E) if E <= 1/12 else a * log(12 * E - b) + c for E in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def romm(RGB: tuple | list, decode: bool = False, depth: int = 8, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and Gamma-corrected ROMM (ProPhoto) values \
        This is the ROMM color component transfer function (CCTF).

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference 1 http://www.color.org/ROMMRGB.pdf
    Reference 2 http://www.photo-lovers.org/pdf/color/romm.pdf

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats in range 0-1. \
            When encoding, the encoded values in the form set by `output`
    """
    if depth not in (8, 8., 12, 12., 16, 16.):
        raise ValueError("The depth for ROMM can either be 8, 12 or 16 bits!")
    RGB = ih.check_color(RGB, depth=depth, normalized=True)
    if decode:  # Linearize / Decoding CCTF
        return tuple(i / 16 if i < 16 * KODAK_E else i ** 1.8 for i in RGB)
    # Encoding CCTF
    RGB = (i * 16 if i < KODAK_E else i ** (1/1.8) for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def eci(RGB: tuple | list, decode: bool = False, depth: int = 8, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and Gamma-corrected eciRGB v2 values \
        This is the eciRGB v2 color component transfer function (CCTF): the CIE L* lightness curve, scaled to 0-1.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference http://www.eci.org/_media/downloads/icc_profiles_from_eci/ecirgbv20.zip

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats in range 0-1. \
            When encoding, the encoded values in the form set by `output`
    """
    if depth not in (8, 8., 16, 16.):
        raise ValueError("The depth for eciRGB v2 can either be 8 or 16 bits!")
    RGB = ih.check_color(RGB, depth=depth, normalized=True)

    if decode:  # Linearize / Decoding CCTF
        YYN = [(i*100 + 16) / 116 for i in RGB]
        return tuple(i**3 if i > 24 / 116 else (i - 16 / 116) * (108 / 841) for i in YYN)

    # Encoding CCTF
    RGB = ((116 * i** (1/3) - 16) / 100 if i > CIE_E else (i * CIE_K) / 100 for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def rimm(RGB: tuple | list, decode: bool = False, exposure: int = 2, depth: int = 8, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and Gamma-corrected RIMM values \
        This is the RIMM color component transfer function (CCTF).

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `exposure` (int, optional): Maximum exposure level.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference 1 http://www.photo-lovers.org/pdf/color/romm.pdf
    Reference 2 https://www.color.org/chardata/rgb/rimmrgb.xalter

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, so they can \
            exceed 1 (up to `exposure`). When encoding, the encoded values in the form set by `output`
    """
    if depth not in (8, 8., 12, 12., 16, 16.):
        raise ValueError("The depth for RIMM can either be 8, 12 or 16 bits!")
    # Encoded values must be in range 0-1, linear values can go up to `exposure`
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=decode)
    clip = 1.099 * exposure ** 0.45 - 0.099
    if decode:  # Linearize / Decoding CCTF
        # 0.08124794403514046 / clip = rimm((0.018, 0.018, 0.018))[0], the encoded breakpoint
        check = 0.08124794403514046 / clip
        return tuple(i * clip / 4.5 if i < check else ((i * clip + 0.099) / 1.099) ** (1 / 0.45) for i in RGB)
    # Encoding CCTF. Linear values are clipped to range 0-exposure, which encodes to 0-1
    RGB = (max(0., min(i, exposure)) for i in RGB)
    RGB = ((i * 4.5) / clip if i < 0.018 else (1.099 * i ** 0.45 - 0.099) / clip for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def erimm(
    RGB: tuple | list,
    decode: bool = False,
    exp_min: float = 0.001,
    exp_max: float = 316.2,
    depth: int = 8,
    output: RGBOut = RGBOut.NORMALIZED,
    **kwargs):
    """### Converts between Linear and log-encoded ERIMM values \
        This is the ERIMM color component transfer function (CCTF).

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `exp_min` (int, optional): Minimum exposure. Defaults to 0.001.
        `exp_max` (int, optional): Maximum exposure. Defaults to 316.2.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ```
    Relative exposure to Relative Log exposure
    0.001   -3.00
    0.01    -2.00
    0.10    -1.00
    0.18    -0.75
    1.00     0.00
    2.00     0.30
    8.00     0.90
    32.00    1.50
    316.23   2.50
    ```

    Reference 1 http://www.photo-lovers.org/pdf/color/romm.pdf
    Reference 2 https://www.color.org/chardata/rgb/erimmrgb.xalter

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, so they can \
            exceed 1 (up to `exp_max`). When encoding, the encoded values in the form set by `output`
    """
    if depth not in (8, 8., 12, 12., 16, 16.):
        raise ValueError("The depth for ERIMM can either be 8, 12 or 16 bits!")
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    clip = exp_max
    euler_min = e * exp_min
    lg = log(euler_min)
    exp_min = log(exp_min)
    exp_max = log(exp_max)

    if decode:  # Decoding CCTF
        check = (lg - exp_min) / (exp_max - exp_min)
        return tuple(exp(i * (exp_max - exp_min) + exp_min) if i > check else
                     ((exp_max - exp_min) / (lg - exp_min)) * (i * euler_min) for i in RGB)

    # Encoding CCTF. Linear values are clipped to range 0-exp_max, which encodes to 0-1
    RGB = (max(0., min(i, clip)) for i in RGB)
    RGB = ((log(i) - exp_min) / (exp_max - exp_min) if i > euler_min else
           ((lg - exp_min) / (exp_max - exp_min)) * i / euler_min for i in RGB)
    # RGB = [16 * i if i < 0.001953 else i ** (1/1.8) for i in RGB]
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def blackmagic_film_gen5(RGB: tuple | list, decode: bool = False, depth: int = 12, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and log-encoded Blackmagic Film Gen 5 values \
        This is the Blackmagic Film Gen 5 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 12-bit (range 0-4095)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://drive.google.com/file/d/1FF5WO2nvI9GEWb4_EntrBoV9ZIuFToZd/view

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, so they can \
            exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    A = 0.08692876065491224
    B = 0.005494072432257808
    C = 0.5300133392291939
    D = 8.283605932402494
    E = 0.09246575342465753
    LIN_CUT = 0.005

    if decode:  # Decoding: inverse OETF
        LOG_CUT = D * LIN_CUT + E
        return tuple((i - E) / D if i < LOG_CUT else exp((i - C) / A) - B for i in RGB)

    # Encoding: OETF
    RGB = (D * i + E if i < LIN_CUT else A * log(i + B) + C for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def davinci_intermediate(RGB: tuple | list, decode: bool = False, depth: int = 10, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and log-encoded DaVinci Intermediate values \
        This is the DaVinci Intermediate opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://documents.blackmagicdesign.com/InformationNotes/DaVinci_Resolve_17_Wide_Gamut_Intermediate.pdf?_v=1607414410000

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    DI_A, DI_B, DI_C, DI_M, DI_LIN_CUT = 0.0075, 7.0, 0.07329248, 10.44426855, 0.00262409

    if decode:  # Decoding: inverse OETF
        DI_LOG_CUT = 0.02740668
        return tuple(2 ** ((i / DI_C) - DI_B) - DI_A if i > DI_LOG_CUT else i / DI_M for i in RGB)

    # Encoding: OETF
    RGB = (DI_C * (log2(i + DI_A) + DI_B) if i > DI_LIN_CUT else i * DI_M for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def dcdm(XYZ: tuple | list, decode: bool = False, depth: int = 12, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between linear and encoded DCDM X, Y, Z tristimulus values \
        This is the DCDM (Digital Cinema Distribution Master) electro-optical transfer function (EOTF) and its inverse.

    ### Args:
        `XYZ` (tuple | list): The X, Y, Z tristimulus values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input XYZ values. Defaults to 12-bit (range 0-4095)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(X, Y, Z) where the values are floats in range 0-1
        *     round returns a tuple(X, Y, Z) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(X, Y, Z) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference http://www.dcimovies.com/archives/spec_v1_1/DCI_DCinema_System_Spec_v1_1.pdf

    ### Returns:
        str | tuple[X, Y, Z]: When decoding, linear values as floats in range 0-52.37. \
            When encoding, the encoded values in the form set by `output`
    """
    XYZ = ih.check_color(XYZ, depth=depth, normalized=True, clamp=False)

    if decode:  # Decoding: EOTF
        return tuple(52.37 * i ** 2.6 for i in XYZ)

    # Encoding: inverse EOTF
    XYZ = ((i / 52.37) ** (1 / 2.6) for i in XYZ)
    return ih.return_rgb(XYZ, depth=depth, normalized_input=True, clamp=False, output=output)


def slog(
    RGB: tuple | list,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output: RGBOut = RGBOut.NORMALIZED,
    **kwargs):
    """### Converts between Linear and log-encoded S-Log values \
        This is the Sony S-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://drive.google.com/file/d/1Q1RYri6BaxtYYxX0D4zVD6lAmbwmgikc/view?usp=sharing

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = 2 ** depth - 1

    if decode:  # Decoding: inverse OETF
        RGB = [((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB] if norm_range else RGB
        # 0.030001222851889303 = slog((0, 0, 0), norm_range=False)[0], the curve value of linear 0 where
        # the two segments meet. It has to be the value without the code value scaling, which is undone above.
        check = 0.030001222851889303
        RGB = [(i - check) / 5.0 if i < check else 10 ** ((i - 0.616596 - 0.03) / 0.432699) - 0.037584 for i in RGB]

        return tuple(i * 0.9 for i in RGB) if reflection else tuple(RGB)

    RGB = [i / 0.9 for i in RGB] if reflection else RGB
    # Encoding: OETF
    RGB = [i * 5 + 0.030001222851889303 if i < 0 else ((0.432699 * log10(i + 0.037584) + 0.616596) + 0.03) for i in RGB]

    RGB = [((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB] if norm_range else RGB
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def slog2(
    RGB: tuple | list,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output: RGBOut = RGBOut.NORMALIZED,
    **kwargs):
    """### Converts between Linear and log-encoded S-Log2 values \
        This is the Sony S-Log2 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://drive.google.com/file/d/1Q1RYri6BaxtYYxX0D4zVD6lAmbwmgikc/view?usp=sharing

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)

    if decode:  # Decoding: inverse OETF
        RGB = slog(RGB, reflection=reflection, decode=True, depth=depth, norm_range=norm_range)
        return tuple(219 * i / 155 for i in RGB)

    # Encoding: OETF
    return slog([i * 155 / 219 for i in RGB], reflection=reflection, depth=depth, norm_range=norm_range, output=output)


def slog3(
    RGB: tuple | list,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output: RGBOut = RGBOut.NORMALIZED,
    **kwargs):
    """### Converts between Linear and log-encoded S-Log3 values \
        This is the Sony S-Log3 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference http://www.starcentral.ca/forums/TechnicalSummary_for_S-Gamut3Cine_S-Gamut3_S-Log3_V1_00.pdf

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = 2 ** depth - 1

    if decode:  # Decoding: inverse OETF
        RGB = RGB if norm_range else [((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB]
        RGB = [(i * 1023 - 95) * 0.01125000 / (171.2102946929 - 95) if i < 171.2102946929 / 1023
                else ((10 ** ((i * 1023 - 420) / 261.5)) * (0.18 + 0.01) - 0.01) for i in RGB]

        return tuple(RGB) if reflection else tuple(i / 0.9 for i in RGB)

    RGB = RGB if reflection else [i * 0.9 for i in RGB]

    # Encoding: OETF
    RGB = [(i * (171.2102946929 - 95) / 0.01125 + 95) / 1023 if i < 0.01125 else
            (420 + log10((i + 0.01) / (0.18 + 0.01)) * 261.5) / 1023 for i in RGB]

    RGB = RGB if norm_range else [((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB]
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def vlog(
    RGB: tuple | list,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output: RGBOut = RGBOut.NORMALIZED,
    **kwargs):
    """### Converts between Linear and log-encoded V-Log values \
        This is the Panasonic V-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://pro-av.panasonic.net/en/cinema_camera_varicam_eva/support/pdf/VARICAM_V-Log_V-Gamut.pdf

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = 2 ** depth - 1

    b, c, d = 0.00873, 0.241514, 0.598206

    if decode:  # Decoding: inverse OETF
        RGB = [i if norm_range else ((scope[1] - scope[0]) * i + scope[0])/max_value for i in RGB]
        RGB = [(i - 0.125) / 5.6 if i < 0.181 else 10 ** ((i - d) / c) - b for i in RGB]

        return tuple(RGB) if reflection else tuple(i / 0.9 for i in RGB)

    RGB = RGB if reflection else [i * 0.9 for i in RGB]

    # Encoding: OETF
    RGB = [5.6 * i + 0.125 if i < 0.01 else c * log10(i + b) + d for i in RGB]

    RGB = RGB if norm_range else [((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB]
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def flog(
    RGB: tuple | list,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output: RGBOut = RGBOut.NORMALIZED,
    **kwargs):
    """### Converts between Linear and log-encoded F-Log values \
        This is the Fujifilm F-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://www.fujifilm.com/support/digital_cameras/software/lut/pdf/F-Log_DataSheet_E_Ver.1.0.pdf

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = 2 ** depth - 1

    a, b, c, d, _e, f = 0.555556, 0.009468, 0.344676, 0.790453, 8.735631, 0.092864

    if decode:  # Decoding: inverse OETF
        RGB = [i if norm_range else ((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB]
        RGB = [(i - f) / _e if i < 0.100537775223865 else (10 ** ((i - d) / c)) / a - b / a for i in RGB]

        return tuple(RGB) if reflection else tuple(i / 0.9 for i in RGB)

    RGB = RGB if reflection else [i * 0.9 for i in RGB]

    # Encoding: OETF
    RGB = [_e * i + f if i < 0.00089 else c * log10(a * i + b) + d for i in RGB]
    RGB = RGB if norm_range else [((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB]
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def nlog(
    RGB: tuple | list,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output: RGBOut = RGBOut.NORMALIZED,
    **kwargs):
    """### Converts between Linear and log-encoded N-Log values \
        This is the Nikon N-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference http://download.nikonimglib.com/archive3/hDCmK00m9JDI03RPruD74xpoU905/N-Log_Specification_(En)01.pdf

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = 2 ** depth - 1

    a, b, c, d = 650 / 1023, 0.0075, 150 / 1023, 619 / 1023

    if decode:  # Decoding: inverse OETF
        RGB = [i if norm_range else ((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB]
        RGB = [(i / a) ** 3 - b if i < 452 / 1023 else exp((i - d) / c) for i in RGB]

        return tuple(RGB) if reflection else tuple(i / 0.9 for i in RGB)

    RGB = RGB if reflection else [i * 0.9 for i in RGB]
    # Encoding: OETF
    RGB = [a * (i + b) ** (1/3) if i < 0.328 else c * log(i) + d for i in RGB]
    RGB = RGB if norm_range else [((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB]
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def dji_dlog(RGB: tuple | list, decode: bool = False, depth: int = 10, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and log-encoded DJI D-Log values \
        This is the DJI D-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://dl.djicdn.com/downloads/zenmuse+x7/20171010/D-Log_D-Gamut_Whitepaper.pdf

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    if decode:  # Linearize / Decoding
        return tuple((10 ** (3.89616 * i - 2.27752) - 0.0108) / 0.9892 if i > 0.14 else (i - 0.0929) / 6.025 for i in RGB)
    # Encoding
    RGB = ((log10(i * 0.9892 + 0.0108)) * 0.256663 + 0.584555 if i > 0.0078 else 6.025 * i + 0.0929 for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def filmlight_tlog(
    RGB: tuple | list,
    w: int = 128,
    g: int = 16,
    o: float = 0.075,
    decode: bool = False,
    depth: int = 10,
    output: RGBOut = RGBOut.NORMALIZED,
    **kwargs):
    """### Converts between Linear and log-encoded FilmLight T-Log values \
        This is the FilmLight T-Log logarithmic encoding of a working color space and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `w` (int, optional): x value for y = 1.0. Defaults to 128.
        `g` (int, optional): The gradient at x = 0. Defaults to 16.
        `o` (float, optional): y value for x = 0.0. Defaults to 0.075.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    T-Log, a cineon driven log tone-curve developed by FilmLight.
    The colour space is designed to be used as Working Colour Space.

    #### I don't have an exact solution but the formula for b gives an approximation. \
        The gradient is not g, but should be within a few percent for most sensible values of (w*g).

    Reference https://github.com/colour-science/colour/blob/develop/colour/models/rgb/transfer_functions/filmlight_t_log.py

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    b = 1 / (0.7107 + 1.2359 * log(w * g))
    gs = g / (1 - o)
    C = b / gs                              # A, B, C are constants calculated from
    a = 1 - b * log(w + C)                  # w = x value for y = 1.0
    s = (1 - o) / (1 - (a + b * log(C)))    # g = The gradient at x = 0
    A = 1 + (a - 1) * s                     # o = y value for x = 0.0
    B = b * s
    G = gs * s

    if decode:  # Linearize / Decoding
        return tuple((i - o) / G if i < o else exp((i - A) / B) - C for i in RGB)

    # Encoding
    RGB = (G * i + o if i < 0 else log(i + C) * B + A for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def arri_log_c3(
    RGB: tuple | list,
    depth: int = 10,
    firmware: int = 3,
    linear: bool = True,
    EI: int = 800,
    decode: bool = False,
    output: RGBOut = RGBOut.NORMALIZED,
    **kwargs):
    """### Converts between Linear and ARRI LogC3 values \
        This is the ARRI LogC3 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `depth` (int | float): The bit depth of the input RGB values [10 or 12]. Defaults to 10-bit (range 0-1023)
        `firmware` (int, optional): Alexa firmware version. Either 2 ("SUP 2.x") or 3 ("SUP 3.x"). Defaults to 3.
        `linear` (bool, optional): Conversion method. Either True ("Linear Scene Exposure Factor") or
                                                False ("Normalised Sensor Signal"). Defaults to True.
        `EI` (int, optional): Exposure index. One of (160, 200, 250, 320, 400, 500, 640, 800, 1000, 1280, 1600). Defaults to 800.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://drive.google.com/open?id=1t73fAG_QpV7hJxoQPYZDWvOojYkYDgvn

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    method = {True: "Linear Scene Exposure Factor", False: "Normalised Sensor Signal"}
    if firmware not in (2, 3):
        raise ValueError("Firmware version can only be either 2 or 3!")
    if EI not in (160, 200, 250, 320, 400, 500, 640, 800, 1000, 1280, 1600):
        raise ValueError("Exposure index can only be one of (160, 200, 250, 320, 400, 500, 640, 800, 1000, 1280, 1600)!")

    cut, a, b, c, d, _e, f, _ = atfh.DATA_ALEXA_LOG_C_CURVE_CONVERSION[firmware][method[linear]][EI]

    if decode:  # Decoding: inverse OETF
        return tuple((10 ** ((i - d) / c) - b) / a if i > _e * cut + f else (i - f) / _e for i in RGB)

    # Encoding: OETF
    RGB = (c * log10(a * i + b) + d if i > cut else _e * i + f for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def arri_log_c4(RGB: tuple | list, depth: int = 12, decode: bool = False, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and ARRI LogC4 values \
        This is the ARRI LogC4 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `depth` (int | float): The bit depth of the input RGB values [10 or 12]. Defaults to 12-bit (range 0-4095)
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://www.arri.com/resource/blob/278790/bea879ac0d041a925bed27a096ab3ec2/2022-05-arri-logc4-specification-data.pdf

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)

    a = (2**18 - 16) / 117.45
    b = (1023 - 95) / 1023
    c = 95 / 1023
    s = (7 * log(2) * 2 ** (7 - 14 * c / b)) / (a * b)
    t = (2 ** (14 * (-c / b) + 6) - 64) / a

    if decode:  # Decoding: inverse OETF
        return tuple(i * s + t if i < 0 else (2 ** (14 * ((i - c) / b) + 6) - 64) / a for i in RGB)

    # Encoding: OETF
    RGB = ((i - t) / s if i < t else (log2(a * i + 64) - 6) / 14 * b + c for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def red_log(
    RGB: tuple | list,
    black_offset: float = 10 ** ((0 - 1023) / 511),
    decode: bool = False,
    depth: int = 10,
    output: RGBOut = RGBOut.NORMALIZED,
    **kwargs):
    """### Converts between Linear and Red Log values \
        This is the REDlog opto-electronic transfer function (OETF) and its inverse.
    #### This is an older RED curve (1023 + 511 * log10), different from Cineon. For Cineon, use `red_log_film`

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `black_offset` (float, optional): Black offet. Defaults to ~0.009955041
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://github.com/imageworks/OpenColorIO-Configs/blob/master/nuke-default/make.py

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)

    if decode:  # Decoding: inverse OETF
        return tuple(((10 ** ((1023 * i - 1023) / 511)) - black_offset) / (1 - black_offset) for i in RGB)

    # Encoding: OETF
    RGB = ((1023 + 511 * log10(i * (1 - black_offset) + black_offset)) / 1023 for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def red_log_film(
    RGB: tuple | list,
    black_offset: float = 10 ** ((95 - 685) / 300),
    decode: bool = False,
    depth: int = 10,
    output: RGBOut = RGBOut.NORMALIZED,
    **kwargs):
    """### Converts between Linear and Red Log Film values \
        This is the REDlogFilm opto-electronic transfer function (OETF) and its inverse.
    #### This is the same curve as Cineon log (685 + 300 * log10)

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `black_offset` (float, optional): Black offet. Defaults to ~0.01079775
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://github.com/imageworks/OpenColorIO-Configs/blob/master/nuke-default/make.py

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)

    if decode:  # Decoding: inverse OETF
        return tuple((10 ** ((1023 * i - 685) / 300) - black_offset) / (1 - black_offset) for i in RGB)

    # Encoding: OETF
    RGB = ((685 + 300 * log10(i * (1 - black_offset) + black_offset)) / 1023 for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def log3_g10(
    RGB: tuple | list, method: int = 3, decode: bool = False, depth: int = 10, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and Log3G10 values \
        This is the RED Log3G10 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `method` (int, optional): Computation method. Either 1, 2 or 3 (version). Defaults to 3.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    -   The *Log3G10* *v1* log encoding curve is the one used in
        *REDCINE-X Beta 42*. *Resolve 12.5.2* also uses the *v1* curve. *RED*
        is planning to use the *Log3G10* *v2* log encoding curve in the release
        version of the *RED SDK*.
    -   The intent of the *Log3G10* *v1* log encoding curve is that zero maps
        to zero, 0.18 maps to 1/3, and 10 stops above 0.18 maps to 1.0.
        The name indicates this in a similar way to the naming conventions of
        *Sony HyperGamma* curves.

        The constants used in the functions do not in fact quite hit these
        values, but rather than use corrected constants, the functions here
        use the official *RED* values, in order to match the output of the
        *RED SDK*.

        Methods 2 and 3 usually give the same results!

    Reference https://www.red.com/download/white-paper-on-redwidegamutrgb-and-log3g10

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    if decode:  # Decoding: inverse OETF
        if method == 1:  # Used in REDCINE-X PRO Beta 42 and Resolve 12.5.2.
            return tuple(copysign(1, i) * (10.0 ** (abs(i) / 0.222497) - 1) / 169.379333 for i in RGB)
        if method == 2:  # The current curve in REDCINE-X PRO
            return tuple((copysign(1, i) * (10.0 ** (abs(i) / 0.224282) - 1) / 155.975327) - 0.01 for i in RGB)
        if method == 3:  # The curve described in the RedLog3G10 whitepaper.
            a, b, c, g = 0.224282, 155.975327, 0.01, 15.1927
            return tuple((i / g) - c if i < 0.0 else copysign(1, i) * (10 ** (abs(i) / a) - 1.0) / b - c for i in RGB)

    # Encoding: OETF
    if method == 1:  # Used in REDCINE-X PRO Beta 42 and Resolve 12.5.2.
        RGB = (copysign(1, i) * 0.222497 * log10((abs(i) * 169.379333) + 1) for i in RGB)
    elif method == 2:  # The current curve in REDCINE-X PRO
        RGB = ((copysign(1, i + 0.01) * 0.224282 * log10((abs(i + 0.01) * 155.975327) + 1)) for i in RGB)
    elif method == 3:  # The curve described in the RedLog3G10 whitepaper.
        a, b, c, g = 0.224282, 155.975327, 0.01, 15.1927
        RGB = ((i + c) * g if i + c < 0.0 else copysign(1, i + c) * a * log10((abs(i + c) * b) + 1.0) for i in RGB)
    else:
        raise ValueError("Wrong method input. The method can only be an int number 1, 2 or 3!")
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def log3_g12(RGB: tuple | list, decode: bool = False, depth: int = 10, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and Log3G12 values \
        This is the RED Log3G12 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://www.red.com/download/white-paper-on-redwidegamutrgb-and-log3g10

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    if decode:  # Decoding: inverse OETF
        return tuple(copysign(1, i) * (10.0 ** (abs(i) / 0.184904) - 1) / 347.189667 for i in RGB)

    # Encoding: OETF
    RGB = (copysign(1, i) * 0.184904 * log10((abs(i) * 347.189667) + 1) for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def acescc(RGB: tuple | list, decode: bool = False, depth: int = 10, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and ACEScc values \
        This is the ACEScc logarithmic encoding of ACES data, for use in color grading.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference http://j.mp/S-2014-003

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    if decode:  # Decoding: log to linear
        res = [(2 ** (i * 17.52 - 9.72) - 2** - 16) * 2 if i < (9.72 - 15) / 17.52 else 2 ** (i * 17.52 - 9.72) for i in RGB]
        return tuple(res[i] if k < (log2(65504) + 9.72) / 17.52 else 65504 for i, k in enumerate(RGB))

    # Encoding: linear to log
    res = [(log2(2** - 16) + 9.72) / 17.52 if i < 0 else (log2(2** - 16 + i * 0.5) + 9.72) / 17.52 for i in RGB]
    RGB = (res[i] if k < 2** - 15 else (log2(k) + 9.72) / 17.52 for i, k in enumerate(RGB))
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def acescct(RGB: tuple | list, decode: bool = False, depth: int = 10, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and ACEScct values \
        This is the ACEScct logarithmic encoding of ACES data, for use in color grading.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference http://j.mp/S-2016-001

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    A = 10.5402377416545
    B = 0.0729055341958355

    if decode:  # Decoding: log to linear
        return tuple(2 ** (i * 17.52 - 9.72) if i > 0.155251141552511 else (i - B) / A for i in RGB)

    # Encoding: linear to log
    RGB = ((log2(i) + 9.72) / 17.52 if i > 0.0078125 else A * i + B for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def acesproxy(RGB: tuple | list, depth: int = 10, decode: bool = False, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and ACESproxy values \
        This is the ACESproxy integer logarithmic encoding of ACES data, for on-set preview.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `depth` (int | float): The bit depth of the input RGB values [10 or 12]. Defaults to 10-bit (range 0-1023)
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference http://j.mp/S-2013-001

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    if depth not in (10, 12):
        raise ValueError("Depth must be integer [10 or 12]!")
    max_value = 2 ** depth - 1
    multiplier = 1 if depth == 10 else 4
    CV_min = 64 * multiplier
    CV_max = 940 * multiplier
    steps_per_stop = 50 * multiplier
    mid_CV_offset = 425 * multiplier

    if decode:  # Decoding: log to linear
        RGB = (i * max_value for i in RGB)
        return tuple(2 ** ((i - mid_CV_offset) / steps_per_stop - 2.5) for i in RGB)

    # Encoding: linear to log
    # ACESproxy is an integer encoding, so the code values are rounded like in the reference CTL
    res = (max(CV_min, min(CV_max, round((log2(i) + 2.5) * steps_per_stop + mid_CV_offset))) if i > 2** -9.72 else CV_min
        for i in RGB)
    RGB = (i / max_value for i in res)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def protune(RGB: tuple | list, depth: int = 10, decode: bool = False, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and Protune values \
        This is the GoPro Protune opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `depth` (int | float): The bit depth of the input RGB values [10 or 12]. Defaults to 10-bit (range 0-1023)
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference https://github.com/hpd/OpenColorIO-Configs/blob/master/aces_1.0.3/python/aces_ocio/colorspaces/gopro.py

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)

    if decode:  # Decoding: inverse OETF
        return tuple((113**i - 1) / 112 for i in RGB)
    # Encoding: OETF
    RGB = (log1p(i * 112) / log(113) for i in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def smpte240m(RGB: tuple | list, decode: bool = False, depth: int = 8, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and SMPTE240M values \
        This is the SMPTE 240M opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    Reference http://car.france3.mars.free.fr/HD/INA-%2026%20jan%2006/SMPTE%20normes%20et%20confs/s240m.pdf

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats in range 0-1. \
            When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)

    if decode:  # Decoding: inverse OETF; 0.0913 = smpte240m((0.0228, 0.0228, 0.0228))[0]
        return tuple(V / 4. if V < 0.0913 else ((V + 0.1115) / 1.1115) ** (1 / 0.45) for V in RGB)

    # Encoding: OETF
    RGB = (4. * L if L < 0.0228 else 1.1115 * (L** 0.45) - 0.1115 for L in RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def linear(RGB: tuple | list, decode: bool = False, depth: int = 8, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Identity transfer function for color spaces with linear encoding (no transfer function)

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        str | tuple[R, G, B]: When decoding, the values as floats. They can exceed 1 in scene-referred \
            spaces like ACES2065-1. When encoding, the same values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True, clamp=False)
    if decode:
        return tuple(RGB)
    return ih.return_rgb(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def gamma_function(
    RGB: tuple | list, gamma: int | float, decode: bool = False, depth: int = 8, output: RGBOut = RGBOut.NORMALIZED, **kwargs):
    """### Converts between Linear and Gamma-corrected RGB values. \
        This is a pure power-law transfer function. Decoding applies `V ** gamma`, which is the \
        electro-optical transfer function (EOTF) of spaces like Adobe RGB, and encoding applies its inverse.

    ### Args:
        `RGB` (tuple | list): The R, G, B values to be converted
        `gamma` (int | float): The gamma exponent of the RGB value's color space.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. Defaults to RGBOut.NORMALIZED.
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-(2^depth - 1)
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-(2^depth - 1)
        *     round and direct aren't clamped: an encoded value outside 0-1 gives a value outside these ranges

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        str | tuple[R, G, B]: When decoding, linear values as floats in range 0-1. \
            When encoding, the encoded values in the form set by `output`
    """
    RGB = ih.check_color(RGB, depth=depth, normalized=True)
    if decode:  # Linearize
        return tuple(i ** gamma if i > 0 else 0. for i in RGB)
    # Apply gamma
    RGB = (i ** (1 / gamma) if i > 0 else 0. for i in RGB)
    return ih.return_rgb(RGB, normalized_input=True, depth=depth, clamp=False, output=output)
