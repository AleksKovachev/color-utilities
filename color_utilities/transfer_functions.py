"""This module contains transfer functions for various color spaces"""
# pylint: disable=invalid-name, unsubscriptable-object, unused-argument
from math import log, log2, log10, log1p, copysign, exp, e, sqrt

from ._internal import curves, inputs, outputs
from .constants import (RGBOut, Negatives, SRGB_SLOPE, SRGB_LINEAR_THRESHOLD, SRGB_ENCODED_THRESHOLD, CIE_E, CIE_K,
                        ROMM_LINEAR_THRESHOLD, REDLOG_BLACK_OFFSET, REDLOGFILM_BLACK_OFFSET)
from .data.arri_logc3 import DATA_ALEXA_LOG_C_CURVE_CONVERSION
from .types import Triplet, HexOrTuple

__all__ = [
    "sRGB", "Rec709", "Rec2020", "PQ", "HLG", "ROMM", "ECI", "RIMM", "ERIMM", "BlackmagicFilmGen5",
    "DaVinciIntermediate", "DCDM", "SLog", "SLog2", "SLog3", "VLog", "FLog", "NLog", "DJI_DLog",
    "FilmLight_TLog", "ARRI_LogC3", "ARRI_LogC4", "REDlog", "REDlogFilm", "Log3G10", "Log3G12",
    "ACEScc", "ACEScct", "ACESproxy", "Protune", "SMPTE_240M", "linear", "scRGB", "gamma_function"]


def sRGB(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 8,
    pure_gamma: bool = False,
    negatives = Negatives.MIRROR,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and Gamma-corrected sRGB values. \
        This is the sRGB electro-optical transfer function (EOTF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `pure_gamma` (bool, optional): Use a pure 2.2 power instead of the piecewise sRGB curve. \
            IEC 61966-2-1 defines the piecewise curve, while the 1996 sRGB proposal pairs it with a reference \
            CRT of gamma 2.2, and many displays decode sRGB that way. The two differ mostly in the shadows: \
            0.02 decodes to 0.00155 (piecewise) or 0.00018 (pure 2.2). Defaults to False.
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            With `pure_gamma`, the curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - IEC 61966-2-1, as quoted by the ICC: https://registry.color.org/rgb-registry/files/sRGB.pdf
        - The 1996 sRGB proposal, Stokes et al.: https://www.w3.org/Graphics/Color/sRGB.html
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    if decode: # EOTF
        # Linear values have no standard digital range, so they stay on the 0-1 scale
        if pure_gamma:
            # Encoded V to linear L: L = V ** 2.2
            return curves.apply_curve(RGB, lambda i: i ** 2.2, negatives, False)
        return curves.apply_curve(
            RGB, lambda i: ((i + 0.055) / 1.055) ** 2.4 if i > SRGB_ENCODED_THRESHOLD else i / SRGB_SLOPE, negatives)
    # Inverse EOTF
    if pure_gamma:
        # Linear L to encoded V: V = L ** (1 / 2.2)
        RGB = curves.apply_curve(RGB, lambda i: i ** (1 / 2.2), negatives, False)
    else:
        RGB = curves.apply_curve(
            RGB, lambda i: 1.055 * (i ** (1 / 2.4)) - 0.055 if i > SRGB_LINEAR_THRESHOLD else i * SRGB_SLOPE, negatives)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def Rec709(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 8,
    negatives = Negatives.MIRROR,
    output = RGBOut.NORMALIZED,
    **kwargs) -> HexOrTuple:
    """### Converts between Linear and Gamma-corrected Rec. 709 / Rec. 601 values \
        This is the Rec. 709 opto-electronic transfer function (OETF) and its inverse. \
        Rec. 601 defines the same OETF (BT.601-7 item 2.6.4), so this function covers both. \
        With `bt1886=True`, it's the reference display EOTF of ITU-R BT.1886 and its inverse instead.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            With `bt1886`, the curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

        `kwargs`: The options of the BT.1886 display curve:
            * `bt1886` (bool): Use the EOTF of ITU-R BT.1886 instead of the \
                camera OETF: the light a reference display shows for the signal, rather than the light the \
                camera saw. BT.709 defines only the OETF. BT.1886 is the EOTF of the displays BT.709 signals \
                are mastered on, and BT.601 and BT.2020 name it for their reference monitors too. \
                Defaults to False.
            * `LW` (int | float): Only with `bt1886`: the screen luminance for white. Linear values are on its \
                scale: 1 gives relative values (white = 1), as the converters with a `color_space` take them. \
                Defaults to 1.
            * `LB` (int | float): Only with `bt1886`: the screen luminance for black, on the scale of `LW` and \
                below it. With 0, the curve is a pure 2.4 power. A 100 cd/m^2 display with a 0.005 cd/m^2 \
                black is `LW=1, LB=0.00005` in relative values. Defaults to 0.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, an option isn't one of the above (or is `LW` or \
            `LB` without `bt1886`), `LW` or `LB` isn't a number, or encoding and `output` is not an RGBOut member
        ValueError: If `LB` is below 0 or `LW` isn't above it, or encoding to hex/hexp and an encoded value is \
            outside 0-(2^depth - 1)

    NOTE: BT.709 item 3.4 quantizes the encoded values to narrow-range codes, with 8-bit black at 16 and \
        white at 235. This function uses full-range values (0-(2^depth - 1)) and doesn't apply that mapping.

    ### Returns:
        HexOrTuple: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1 \
            (`LB`-`LW` with `bt1886`). When encoding, the encoded values in the form set by `output`

    ### References:
        - https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
        - http://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
        - https://en.wikipedia.org/wiki/Rec._709
        - https://registry.color.org/rgb-registry/bt601
        - BT.1886: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1886-0-201103-I!!PDF-E.pdf
        - ITU-R BT.2020-2, Table 4, note 4, its reference monitor: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    bt1886 = kwargs.pop("bt1886", False)
    if kwargs and not bt1886:
        raise TypeError(f"Unexpected options {list(kwargs)}: Rec709 takes bt1886, and LW and LB with bt1886=True!")
    if decode:
        if bt1886: # EOTF
            return curves.apply_BT1886(RGB, negatives, decode=True, **kwargs)
        # Inverse OETF
        # 0.08124794403514046 = Rec709((0.018, 0.018, 0.018))[0], the encoded breakpoint
        return curves.apply_curve(
            RGB, lambda i: i / 4.5 if i < 0.08124794403514046 else ((i + 0.099) / 1.099) ** (1 / 0.45), negatives)
    if bt1886: # Inverse EOTF
        RGB = curves.apply_BT1886(RGB, negatives, decode=False, **kwargs)
    else: # OETF
        RGB = curves.apply_curve(RGB, lambda i: i * 4.5 if i < 0.018 else 1.099 * i ** 0.45 - 0.099, negatives)
    # Full range: BT.709's narrow-range codes, D = INT[(219 * E' + 16) * 2^(n - 8)], aren't applied
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def Rec2020(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    negatives = Negatives.MIRROR,
    output = RGBOut.NORMALIZED,
    **kwargs) -> HexOrTuple:
    """### Converts between Linear and Gamma-corrected Rec.2020 SDR values \
        This is the Rec. 2020 opto-electronic transfer function (OETF) and its inverse. \
        With `bt1886=True`, it's the reference display EOTF of ITU-R BT.1886 and its inverse instead. \
        For HDR, use PQ (SMPTE ST 2084) or HLG (BT.2100).

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            With `bt1886`, the curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

        `kwargs`: The options of the BT.1886 display curve, as in `Rec709`:
            * `bt1886` (bool): Use the EOTF of ITU-R BT.1886 instead of the \
                camera OETF: the light a reference display shows for the signal, rather than the light the \
                camera saw. Defaults to False.
            * `LW` (int | float): Only with `bt1886`: the screen luminance for white. Linear values are on its \
                scale: 1 gives relative values (white = 1). Defaults to 1.
            * `LB` (int | float): Only with `bt1886`: the screen luminance for black, on the scale of `LW` and \
                below it. With 0, the curve is a pure 2.4 power. Defaults to 0.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, an option isn't one of the above (or is `LW` or \
            `LB` without `bt1886`), `LW` or `LB` isn't a number, or encoding and `output` is not an RGBOut member
        ValueError: If `LB` is below 0 or `LW` isn't above it, or encoding to hex/hexp and an encoded value is \
            outside 0-(2^depth - 1)

    NOTE: BT.2020-2 names the BT.1886 EOTF as the decoding of the reference monitor, which `bt1886` gives. \
        The inverse OETF gives the light the camera saw instead. BT.2087 converts BT.709 to BT.2020 with \
        approximations of both: a 2.4 power (BT.1886) to keep the colors seen on a display (case #1), and \
        a 2.0 power (the inverse OETF) to match a direct camera output (case #2).

    ### Returns:
        HexOrTuple: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1 \
            (`LB`-`LW` with `bt1886`). When encoding, the encoded values in the form set by `output`

    ### References:
        - ITU-R BT.2020-2, Table 4, the non-linear transfer function and note 4: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
        - https://en.wikipedia.org/wiki/Rec._2020
        - https://registry.color.org/rgb-registry/bt2020
        - BT.1886: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1886-0-201103-I!!PDF-E.pdf
        - BT.2087: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2087-0-201510-I!!PDF-E.pdf
    """
    depth = inputs.check_depth(depth, allowed=(10, 12))
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    bt1886 = kwargs.pop("bt1886", False)
    if kwargs and not bt1886:
        raise TypeError(f"Unexpected options {list(kwargs)}: Rec2020 takes bt1886, and LW and LB with bt1886=True!")

    # BT.2020-2 defines alpha and beta for 12-bit precision as follows
    beta = 0.018053968510807
    alpha = 1 + 5.5 * beta # ~1.099296826809442 # 10 * BETA ** 0.55

    if decode:
        if bt1886: # EOTF
            return curves.apply_BT1886(RGB, negatives, decode=True, **kwargs)
        # Inverse OETF
        # 0.0812428582986352 = Rec2020((beta, beta, beta))[0], the encoded breakpoint
        return curves.apply_curve(
            RGB, lambda E: E / 4.5 if E < 0.0812428582986352 else ((E + (alpha - 1)) / alpha) ** (1 / 0.45), negatives)
    if bt1886: # Inverse EOTF
        RGB = curves.apply_BT1886(RGB, negatives, decode=False, **kwargs)
    else: # OETF
        RGB = curves.apply_curve(RGB, lambda E: E * 4.5 if E < beta else alpha * (E ** 0.45) - (alpha - 1), negatives)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def PQ(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    negatives = Negatives.MIRROR,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between linear and PQ-encoded SMPTE ST 2084 values \
        This is the SMPTE ST 2084 electro-optical transfer function (EOTF) and its inverse, \
        using PQ (Perceptual Quantizer). Absolute / display-referred (fixed luminance up to 10000 cd/m^2).

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted. Linear values are in range 0-1, \
            where 1.0 is 10000 cd/m^2.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            The curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If decoding an encoded value of about 1.99 or more, which no linear value \
            encodes to
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    NOTE: Linear values are normalized: multiply the decoded values by 10000 to get them in cd/m^2, \
        and divide values in cd/m^2 by 10000 before encoding them.

    NOTE: Static HDR10 or dynamic Dolby Vision / HDR10+ metadata needed for tone-mapping.

    ### Returns:
        HexOrTuple: When decoding, linear values as floats in range 0-1 (multiply by 10000 \
            for cd/m^2). When encoding, the encoded values in the form set by `output`

    ### References:
        - ITU-R BT.2100, Table 4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-3-202502-I!!PDF-E.pdf
        - Miller, Nezamabadi, Daly, SMPTE 2012: \
            https://pdfs.semanticscholar.org/e946/68cd54571e419a4440b85bc6e3f23ab99cb3.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)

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
        for E in RGB:
            if abs(E) >= highest:
                raise ValueError(f"PQ can't decode {E}: encoded values must be below {highest}!")
        return curves.apply_curve(
            RGB, lambda E: (max(E ** (1 / m2) - c1, 0) / (c2 - c3 * E ** (1 / m2))) ** (1 / m1), negatives, False)
    # Inverse EOTF
    RGB = curves.apply_curve(RGB, lambda Y: ((c1 + c2 * Y ** m1) / (1 + c3 * Y ** m1)) ** m2, negatives, False)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def HLG(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 10,
    negatives = Negatives.MIRROR,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between linear and HLG-encoded values \
        This is the BT.2100 HLG (Hybrid Log-Gamma, ARIB STD-B67) opto-electronic transfer function (OETF) \
        and its inverse. Relative / scene-referred (scales to the display's brightness).

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            The curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    NOTE: To go from HLG's decoded scene light E to actual display light F_D, BT.2100 applies a \
        separate OOTF (opto-optical transfer function) with a system gamma of 1.2 for a display \
        with a nominal peak luminance (L_W) of 1000 cd/m^2, adjusted for other peak luminances.

    ### Returns:
        HexOrTuple: When decoding, linear values as floats, in range 0-1 for encoded values in \
            range 0-1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://www.itu.int/rec/r-rec-bt.2100
        - Table 5: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-3-202502-I!!PDF-E.pdf
        - https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2390-10-2021-PDF-E.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)

    # HLG constants: A single curve that behaves like traditional SDR gamma in the shadows/mid-tones
    # and like a logarithmic curve in the highlights with no visible seam where the two pieces meet.
    a = 0.17883277 # A free design parameter controlling the total dynamic range of the curve.
    b = 0.28466892             # 1 - 4 * a
    c = 0.5 - a * log(4 * a) # ~0.55991073

    if decode: # Inverse OETF
        return curves.apply_curve(
            RGB, lambda E: (E ** 2) / 3 if E <= 0.5 else (exp((E - c) / a) + b) / 12, negatives, False)
    # OETF
    RGB = curves.apply_curve(RGB, lambda E: sqrt(3 * E) if E <= 1/12 else a * log(12 * E - b) + c, negatives, False)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ROMM(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 8,
    negatives = Negatives.MIRROR,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and Gamma-corrected ROMM (ProPhoto) values \
        This is the ROMM color component transfer function (CCTF).

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            Defaults to MIRROR.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - https://registry.color.org/rgb-registry/files/ROMMRGB.pdf
        - http://www.photo-lovers.org/pdf/color/romm.pdf
    """
    depth = inputs.check_depth(depth, allowed=(8, 12, 16))
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    if decode:  # Linearize / Decoding CCTF
        return curves.apply_curve(RGB, lambda i: i / 16 if i < 16 * ROMM_LINEAR_THRESHOLD else i ** 1.8, negatives)
    # Encoding CCTF
    RGB = curves.apply_curve(RGB, lambda i: i * 16 if i < ROMM_LINEAR_THRESHOLD else i ** (1/1.8), negatives)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ECI(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 8,
    negatives = Negatives.MIRROR,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and Gamma-corrected eciRGB v2 values \
        This is the eciRGB v2 color component transfer function (CCTF): the CIE L* lightness curve, scaled to 0-1.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            Defaults to MIRROR.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - http://www.eci.org/_media/downloads/icc_profiles_from_eci/ecirgbv20.zip
    """
    depth = inputs.check_depth(depth, allowed=(8, 16))
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)

    if decode:  # Linearize / Decoding CCTF
        def decode_value(i: float) -> float:
            YYN = (i*100 + 16) / 116
            return YYN**3 if YYN > 24 / 116 else (YYN - 16 / 116) * (108 / 841)
        return curves.apply_curve(RGB, decode_value, negatives)

    # Encoding CCTF
    RGB = curves.apply_curve(RGB, lambda i: (116 * i** (1/3) - 16) / 100 if i > CIE_E else (i * CIE_K) / 100, negatives)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def RIMM(RGB: Triplet, decode: bool = False, exposure: int = 2, depth: int = 8, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and Gamma-corrected RIMM values \
        This is the RIMM color component transfer function (CCTF).

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `exposure` (int, optional): Maximum exposure level.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, so they can \
            exceed 1 (up to `exposure`). When encoding, the encoded values in the form set by `output`

    ### References:
        - http://www.photo-lovers.org/pdf/color/romm.pdf
        - https://registry.color.org/rgb-registry/rimmrgb
    """
    depth = inputs.check_depth(depth, allowed=(8, 12, 16))
    # Encoded values must be in range 0-1, linear values can go up to `exposure`
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=(0, 1) if decode else None)
    clip = 1.099 * exposure ** 0.45 - 0.099
    if decode:  # Linearize / Decoding CCTF
        # 0.08124794403514046 / clip = RIMM((0.018, 0.018, 0.018))[0], the encoded breakpoint
        check = 0.08124794403514046 / clip
        return tuple(i * clip / 4.5 if i < check else ((i * clip + 0.099) / 1.099) ** (1 / 0.45) for i in RGB)
    # Encoding CCTF. Linear values are clipped to range 0-exposure, which encodes to 0-1
    RGB = (max(0., min(i, exposure)) for i in RGB)
    RGB = ((i * 4.5) / clip if i < 0.018 else (1.099 * i ** 0.45 - 0.099) / clip for i in RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ERIMM(
    RGB: Triplet,
    decode: bool = False,
    exp_min: float = 0.001,
    exp_max: float = 316.2,
    depth: int = 8,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and log-encoded ERIMM values \
        This is the ERIMM color component transfer function (CCTF).

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `exp_min` (int, optional): Minimum exposure. Defaults to 0.001.
        `exp_max` (int, optional): Maximum exposure. Defaults to 316.2.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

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

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, so they can \
            exceed 1 (up to `exp_max`). When encoding, the encoded values in the form set by `output`

    ### References:
        - http://www.photo-lovers.org/pdf/color/romm.pdf
        - https://registry.color.org/rgb-registry/erimmrgb
    """
    depth = inputs.check_depth(depth, allowed=(8, 12, 16))
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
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
    # ROMM RGB's encoding, not ERIMM's (see `ROMM`)
    # RGB = [16 * i if i < 0.001953 else i ** (1/1.8) for i in RGB]
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def BlackmagicFilmGen5(RGB: Triplet, decode: bool = False, depth: int = 12, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and log-encoded Blackmagic Film Gen 5 values \
        This is the Blackmagic Film Gen 5 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 12-bit (range 0-4095)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, so they can \
            exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - Blackmagic Design, "Blackmagic Generation 5 Color Science", Technical Reference, May 2021: \
            https://drive.google.com/file/d/1FF5WO2nvI9GEWb4_EntrBoV9ZIuFToZd/view
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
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
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def DaVinciIntermediate(RGB: Triplet, decode: bool = False, depth: int = 10, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and log-encoded DaVinci Intermediate values \
        This is the DaVinci Intermediate opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://documents.blackmagicdesign.com/InformationNotes/DaVinci_Resolve_17_Wide_Gamut_Intermediate.pdf?_v=1607414410000
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    DI_A, DI_B, DI_C, DI_M, DI_LIN_CUT = 0.0075, 7.0, 0.07329248, 10.44426855, 0.00262409

    if decode:  # Decoding: inverse OETF
        DI_LOG_CUT = 0.02740668
        return tuple(2 ** ((i / DI_C) - DI_B) - DI_A if i > DI_LOG_CUT else i / DI_M for i in RGB)

    # Encoding: OETF
    RGB = (DI_C * (log2(i + DI_A) + DI_B) if i > DI_LIN_CUT else i * DI_M for i in RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def DCDM(XYZ: Triplet, decode: bool = False, depth: int = 12, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between linear and encoded DCDM X, Y, Z tristimulus values \
        This is the DCDM (Digital Cinema Distribution Master) electro-optical transfer function (EOTF) and its inverse.

    ### Args:
        `XYZ` (Triplet): The X, Y, Z tristimulus values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input XYZ values. Defaults to 12-bit (range 0-4095)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, for X', Y', Z' \
            instead of R, G, B, with 2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: \
            an encoded value outside 0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats in range 0-52.37. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - DCI Digital Cinema System Specification 1.5.1, 3.2.1, which requires SMPTE ST 428-1: \
            https://documents.dcimovies.com/DCSS/release/1.5.1/
        - The formula, FilmLight's "Standard Colour Spaces" technical note, 9.6: \
            https://www.filmlight.ltd.uk/pdf/whitepapers/FL-TL-TN-0417-StdColourSpaces.pdf
    """
    XYZ = inputs.check_color(XYZ, depth=depth, normalized=True, limits=None)

    if decode:  # Decoding: EOTF
        return tuple(52.37 * i ** 2.6 for i in XYZ)

    # Encoding: inverse EOTF
    XYZ = ((i / 52.37) ** (1 / 2.6) for i in XYZ)
    return outputs.return_RGB(XYZ, depth=depth, normalized_input=True, clamp=False, output=output)


def SLog(
    RGB: Triplet,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and log-encoded S-Log values \
        This is the Sony S-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - Sony, "S-Log2 Technical Paper" V1.0, 2012, with S-Log and S-Log2 and their 10-bit codes: \
            https://drive.google.com/file/d/1Q1RYri6BaxtYYxX0D4zVD6lAmbwmgikc/view?usp=sharing
        - Sony, "S-Log Whitepaper" revision 1.110, 2008, in Japanese: \
            https://www.sony.jp/hdcam-sr/whats/pdf/SonyLogWhitepaperJpn1110.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = (2 ** depth) - 1

    if decode:  # Decoding: inverse OETF
        RGB = [((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB] if norm_range else RGB
        # 0.030001222851889303 = SLog((0, 0, 0), norm_range=False)[0], the curve value of linear 0 where
        # the two segments meet. It has to be the value without the code value scaling, which is undone above.
        check = 0.030001222851889303
        RGB = [(i - check) / 5.0 if i < check else 10 ** ((i - 0.616596 - 0.03) / 0.432699) - 0.037584 for i in RGB]

        return tuple(i * 0.9 for i in RGB) if reflection else tuple(RGB)

    RGB = [i / 0.9 for i in RGB] if reflection else RGB
    # Encoding: OETF
    RGB = [i * 5 + 0.030001222851889303 if i < 0 else ((0.432699 * log10(i + 0.037584) + 0.616596) + 0.03) for i in RGB]

    RGB = [((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB] if norm_range else RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def SLog2(
    RGB: Triplet,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and log-encoded S-Log2 values \
        This is the Sony S-Log2 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - Sony, "S-Log2 Technical Paper" V1.0, 2012, with S-Log and S-Log2 and their 10-bit codes: \
            https://drive.google.com/file/d/1Q1RYri6BaxtYYxX0D4zVD6lAmbwmgikc/view?usp=sharing
        - Sony, "S-Log Whitepaper" revision 1.110, 2008, in Japanese: \
            https://www.sony.jp/hdcam-sr/whats/pdf/SonyLogWhitepaperJpn1110.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)

    if decode:  # Decoding: inverse OETF
        RGB = SLog(RGB, reflection=reflection, decode=True, depth=depth, norm_range=norm_range)
        return tuple(219 * i / 155 for i in RGB)

    # Encoding: OETF
    return SLog([i * 155 / 219 for i in RGB], reflection=reflection, depth=depth, norm_range=norm_range, output=output)


def SLog3(
    RGB: Triplet,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and log-encoded S-Log3 values \
        This is the Sony S-Log3 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - http://www.starcentral.ca/forums/TechnicalSummary_for_S-Gamut3Cine_S-Gamut3_S-Log3_V1_00.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = (2 ** depth) - 1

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
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def VLog(
    RGB: Triplet,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and log-encoded V-Log values \
        This is the Panasonic V-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://pro-av.panasonic.net/en/cinema_camera_varicam_eva/support/pdf/VARICAM_V-Log_V-Gamut.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = (2 ** depth) - 1

    b, c, d = 0.00873, 0.241514, 0.598206

    if decode:  # Decoding: inverse OETF
        RGB = [i if norm_range else ((scope[1] - scope[0]) * i + scope[0])/max_value for i in RGB]
        RGB = [(i - 0.125) / 5.6 if i < 0.181 else 10 ** ((i - d) / c) - b for i in RGB]

        return tuple(RGB) if reflection else tuple(i / 0.9 for i in RGB)

    RGB = RGB if reflection else [i * 0.9 for i in RGB]

    # Encoding: OETF
    RGB = [5.6 * i + 0.125 if i < 0.01 else c * log10(i + b) + d for i in RGB]

    RGB = RGB if norm_range else [((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB]
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def FLog(
    RGB: Triplet,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and log-encoded F-Log values \
        This is the Fujifilm F-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - Fujifilm, "F-Log Data Sheet" Ver.1.2: https://dl.fujifilm-x.com/technical-data/F-Log_DataSheet_E_Ver.1.2.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = (2 ** depth) - 1

    a, b, c, d, _e, f = 0.555556, 0.009468, 0.344676, 0.790453, 8.735631, 0.092864

    if decode:  # Decoding: inverse OETF
        RGB = [i if norm_range else ((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB]
        RGB = [(i - f) / _e if i < 0.100537775223865 else (10 ** ((i - d) / c)) / a - b / a for i in RGB]

        return tuple(RGB) if reflection else tuple(i / 0.9 for i in RGB)

    RGB = RGB if reflection else [i * 0.9 for i in RGB]

    # Encoding: OETF
    RGB = [_e * i + f if i < 0.00089 else c * log10(a * i + b) + d for i in RGB]
    RGB = RGB if norm_range else [((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB]
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def NLog(
    RGB: Triplet,
    reflection: bool = True,
    decode: bool = False,
    depth: int = 10,
    norm_range: bool = True,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and log-encoded N-Log values \
        This is the Nikon N-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `reflection` (bool): Whether the light level to a camera is reflection. Defaults to True.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `norm_range` (bool, optional): Whether the RGB values are encoded as normalised code values.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - http://download.nikonimglib.com/archive3/hDCmK00m9JDI03RPruD74xpoU905/N-Log_Specification_(En)01.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    mult = 2 ** (depth - 8)
    scope = 16 * mult, 235 * mult
    max_value = (2 ** depth) - 1

    a, b, c, d = 650 / 1023, 0.0075, 150 / 1023, 619 / 1023

    if decode:  # Decoding: inverse OETF
        RGB = [i if norm_range else ((scope[1] - scope[0]) * i + scope[0]) / max_value for i in RGB]
        RGB = [(i / a) ** 3 - b if i < 452 / 1023 else exp((i - d) / c) for i in RGB]

        return tuple(RGB) if reflection else tuple(i / 0.9 for i in RGB)

    RGB = RGB if reflection else [i * 0.9 for i in RGB]
    # Encoding: OETF. The cube root keeps the sign, since ** gives a complex number for a negative base
    RGB = [a * copysign(abs(i + b) ** (1/3), i + b) if i < 0.328 else c * log(i) + d for i in RGB]
    RGB = RGB if norm_range else [((i * max_value) - scope[0]) / (scope[1] - scope[0]) for i in RGB]
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def DJI_DLog(RGB: Triplet, decode: bool = False, depth: int = 10, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and log-encoded DJI D-Log values \
        This is the DJI D-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://dl.djicdn.com/downloads/zenmuse+x7/20171010/D-Log_D-Gamut_Whitepaper.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    slope, offset, cut = 0.256663, 0.584555, 0.0078
    if decode:  # Linearize / Decoding
        # The white paper rounds the inverse to 10 ** (3.89616 y - 2.27752), with the breakpoint 0.14.
        # These are computed from the encoding instead, so that decoding is its exact inverse.
        encoded_cut = log10(cut * 0.9892 + 0.0108) * slope + offset
        return tuple((10 ** ((i - offset) / slope) - 0.0108) / 0.9892 if i > encoded_cut else (i - 0.0929) / 6.025
                     for i in RGB)
    # Encoding
    RGB = (log10(i * 0.9892 + 0.0108) * slope + offset if i > cut else 6.025 * i + 0.0929 for i in RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def FilmLight_TLog(
    RGB: Triplet,
    w: int = 128,
    g: int = 16,
    o: float = 0.075,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and log-encoded FilmLight T-Log values \
        This is the FilmLight T-Log logarithmic encoding of a working color space and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `w` (int, optional): x value for y = 1.0. Defaults to 128.
        `g` (int, optional): The gradient at x = 0. Defaults to 16.
        `o` (float, optional): y value for x = 0.0. Defaults to 0.075.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    T-Log, a cineon driven log tone-curve developed by FilmLight.
    The colour space is designed to be used as Working Colour Space.

    #### I don't have an exact solution but the formula for b gives an approximation. \
        The gradient is not g, but should be within a few percent for most sensible values of (w*g).

    FilmLight publishes no document with the formula. The values match colour-science 0.4.7, which cites a \
        private discussion with FilmLight (2018).

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - colour-science 0.4.7, FilmLight T-Log: \
            https://github.com/colour-science/colour/blob/v0.4.7/colour/models/rgb/transfer_functions/filmlight_t_log.py
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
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
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ARRI_LogC3(
    RGB: Triplet,
    firmware: int = 3,
    linear: bool = True,
    EI: int = 800,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and ARRI LogC3 values \
        This is the ARRI LogC3 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `firmware` (int, optional): Alexa firmware version. Either 2 ("SUP 2.x") or 3 ("SUP 3.x"). Defaults to 3.
        `linear` (bool, optional): Conversion method. Either True ("Linear Scene Exposure Factor") or \
                                                False ("Normalised Sensor Signal"). Defaults to True.
        `EI` (int, optional): Exposure index. One of (160, 200, 250, 320, 400, 500, 640, 800, 1000, 1280, 1600). Defaults to 800.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values [10 or 12]. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - ARRI, "ALEXA Log C Curve - Usage in VFX", 2017: \
            https://www.arri.com/resource/blob/31918/66f56e6abb6e5b6553929edf9aa7483e/2017-03-alexa-logc-curve-in-vfx-data.pdf
        - The 2012 edition, the last one with SUP 2.x: \
            https://drive.google.com/open?id=1t73fAG_QpV7hJxoQPYZDWvOojYkYDgvn
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    method = {True: "Linear Scene Exposure Factor", False: "Normalised Sensor Signal"}
    tables = DATA_ALEXA_LOG_C_CURVE_CONVERSION
    if firmware not in tables:
        raise ValueError(f"Firmware version can only be one of {tuple(sorted(tables))}!")
    curve_table = tables[firmware][method[linear]]
    if EI not in curve_table:
        raise ValueError(f"Exposure index can only be one of {tuple(sorted(curve_table))}!")

    cut, a, b, c, d, _e, f, _ = curve_table[EI]

    if decode:  # Decoding: inverse OETF
        return tuple((10 ** ((i - d) / c) - b) / a if i > _e * cut + f else (i - f) / _e for i in RGB)

    # Encoding: OETF
    RGB = (c * log10(a * i + b) + d if i > cut else _e * i + f for i in RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ARRI_LogC4(RGB: Triplet, decode: bool = False, depth: int = 12, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and ARRI LogC4 values \
        This is the ARRI LogC4 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values [10 or 12]. Defaults to 12-bit (range 0-4095)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://www.arri.com/resource/blob/278790/bea879ac0d041a925bed27a096ab3ec2/2022-05-arri-logc4-specification-data.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)

    a = (2**18 - 16) / 117.45
    b = (1023 - 95) / 1023
    c = 95 / 1023
    s = (7 * log(2) * 2 ** (7 - 14 * c / b)) / (a * b)
    t = (2 ** (14 * (-c / b) + 6) - 64) / a

    if decode:  # Decoding: inverse OETF
        return tuple(i * s + t if i < 0 else (2 ** (14 * ((i - c) / b) + 6) - 64) / a for i in RGB)

    # Encoding: OETF
    RGB = ((i - t) / s if i < t else (log2(a * i + 64) - 6) / 14 * b + c for i in RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def REDlog(
    RGB: Triplet,
    black_offset: float = REDLOG_BLACK_OFFSET,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and Red Log values \
        This is the REDlog opto-electronic transfer function (OETF) and its inverse.
    #### This is an older RED curve, different from Cineon. For Cineon, use `REDlogFilm`

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `black_offset` (float, optional): Black offset. Defaults to ~0.009955041
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    No RED document with the formula was found. The values match colour-science 0.4.7, which cites the OCIO \
        nuke-default config (Sony Imageworks, 2012).

    Below linear 0 the curve continues as a straight line with its slope at 0, and decoding below \
        the code of 0 inverts that line. The published formula stops a little below linear 0. The \
        line is this library's extension (RED's Log3G10 version 3 has one too), so colors outside \
        the gamut stay exact with `Gamut.KEEP`.

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - The OCIO nuke-default config, Sony Imageworks, 2012: \
            https://github.com/imageworks/OpenColorIO-Configs/blob/master/nuke-default/make.py
        - colour-science 0.4.7, the RED curves: \
            https://github.com/colour-science/colour/blob/v0.4.7/colour/models/rgb/transfer_functions/red.py
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    # The code of linear 0 and the curve's slope there, for the straight line below 0. The published
    # formula only reaches linear -black_offset / (1 - black_offset), where log10 gets 0.
    black = (1023 + 511 * log10(black_offset)) / 1023
    gradient = 511 * (1 - black_offset) / (1023 * log(10) * black_offset)

    if decode:  # Decoding: inverse OETF
        # Encoded V to linear L: L = (10 ** ((1023 * V - 1023) / 511) - black_offset) / (1 - black_offset)
        return tuple(((10 ** ((1023 * i - 1023) / 511)) - black_offset) / (1 - black_offset) if i >= black
                     else (i - black) / gradient for i in RGB)

    # Encoding: OETF. Linear L to encoded V: V = (1023 + 511 * log10(L * (1 - black_offset) + black_offset)) / 1023
    RGB = ((1023 + 511 * log10(i * (1 - black_offset) + black_offset)) / 1023 if i >= 0 else black + gradient * i
           for i in RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def REDlogFilm(
    RGB: Triplet,
    black_offset: float = REDLOGFILM_BLACK_OFFSET,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and Red Log Film values \
        This is the REDlogFilm opto-electronic transfer function (OETF) and its inverse.
    #### This is the same curve as Cineon log

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `black_offset` (float, optional): Black offset. Defaults to ~0.01079775
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    No RED document with the formula was found. The values match colour-science 0.4.7, which cites the OCIO \
        nuke-default config (Sony Imageworks, 2012).

    The formula is defined for 10-bit codes. Other depths scale the 0-1 value, as OCIO and colour-science do, \
        so linear 1 is 2742 at 12 bits and 43882 at 16 bits. Other methods exist: some programs shift the \
        10-bit codes (linear 1 at 2740 and 43840), which decode here about 0.4-0.5% low at linear 1, and \
        ADX16 keeps a fixed density per code instead.

    Below linear 0 the curve continues as a straight line with its slope at 0, and decoding below the code of 0 \
        inverts that line. The published formula stops a little below linear 0. The line is \
        this library's extension (RED's Log3G10 version 3 has one too), so colors outside the gamut stay exact \
        with `Gamut.KEEP`.

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - The OCIO nuke-default config, Sony Imageworks, 2012: \
            https://github.com/imageworks/OpenColorIO-Configs/blob/master/nuke-default/make.py
        - colour-science 0.4.7, the RED curves: \
            https://github.com/colour-science/colour/blob/v0.4.7/colour/models/rgb/transfer_functions/red.py
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    # The code of linear 0 and the curve's slope there, for the straight line below 0. The published formula
    # only reaches linear -black_offset / (1 - black_offset), where log10 gets 0.
    black = (685 + 300 * log10(black_offset)) / 1023
    gradient = 300 * (1 - black_offset) / (1023 * log(10) * black_offset)

    if decode:  # Decoding: inverse OETF
        # Encoded V to linear L: L = (10 ** ((1023 * V - 685) / 300) - black_offset) / (1 - black_offset)
        return tuple((10 ** ((1023 * i - 685) / 300) - black_offset) / (1 - black_offset) if i >= black
                     else (i - black) / gradient for i in RGB)

    # Encoding: OETF. Linear L to encoded V: V = (685 + 300 * log10(L * (1 - black_offset) + black_offset)) / 1023
    RGB = ((685 + 300 * log10(i * (1 - black_offset) + black_offset)) / 1023 if i >= 0 else black + gradient * i
           for i in RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def Log3G10(RGB: Triplet, method: int = 3, decode: bool = False, depth: int = 10, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and Log3G10 values \
        This is the RED Log3G10 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `method` (int, optional): Computation method. Either 1, 2 or 3 (version). Defaults to 3.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value \
            outside 0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    -   The *Log3G10* *v1* log encoding curve is the one used in \
        *REDCINE-X Beta 42*. *Resolve 12.5.2* also uses the *v1* curve. *RED* \
        is planning to use the *Log3G10* *v2* log encoding curve in the release \
        version of the *RED SDK*.
    -   The intent of the *Log3G10* *v1* log encoding curve is that zero maps \
        to zero, 0.18 maps to 1/3, and 10 stops above 0.18 maps to 1.0. \
        The name indicates this in a similar way to the naming conventions of \
        *Sony HyperGamma* curves.

        The constants used in the functions do not in fact quite hit these \
            values, but rather than use corrected constants, the functions here \
            use the official *RED* values, in order to match the output of the \
            *RED SDK*.

        Methods 2 and 3 usually give the same results!

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://www.red.com/download/white-paper-on-redwidegamutrgb-and-log3g10
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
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
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def Log3G12(RGB: Triplet, decode: bool = False, depth: int = 10, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and Log3G12 values \
        This is the RED Log3G12 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    RED publishes no document with the formula: its Log3G10 white paper doesn't cover Log3G12. The \
        values match colour-science 0.4.7, which cites a private discussion with RED (2016).

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - colour-science 0.4.7, the RED curves: \
            https://github.com/colour-science/colour/blob/v0.4.7/colour/models/rgb/transfer_functions/red.py
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    if decode:  # Decoding: inverse OETF
        return tuple(copysign(1, i) * (10.0 ** (abs(i) / 0.184904) - 1) / 347.189667 for i in RGB)

    # Encoding: OETF
    RGB = (copysign(1, i) * 0.184904 * log10((abs(i) * 347.189667) + 1) for i in RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ACEScc(RGB: Triplet, decode: bool = False, depth: int = 10, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and ACEScc values \
        This is the ACEScc logarithmic encoding of ACES data, for use in color grading.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - http://j.mp/S-2014-003
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    if decode:  # Decoding: log to linear
        res = [(2 ** (i * 17.52 - 9.72) - 2** - 16) * 2 if i < (9.72 - 15) / 17.52 else 2 ** (i * 17.52 - 9.72) for i in RGB]
        return tuple(res[i] if k < (log2(65504) + 9.72) / 17.52 else 65504.0 for i, k in enumerate(RGB))

    # Encoding: linear to log
    res = [(log2(2** - 16) + 9.72) / 17.52 if i < 0 else (log2(2** - 16 + i * 0.5) + 9.72) / 17.52 for i in RGB]
    RGB = (res[i] if k < 2** - 15 else (log2(k) + 9.72) / 17.52 for i, k in enumerate(RGB))
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ACEScct(RGB: Triplet, decode: bool = False, depth: int = 10, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and ACEScct values \
        This is the ACEScct logarithmic encoding of ACES data, for use in color grading.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - http://j.mp/S-2016-001
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    A = 10.5402377416545
    B = 0.0729055341958355

    if decode:  # Decoding: log to linear
        return tuple(2 ** (i * 17.52 - 9.72) if i > 0.155251141552511 else (i - B) / A for i in RGB)

    # Encoding: linear to log
    RGB = ((log2(i) + 9.72) / 17.52 if i > 0.0078125 else A * i + B for i in RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ACESproxy(RGB: Triplet, decode: bool = False, depth: int = 10, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and ACESproxy values \
        This is the ACESproxy integer logarithmic encoding of ACES data, for on-set preview.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values [10 or 12]. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - http://j.mp/S-2013-001
    """
    depth = inputs.check_depth(depth, allowed=(10, 12))
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    max_value = (2 ** depth) - 1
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
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def Protune(RGB: Triplet, decode: bool = False, depth: int = 10, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and Protune values \
        This is the GoPro Protune opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values [10 or 12]. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    GoPro publishes no document with the formula. The values match colour-science 0.4.7, which cites GoPro's \
        OCIO config (2016).

    Below 0 the curve continues as a straight line with its slope at 0, in both directions. The published \
        formula only reaches -1/112. The line is this library's extension (RED's Log3G10 version 3 \
        has one too), so colors outside the gamut stay exact with `Gamut.KEEP`.

    ### Returns:
        HexOrTuple: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - GoPro's OCIO config, 2016: \
            https://github.com/hpd/OpenColorIO-Configs/blob/master/aces_1.0.3/python/aces_ocio/colorspaces/gopro.py
        - colour-science 0.4.7, Protune: \
            https://github.com/colour-science/colour/blob/v0.4.7/colour/models/rgb/transfer_functions/gopro.py
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    # Linear 0 encodes to 0, and the curve's slope there, 112 / ln(113), gives the straight line below 0
    gradient = 112 / log(113)

    if decode:  # Decoding: inverse OETF, encoded V to linear L: L = (113 ** V - 1) / 112
        return tuple((113**i - 1) / 112 if i >= 0 else i / gradient for i in RGB)
    # Encoding: OETF, linear L to encoded V: V = ln(1 + 112 * L) / ln(113)
    RGB = (log1p(i * 112) / log(113) if i >= 0 else i * gradient for i in RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def SMPTE_240M(
    RGB: Triplet,
    decode: bool = False,
    depth: int = 8,
    negatives = Negatives.MIRROR,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and SMPTE240M values \
        This is the SMPTE 240M opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            Defaults to MIRROR.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - http://car.france3.mars.free.fr/HD/INA-%2026%20jan%2006/SMPTE%20normes%20et%20confs/s240m.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)

    if decode:  # Decoding: inverse OETF; 0.0913 = SMPTE_240M((0.0228, 0.0228, 0.0228))[0]
        return curves.apply_curve(
            RGB, lambda V: V / 4. if V < 0.0913 else ((V + 0.1115) / 1.1115) ** (1 / 0.45), negatives)

    # Encoding: OETF
    RGB = curves.apply_curve(RGB, lambda L: 4. * L if L < 0.0228 else 1.1115 * (L** 0.45) - 0.1115, negatives)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def linear(RGB: Triplet, decode: bool = False, depth: int = 8, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Identity transfer function for color spaces with linear encoding (no transfer function)

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, the values as floats. They can exceed 1 in scene-referred \
            spaces like ACES2065-1. When encoding, the same values in the form set by `output`
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    if decode:
        return tuple(RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def scRGB(RGB: Triplet, decode: bool = False, depth: int = 16, output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between linear and encoded scRGB values \
        This is the 16-bit encoding of scRGB (IEC 61966-2-2), which is linear: a code is 8192 x + 4096, so the \
        codes 0-65535 hold linear values from -0.5 to 7.4999, with white (1.0) at 12288.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted: encoded values as 16-bit codes or floats in range \
            0-1 (the codes divided by 65535), linear values as floats
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the encoded values. Only 16 is allowed, the only depth the \
            standard defines. Defaults to 16.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with 65535 as \
            the largest value. `ROUND` and `DIRECT` aren't clamped: a linear value outside -0.5 to 7.4999 gives \
            a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        ValueError: If `depth` isn't 16
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-65535

    ### Returns:
        HexOrTuple: When decoding, linear values as floats in range -0.5 to 7.4999. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - IEC 61966-2-2:2003, 4.2 and 4.3, read in the free preview: \
            https://cdn.standards.iteh.ai/samples/35876/24e0310d04e54233abf5d067e49a8eb7/IEC-61966-2-2-2003.pdf
    """
    depth = inputs.check_depth(depth, allowed=(16,))
    max_value = (2 ** depth) - 1
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)

    # The standard's codes are 8192 x + 4096; the values here are those codes divided by 65535
    if decode:
        return tuple(i * max_value / 8192 - 0.5 for i in RGB)
    RGB = ((i + 0.5) * 8192 / max_value for i in RGB)
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def gamma_function(
    RGB: Triplet,
    gamma: int | float,
    decode: bool = False,
    depth: int = 8,
    negatives = Negatives.MIRROR,
    output = RGBOut.NORMALIZED) -> HexOrTuple:
    """### Converts between Linear and Gamma-corrected RGB values. \
        This is a pure power-law transfer function. Decoding raises the values to the power `gamma`, which is \
        the electro-optical transfer function (EOTF) of spaces like Adobe RGB, and encoding applies its inverse.

    ### Args:
        `RGB` (Triplet): The R, G, B values to be converted
        `gamma` (int | float): The gamma exponent of the RGB value's color space.
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            The curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - Adobe RGB (1998) Color Image Encoding, 4.3.1, a pure power curve: \
            https://www.adobe.com/digitalimag/pdfs/AdobeRGB1998.pdf
    """
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    if decode:  # Linearize, encoded V to linear L: L = V ** gamma
        return curves.apply_curve(RGB, lambda i: i ** gamma, negatives, False)
    # Apply gamma, linear L to encoded V: V = L ** (1 / gamma)
    RGB = curves.apply_curve(RGB, lambda i: i ** (1 / gamma), negatives, False)
    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, clamp=False, output=output)
