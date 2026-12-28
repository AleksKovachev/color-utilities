"""The transfer functions of displays, SDR video and computer graphics, the power curve and the linear one"""
# pylint: disable=invalid-name
from typing import Final

from .._internal import curves, inputs, outputs
from ..options import RGBOut, Negatives
from ..types import Triplet, HexOrTuple

__all__ = [
    "SRGB_SLOPE", "SRGB_ENCODED_THRESHOLD", "SRGB_LINEAR_THRESHOLD",
    "sRGB", "Rec709", "Rec2020", "SMPTE_240M", "linear", "scRGB", "gamma_function"]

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
