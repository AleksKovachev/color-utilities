"""The transfer functions of displays, SDR video and computer graphics, the power curve and the linear one"""
# pylint: disable=invalid-name
from numpy import ndarray

from .._internal import arrays, inputs, outputs
from .._kernels.transfer_functions import checks
from .._kernels.transfer_functions import display as display_kernels
# The kernels hold the constants, next to the formulas that use them
from .._kernels.transfer_functions.display import SRGB_ENCODED_THRESHOLD, SRGB_LINEAR_THRESHOLD, SRGB_SLOPE
from ..options import RGBOut, Negatives
from ..types import Triplet, HexOrTuple

__all__ = [
    "SRGB_SLOPE", "SRGB_ENCODED_THRESHOLD", "SRGB_LINEAR_THRESHOLD",
    "sRGB", "Rec709", "Rec2020", "SMPTE_240M", "linear", "scRGB", "gamma_function"]


def sRGB(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 8,
    output = RGBOut.NORMALIZED,
    *,
    pure_gamma: bool = False,
    negatives = Negatives.MIRROR) -> HexOrTuple | ndarray:
    """### Converts between Linear and Gamma-corrected sRGB values. \
        This is the sRGB electro-optical transfer function (EOTF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `pure_gamma` (bool, optional): Use a pure 2.2 power instead of the piecewise sRGB curve. \
            IEC 61966-2-1 defines the piecewise curve, while the 1996 sRGB proposal pairs it with a reference \
            CRT of gamma 2.2, and many displays decode sRGB that way. The two differ mostly in the shadows: \
            0.02 decodes to 0.00155 (piecewise) or 0.00018 (pure 2.2). Defaults to False.
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            With `pure_gamma`, the curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - IEC 61966-2-1, as quoted by the ICC: https://registry.color.org/rgb-registry/files/sRGB.pdf
        - The 1996 sRGB proposal, Stokes et al.: https://www.w3.org/Graphics/Color/sRGB.html
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            sRGB, RGB, decode=decode, depth=depth, output=output, pure_gamma=pure_gamma, negatives=negatives)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    checks.check_negatives(negatives)
    RGB = display_kernels.sRGB(RGB, decode=decode, depth=depth, pure_gamma=pure_gamma, negatives=negatives)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def Rec709(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 8,
    output = RGBOut.NORMALIZED,
    *,
    negatives = Negatives.MIRROR,
    **kwargs) -> HexOrTuple | ndarray:
    """### Converts between Linear and Gamma-corrected Rec. 709 / Rec. 601 values \
        This is the Rec. 709 opto-electronic transfer function (OETF) and its inverse. \
        Rec. 601 defines the same OETF (BT.601-7 item 2.6.4), so this function covers both. \
        With `bt1886=True`, it's the reference display EOTF of ITU-R BT.1886 and its inverse instead.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            With `bt1886`, the curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.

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
        HexOrTuple | ndarray: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1 \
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
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            Rec709, RGB, decode=decode, depth=depth, output=output, negatives=negatives, **kwargs)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    checks.check_BT1886("Rec709", kwargs)
    checks.check_negatives(negatives)
    RGB = display_kernels.Rec709(RGB, decode=decode, depth=depth, negatives=negatives, **kwargs)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def Rec2020(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    negatives = Negatives.MIRROR,
    **kwargs) -> HexOrTuple | ndarray:
    """### Converts between Linear and Gamma-corrected Rec.2020 SDR values \
        This is the Rec. 2020 opto-electronic transfer function (OETF) and its inverse. \
        With `bt1886=True`, it's the reference display EOTF of ITU-R BT.1886 and its inverse instead. \
        For HDR, use PQ (SMPTE ST 2084) or HLG (BT.2100).

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values: 10 or 12. \
            Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            With `bt1886`, the curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.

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
        ValueError: If `depth` isn't 10 or 12
        ValueError: If `LB` is below 0 or `LW` isn't above it, or encoding to hex/hexp and an encoded value is \
            outside 0-(2^depth - 1)

    NOTE: BT.2020-2 names the BT.1886 EOTF as the decoding of the reference monitor, which `bt1886` gives. \
        The inverse OETF gives the light the camera saw instead. BT.2087 converts BT.709 to BT.2020 with \
        approximations of both: a 2.4 power (BT.1886) to keep the colors seen on a display (case #1), and \
        a 2.0 power (the inverse OETF) to match a direct camera output (case #2).

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1 \
            (`LB`-`LW` with `bt1886`). When encoding, the encoded values in the form set by `output`

    ### References:
        - ITU-R BT.2020-2, Table 4, the non-linear transfer function and note 4: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
        - https://en.wikipedia.org/wiki/Rec._2020
        - https://registry.color.org/rgb-registry/bt2020
        - BT.1886: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1886-0-201103-I!!PDF-E.pdf
        - BT.2087: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2087-0-201510-I!!PDF-E.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            Rec2020, RGB, decode=decode, depth=depth, output=output, negatives=negatives, **kwargs)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    inputs.check_depth(depth, allowed=checks.SUPPORTED_DEPTHS["Rec2020"])
    checks.check_BT1886("Rec2020", kwargs)
    checks.check_negatives(negatives)
    RGB = display_kernels.Rec2020(RGB, decode=decode, depth=depth, negatives=negatives, **kwargs)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def SMPTE_240M(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 8,
    output = RGBOut.NORMALIZED,
    *,
    negatives = Negatives.MIRROR) -> HexOrTuple | ndarray:
    """### Converts between Linear and SMPTE240M values \
        This is the SMPTE 240M opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            Defaults to MIRROR.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - http://car.france3.mars.free.fr/HD/INA-%2026%20jan%2006/SMPTE%20normes%20et%20confs/s240m.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            SMPTE_240M, RGB, decode=decode, depth=depth, output=output, negatives=negatives)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    checks.check_negatives(negatives)
    RGB = display_kernels.SMPTE_240M(RGB, decode=decode, depth=depth, negatives=negatives)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def linear(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 8,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Identity transfer function for color spaces with linear encoding (no transfer function)

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, the values as floats. They can exceed 1 in scene-referred \
            spaces like ACES2065-1. When encoding, the same values in the form set by `output`
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(linear, RGB, decode=decode, depth=depth, output=output)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = display_kernels.linear(RGB, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def scRGB(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 16,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Converts between linear and encoded scRGB values \
        This is the 16-bit encoding of scRGB (IEC 61966-2-2), which is linear: a code is 8192 x + 4096, so the \
        codes 0-65535 hold linear values from -0.5 to 7.4999, with white (1.0) at 12288.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted: encoded values as 16-bit codes or floats in range \
            0-1 (the codes divided by 65535), linear values as floats, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the encoded values. Only 16 is allowed, the only depth the \
            standard defines. Defaults to 16.
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with 65535 as \
            the largest value. `ROUND` and `DIRECT` aren't clamped: a linear value outside -0.5 to 7.4999 gives \
            a value outside their range. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        ValueError: If `depth` isn't 16
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-65535

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats in range -0.5 to 7.4999. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - IEC 61966-2-2:2003, 4.2 and 4.3, read in the free preview: \
            https://cdn.standards.iteh.ai/samples/35876/24e0310d04e54233abf5d067e49a8eb7/IEC-61966-2-2-2003.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(scRGB, RGB, decode=decode, depth=depth, output=output)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    inputs.check_depth(depth, allowed=checks.SUPPORTED_DEPTHS["scRGB"])
    RGB = display_kernels.scRGB(RGB, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def gamma_function(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 8,
    output = RGBOut.NORMALIZED,
    *,
    gamma: int | float,
    negatives = Negatives.MIRROR) -> HexOrTuple | ndarray:
    """### Converts between Linear and Gamma-corrected RGB values. \
        This is a pure power-law transfer function. Decoding raises the values to the power `gamma`, which is \
        the electro-optical transfer function (EOTF) of spaces like Adobe RGB, and encoding applies its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `gamma` (int | float): Required, keyword only. The gamma exponent of the RGB value's color space, above 0.
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            The curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If `gamma` isn't a finite number above 0, or encoding to hex/hexp and an encoded value is \
            outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - Adobe RGB (1998) Color Image Encoding, 4.3.1, a pure power curve: \
            https://www.adobe.com/digitalimag/pdfs/AdobeRGB1998.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            gamma_function, RGB, decode=decode, depth=depth, output=output, gamma=gamma, negatives=negatives)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    checks.check_gamma(gamma)
    checks.check_negatives(negatives)
    RGB = display_kernels.gamma_function(RGB, gamma=gamma, decode=decode, depth=depth, negatives=negatives)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)
