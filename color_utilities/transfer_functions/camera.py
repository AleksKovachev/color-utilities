"""The logarithmic transfer functions of cameras and grading systems"""
# pylint: disable=invalid-name
from math import log, log2, log10, log1p, copysign, exp
from typing import Final

from .._internal import inputs, outputs
from ..data.arri_logc3 import DATA_ALEXA_LOG_C_CURVE_CONVERSION
from ..options import RGBOut
from ..types import Triplet, HexOrTuple

__all__ = [
    "BlackmagicFilmGen5", "DaVinciIntermediate", "SLog", "SLog2", "SLog3", "VLog", "FLog", "NLog",
    "DJI_DLog", "FilmLight_TLog", "ARRI_LogC3", "ARRI_LogC4", "REDlog", "REDlogFilm", "Log3G10",
    "Log3G12", "Protune", "REDLOG_BLACK_OFFSET", "REDLOGFILM_BLACK_OFFSET"]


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


# RED log black offsets: the linear value of black, which makes linear 0 encode to the black code value.
# REDlog (1023 + 511 * log10): black is code 0 of 1023.
# REDlogFilm (Cineon, 685 + 300 * log10): black is code 95 of 1023.
# Reference: https://github.com/imageworks/OpenColorIO-Configs/blob/master/nuke-default/make.py
REDLOG_BLACK_OFFSET: Final[float] = 10 ** ((0 - 1023) / 511)
REDLOGFILM_BLACK_OFFSET: Final[float] = 10 ** ((95 - 685) / 300)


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
