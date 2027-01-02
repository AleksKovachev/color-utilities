"""The logarithmic transfer functions of cameras and grading systems"""
# pylint: disable=invalid-name
from numpy import ndarray

from .._internal import arrays, inputs, outputs
from .._kernels.transfer_functions import checks
from .._kernels.transfer_functions import camera as camera_kernels
# The kernels hold the constants, next to the formulas that use them
from .._kernels.transfer_functions.camera import REDLOG_BLACK_OFFSET, REDLOGFILM_BLACK_OFFSET
from ..options import RGBOut
from ..types import Triplet, HexOrTuple

__all__ = [
    "BlackmagicFilmGen5", "DaVinciIntermediate", "SLog", "SLog2", "SLog3", "VLog", "FLog", "NLog",
    "DJI_DLog", "FilmLight_TLog", "ARRI_LogC3", "ARRI_LogC4", "REDlog", "REDlogFilm", "Log3G10",
    "Log3G12", "Protune", "REDLOG_BLACK_OFFSET", "REDLOGFILM_BLACK_OFFSET"]


def BlackmagicFilmGen5(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 12,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Converts between Linear and log-encoded Blackmagic Film Gen 5 values \
        This is the Blackmagic Film Gen 5 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 12-bit (range 0-4095)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, so they can \
            exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - Blackmagic Design, "Blackmagic Generation 5 Color Science", Technical Reference, May 2021: \
            https://drive.google.com/file/d/1FF5WO2nvI9GEWb4_EntrBoV9ZIuFToZd/view
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(BlackmagicFilmGen5, RGB, decode=decode, depth=depth, output=output)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.BlackmagicFilmGen5(RGB, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def DaVinciIntermediate(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Converts between Linear and log-encoded DaVinci Intermediate values \
        This is the DaVinci Intermediate opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://documents.blackmagicdesign.com/InformationNotes/DaVinci_Resolve_17_Wide_Gamut_Intermediate.pdf?_v=1607414410000
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(DaVinciIntermediate, RGB, decode=decode, depth=depth, output=output)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.DaVinciIntermediate(RGB, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def SLog(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> HexOrTuple | ndarray:
    """### Converts between Linear and log-encoded S-Log values \
        This is the Sony S-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `reflection` (bool, optional): What linear 1 is: True makes it an ideal white that reflects all light, so \
            a 90% reflecting white is 0.9. False makes it the 90% white itself. Defaults to True.
        `norm_range` (bool, optional): The scale of the encoded values. True divides the code by the largest one \
            (1023 at 10 bits). False puts 0 and 1 at the black and the white of the legal range (the codes 64 \
            and 940 at 10 bits). Defaults to True.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - Sony, "S-Log2 Technical Paper" V1.0, 2012, with S-Log and S-Log2 and their 10-bit codes: \
            https://drive.google.com/file/d/1Q1RYri6BaxtYYxX0D4zVD6lAmbwmgikc/view?usp=sharing
        - Sony, "S-Log Whitepaper" revision 1.110, 2008, in Japanese: \
            https://www.sony.jp/hdcam-sr/whats/pdf/SonyLogWhitepaperJpn1110.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            SLog, RGB, decode=decode, depth=depth, output=output, reflection=reflection, norm_range=norm_range)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.SLog(RGB, reflection=reflection, decode=decode, depth=depth, norm_range=norm_range)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def SLog2(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> HexOrTuple | ndarray:
    """### Converts between Linear and log-encoded S-Log2 values \
        This is the Sony S-Log2 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `reflection` (bool, optional): What linear 1 is: True makes it an ideal white that reflects all light, so \
            a 90% reflecting white is 0.9. False makes it the 90% white itself. Defaults to True.
        `norm_range` (bool, optional): The scale of the encoded values. True divides the code by the largest one \
            (1023 at 10 bits). False puts 0 and 1 at the black and the white of the legal range (the codes 64 \
            and 940 at 10 bits). Defaults to True.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - Sony, "S-Log2 Technical Paper" V1.0, 2012, with S-Log and S-Log2 and their 10-bit codes: \
            https://drive.google.com/file/d/1Q1RYri6BaxtYYxX0D4zVD6lAmbwmgikc/view?usp=sharing
        - Sony, "S-Log Whitepaper" revision 1.110, 2008, in Japanese: \
            https://www.sony.jp/hdcam-sr/whats/pdf/SonyLogWhitepaperJpn1110.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            SLog2, RGB, decode=decode, depth=depth, output=output, reflection=reflection, norm_range=norm_range)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.SLog2(RGB, reflection=reflection, decode=decode, depth=depth, norm_range=norm_range)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def SLog3(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> HexOrTuple | ndarray:
    """### Converts between Linear and log-encoded S-Log3 values \
        This is the Sony S-Log3 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `reflection` (bool, optional): What linear 1 is: True makes it an ideal white that reflects all light, so \
            a 90% reflecting white is 0.9. False makes it the 90% white itself. Defaults to True.
        `norm_range` (bool, optional): The scale of the encoded values. True divides the code by the largest one \
            (1023 at 10 bits). False puts 0 and 1 at the black and the white of the legal range (the codes 64 \
            and 940 at 10 bits). Defaults to True.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - http://www.starcentral.ca/forums/TechnicalSummary_for_S-Gamut3Cine_S-Gamut3_S-Log3_V1_00.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            SLog3, RGB, decode=decode, depth=depth, output=output, reflection=reflection, norm_range=norm_range)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.SLog3(RGB, reflection=reflection, decode=decode, depth=depth, norm_range=norm_range)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def VLog(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> HexOrTuple | ndarray:
    """### Converts between Linear and log-encoded V-Log values \
        This is the Panasonic V-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `reflection` (bool, optional): What linear 1 is: True makes it an ideal white that reflects all light, so \
            a 90% reflecting white is 0.9. False makes it the 90% white itself. Defaults to True.
        `norm_range` (bool, optional): The scale of the encoded values. True divides the code by the largest one \
            (1023 at 10 bits). False puts 0 and 1 at the black and the white of the legal range (the codes 64 \
            and 940 at 10 bits). Defaults to True.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://pro-av.panasonic.net/en/cinema_camera_varicam_eva/support/pdf/VARICAM_V-Log_V-Gamut.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            VLog, RGB, decode=decode, depth=depth, output=output, reflection=reflection, norm_range=norm_range)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.VLog(RGB, reflection=reflection, decode=decode, depth=depth, norm_range=norm_range)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def FLog(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> HexOrTuple | ndarray:
    """### Converts between Linear and log-encoded F-Log values \
        This is the Fujifilm F-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `reflection` (bool, optional): What linear 1 is: True makes it an ideal white that reflects all light, so \
            a 90% reflecting white is 0.9. False makes it the 90% white itself. Defaults to True.
        `norm_range` (bool, optional): The scale of the encoded values. True divides the code by the largest one \
            (1023 at 10 bits). False puts 0 and 1 at the black and the white of the legal range (the codes 64 \
            and 940 at 10 bits). Defaults to True.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - Fujifilm, "F-Log Data Sheet" Ver.1.2: https://dl.fujifilm-x.com/technical-data/F-Log_DataSheet_E_Ver.1.2.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            FLog, RGB, decode=decode, depth=depth, output=output, reflection=reflection, norm_range=norm_range)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.FLog(RGB, reflection=reflection, decode=decode, depth=depth, norm_range=norm_range)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def NLog(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    reflection: bool = True,
    norm_range: bool = True) -> HexOrTuple | ndarray:
    """### Converts between Linear and log-encoded N-Log values \
        This is the Nikon N-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `reflection` (bool, optional): What linear 1 is: True makes it an ideal white that reflects all light, so \
            a 90% reflecting white is 0.9. False makes it the 90% white itself. Defaults to True.
        `norm_range` (bool, optional): The scale of the encoded values. True divides the code by the largest one \
            (1023 at 10 bits). False puts 0 and 1 at the black and the white of the legal range (the codes 64 \
            and 940 at 10 bits). Defaults to True.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - http://download.nikonimglib.com/archive3/hDCmK00m9JDI03RPruD74xpoU905/N-Log_Specification_(En)01.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            NLog, RGB, decode=decode, depth=depth, output=output, reflection=reflection, norm_range=norm_range)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.NLog(RGB, reflection=reflection, decode=decode, depth=depth, norm_range=norm_range)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def DJI_DLog(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Converts between Linear and log-encoded DJI D-Log values \
        This is the DJI D-Log opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://dl.djicdn.com/downloads/zenmuse+x7/20171010/D-Log_D-Gamut_Whitepaper.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(DJI_DLog, RGB, decode=decode, depth=depth, output=output)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.DJI_DLog(RGB, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def FilmLight_TLog(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    w: int = 128,
    g: int = 16,
    o: float = 0.075) -> HexOrTuple | ndarray:
    """### Converts between Linear and log-encoded FilmLight T-Log values \
        This is the FilmLight T-Log logarithmic encoding of a working color space and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `w` (int, optional): x value for y = 1.0, above 0. `w` x `g` must be above 0.5627, where the formula of the \
            curve stops working. Defaults to 128.
        `g` (int, optional): The gradient at x = 0, above 0. Defaults to 16.
        `o` (float, optional): y value for x = 0.0, 0 or more and below 1. Defaults to 0.075.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If `w`, `g` or `o` is outside its range, or encoding to hex/hexp and an encoded value is \
            outside 0-(2^depth - 1)

    T-Log is a logarithmic curve based on Cineon, for a working color space. The formula is an approximation: the \
        gradient at x = 0 isn't exactly `g`, but within a few percent of it for most sensible values of `w` x `g`.

    FilmLight publishes no document with the formula. The values match colour-science 0.4.7, which cites a \
        private discussion with FilmLight (2018).

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - colour-science 0.4.7, FilmLight T-Log: \
            https://github.com/colour-science/colour/blob/v0.4.7/colour/models/rgb/transfer_functions/filmlight_t_log.py
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            FilmLight_TLog, RGB, decode=decode, depth=depth, output=output, w=w, g=g, o=o)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    checks.check_TLog(w, g, o)
    RGB = camera_kernels.FilmLight_TLog(RGB, w=w, g=g, o=o, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ARRI_LogC3(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    firmware: int = 3,
    linear: bool = True,
    EI: int = 800) -> HexOrTuple | ndarray:
    """### Converts between Linear and ARRI LogC3 values \
        This is the ARRI LogC3 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `firmware` (int, optional): Alexa firmware version. Either 2 ("SUP 2.x") or 3 ("SUP 3.x"). Defaults to 3.
        `linear` (bool, optional): Conversion method. Either True ("Linear Scene Exposure Factor") or \
                                                False ("Normalised Sensor Signal"). Defaults to True.
        `EI` (int, optional): Exposure index. One of (160, 200, 250, 320, 400, 500, 640, 800, 1000, 1280, 1600). Defaults to 800.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If `firmware` or `EI` isn't one of the above, or encoding to hex/hexp and an encoded value is \
            outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - ARRI, "ALEXA Log C Curve - Usage in VFX", 2017: \
            https://www.arri.com/resource/blob/31918/66f56e6abb6e5b6553929edf9aa7483e/2017-03-alexa-logc-curve-in-vfx-data.pdf
        - The 2012 edition, the last one with SUP 2.x: \
            https://drive.google.com/open?id=1t73fAG_QpV7hJxoQPYZDWvOojYkYDgvn
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            ARRI_LogC3, RGB, decode=decode, depth=depth, output=output, firmware=firmware, linear=linear, EI=EI)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    checks.check_LogC3(firmware, EI)
    RGB = camera_kernels.ARRI_LogC3(RGB, firmware=firmware, linear=linear, EI=EI, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ARRI_LogC4(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 12,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Converts between Linear and ARRI LogC4 values \
        This is the ARRI LogC4 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 12-bit (range 0-4095)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://www.arri.com/resource/blob/278790/bea879ac0d041a925bed27a096ab3ec2/2022-05-arri-logc4-specification-data.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(ARRI_LogC4, RGB, decode=decode, depth=depth, output=output)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.ARRI_LogC4(RGB, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def REDlog(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    black_offset: float = REDLOG_BLACK_OFFSET) -> HexOrTuple | ndarray:
    """### Converts between Linear and Red Log values \
        This is the REDlog opto-electronic transfer function (OETF) and its inverse.
    #### This is an older RED curve, different from Cineon. For Cineon, use `REDlogFilm`

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `black_offset` (float, optional): Black offset, above 0 and below 1. Defaults to ~0.009955041

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If `black_offset` isn't above 0 and below 1, or encoding to hex/hexp and an encoded value is \
            outside 0-(2^depth - 1)

    No RED document with the formula was found. The values match colour-science 0.4.7, which cites the OCIO \
        nuke-default config (Sony Imageworks, 2012).

    Below linear 0 the curve continues as a straight line with its slope at 0, and decoding below \
        the code of 0 inverts that line. The published formula stops a little below linear 0. The \
        line is this library's extension (RED's Log3G10 version 3 has one too), so colors outside \
        the gamut stay exact with `Gamut.KEEP`.

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - The OCIO nuke-default config, Sony Imageworks, 2012: \
            https://github.com/imageworks/OpenColorIO-Configs/blob/master/nuke-default/make.py
        - colour-science 0.4.7, the RED curves: \
            https://github.com/colour-science/colour/blob/v0.4.7/colour/models/rgb/transfer_functions/red.py
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            REDlog, RGB, decode=decode, depth=depth, output=output, black_offset=black_offset)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    checks.check_black_offset(black_offset)
    RGB = camera_kernels.REDlog(RGB, black_offset=black_offset, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def REDlogFilm(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    black_offset: float = REDLOGFILM_BLACK_OFFSET) -> HexOrTuple | ndarray:
    """### Converts between Linear and Red Log Film values \
        This is the REDlogFilm opto-electronic transfer function (OETF) and its inverse.
    #### This is the same curve as Cineon log

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `black_offset` (float, optional): Black offset, above 0 and below 1. Defaults to ~0.01079775

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If `black_offset` isn't above 0 and below 1, or encoding to hex/hexp and an encoded value is \
            outside 0-(2^depth - 1)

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
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - The OCIO nuke-default config, Sony Imageworks, 2012: \
            https://github.com/imageworks/OpenColorIO-Configs/blob/master/nuke-default/make.py
        - colour-science 0.4.7, the RED curves: \
            https://github.com/colour-science/colour/blob/v0.4.7/colour/models/rgb/transfer_functions/red.py
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            REDlogFilm, RGB, decode=decode, depth=depth, output=output, black_offset=black_offset)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    checks.check_black_offset(black_offset)
    RGB = camera_kernels.REDlogFilm(RGB, black_offset=black_offset, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def Log3G10(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    method: int = 3) -> HexOrTuple | ndarray:
    """### Converts between Linear and Log3G10 values \
        This is the RED Log3G10 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value \
            outside 0-1 gives a value outside their range, or an error for `ROUND` with an array. \
            Defaults to RGBOut.NORMALIZED.
        `method` (int, optional): Computation method. Either 1, 2 or 3 (version). Defaults to 3.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If `method` isn't 1, 2 or 3, or encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    The methods are the versions of RED's curve. Version 1 is the one of REDCINE-X PRO Beta 42 and \
        Resolve 12.5.2. It was made to encode 0 to 0, 0.18 to 1/3, and 10 stops above 0.18 to 1, hence its name. \
        Version 2 is moved, so that it encodes -0.01 to 0. Version 3, the one of RED's white paper, is the same with \
        a straight line below that. The constants are RED's own, so those values are met only nearly.

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://www.red.com/download/white-paper-on-redwidegamutrgb-and-log3g10
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(Log3G10, RGB, decode=decode, depth=depth, output=output, method=method)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    checks.check_method(method)
    RGB = camera_kernels.Log3G10(RGB, method=method, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def Log3G12(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Converts between Linear and Log3G12 values \
        This is the RED Log3G12 opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    RED publishes no document with the formula: its Log3G10 white paper doesn't cover Log3G12. The \
        values match colour-science 0.4.7, which cites a private discussion with RED (2016).

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - colour-science 0.4.7, the RED curves: \
            https://github.com/colour-science/colour/blob/v0.4.7/colour/models/rgb/transfer_functions/red.py
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(Log3G12, RGB, decode=decode, depth=depth, output=output)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.Log3G12(RGB, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def Protune(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Converts between Linear and Protune values \
        This is the GoPro Protune opto-electronic transfer function (OETF) and its inverse.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    GoPro publishes no document with the formula. The values match colour-science 0.4.7, which cites GoPro's \
        OCIO config (2016).

    Below 0 the curve continues as a straight line with its slope at 0, in both directions. The published \
        formula only reaches -1/112. The line is this library's extension (RED's Log3G10 version 3 \
        has one too), so colors outside the gamut stay exact with `Gamut.KEEP`.

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - GoPro's OCIO config, 2016: \
            https://github.com/hpd/OpenColorIO-Configs/blob/master/aces_1.0.3/python/aces_ocio/colorspaces/gopro.py
        - colour-science 0.4.7, Protune: \
            https://github.com/colour-science/colour/blob/v0.4.7/colour/models/rgb/transfer_functions/gopro.py
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(Protune, RGB, decode=decode, depth=depth, output=output)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = camera_kernels.Protune(RGB, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)
