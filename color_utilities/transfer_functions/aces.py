"""The logarithmic transfer functions of ACES: ACEScc, ACEScct and ACESproxy"""
# pylint: disable=invalid-name
from math import log2

from .._internal import inputs, outputs
from ..constants import RGBOut
from ..types import Triplet, HexOrTuple

__all__ = ["ACEScc", "ACEScct", "ACESproxy"]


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
