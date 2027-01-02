"""The logarithmic transfer functions of ACES: ACEScc, ACEScct and ACESproxy"""
# pylint: disable=invalid-name
from numpy import ndarray

from .._internal import arrays, inputs, outputs
from .._kernels.transfer_functions import checks
from .._kernels.transfer_functions import aces as aces_kernels
from ..options import RGBOut
from ..types import Triplet, HexOrTuple

__all__ = ["ACEScc", "ACEScct", "ACESproxy"]


def ACEScc(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Converts between Linear and ACEScc values \
        This is the ACEScc logarithmic encoding of ACES data, for use in color grading.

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
        - http://j.mp/S-2014-003
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(ACEScc, RGB, decode=decode, depth=depth, output=output)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = aces_kernels.ACEScc(RGB, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ACEScct(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Converts between Linear and ACEScct values \
        This is the ACEScct logarithmic encoding of ACES data, for use in color grading.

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
        - http://j.mp/S-2016-001
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(ACEScct, RGB, decode=decode, depth=depth, output=output)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    RGB = aces_kernels.ACEScct(RGB, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ACESproxy(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Converts between Linear and ACESproxy values \
        This is the ACESproxy integer logarithmic encoding of ACES data, for on-set preview.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values: 10 or 12. \
            Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If `depth` isn't 10 or 12
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, \
            so they can exceed 1. When encoding, the encoded values in the form set by `output`

    ### References:
        - http://j.mp/S-2013-001
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(ACESproxy, RGB, decode=decode, depth=depth, output=output)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    inputs.check_depth(depth, allowed=checks.SUPPORTED_DEPTHS["ACESproxy"])
    RGB = aces_kernels.ACESproxy(RGB, decode=decode, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)
