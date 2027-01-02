"""The transfer functions of photography and printing: ROMM, RIMM, ERIMM and ECI"""
# pylint: disable=invalid-name
from numpy import ndarray

from .._internal import arrays, inputs, outputs
from .._kernels.transfer_functions import checks
from .._kernels.transfer_functions import photo as photo_kernels
# The kernels hold the constant, next to the formula that uses it
from .._kernels.transfer_functions.photo import ROMM_LINEAR_THRESHOLD
from ..options import RGBOut, Negatives
from ..types import Triplet, HexOrTuple

__all__ = ["ROMM_LINEAR_THRESHOLD", "ROMM", "ECI", "RIMM", "ERIMM"]


def ROMM(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 8,
    output = RGBOut.NORMALIZED,
    *,
    negatives = Negatives.MIRROR) -> HexOrTuple | ndarray:
    """### Converts between Linear and Gamma-corrected ROMM (ProPhoto) values \
        This is the ROMM color component transfer function (CCTF).

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values: 8, 12 or 16. \
            Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            Defaults to MIRROR.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If `depth` isn't 8, 12 or 16
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - https://registry.color.org/rgb-registry/files/ROMMRGB.pdf
        - http://www.photo-lovers.org/pdf/color/romm.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(ROMM, RGB, decode=decode, depth=depth, output=output, negatives=negatives)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    inputs.check_depth(depth, allowed=checks.SUPPORTED_DEPTHS["ROMM"])
    checks.check_negatives(negatives)
    RGB = photo_kernels.ROMM(RGB, decode=decode, depth=depth, negatives=negatives)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ECI(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 8,
    output = RGBOut.NORMALIZED,
    *,
    negatives = Negatives.MIRROR) -> HexOrTuple | ndarray:
    """### Converts between Linear and Gamma-corrected eciRGB v2 values \
        This is the eciRGB v2 color component transfer function (CCTF): the CIE L* lightness curve, scaled to 0-1.

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values: 8 or 16. \
            Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            Defaults to MIRROR.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If `depth` isn't 8 or 16
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats, in range 0-1 for encoded values in range 0-1. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - The eciRGB v2 profile of the ECI: https://eci.org/doku.php?id=en:downloads
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(ECI, RGB, decode=decode, depth=depth, output=output, negatives=negatives)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    inputs.check_depth(depth, allowed=checks.SUPPORTED_DEPTHS["ECI"])
    checks.check_negatives(negatives)
    RGB = photo_kernels.ECI(RGB, decode=decode, depth=depth, negatives=negatives)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def RIMM(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 8,
    output = RGBOut.NORMALIZED,
    *,
    exposure: int = 2) -> HexOrTuple | ndarray:
    """### Converts between Linear and Gamma-corrected RIMM values \
        This is the RIMM color component transfer function (CCTF).

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values: 8, 12 or 16. \
            Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `exposure` (int, optional): Maximum exposure level, 0.018 or more. Defaults to 2.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If `depth` isn't 8, 12 or 16
        ValueError: If `exposure` is below 0.018 or infinite, or encoding to hex/hexp and an encoded value is \
            outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, so they can \
            exceed 1 (up to `exposure`). When encoding, the encoded values in the form set by `output`

    ### References:
        - http://www.photo-lovers.org/pdf/color/romm.pdf
        - https://registry.color.org/rgb-registry/rimmrgb
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(RIMM, RGB, decode=decode, depth=depth, output=output, exposure=exposure)
    # Encoded values must be in range 0-1, linear values can go up to `exposure`
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=(0, 1) if decode else None)
    inputs.check_depth(depth, allowed=checks.SUPPORTED_DEPTHS["RIMM"])
    checks.check_exposure(exposure)
    RGB = photo_kernels.RIMM(RGB, decode=decode, exposure=exposure, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def ERIMM(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 8,
    output = RGBOut.NORMALIZED,
    *,
    exp_min: float = 0.001,
    exp_max: float = 316.2) -> HexOrTuple | ndarray:
    """### Converts between Linear and log-encoded ERIMM values \
        This is the ERIMM color component transfer function (CCTF).

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values: 8, 12 or 16. \
            Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `exp_min` (float, optional): Minimum exposure, above 0. Defaults to 0.001.
        `exp_max` (float, optional): Maximum exposure, at least e (2.71828...) times `exp_min`. Defaults to 316.2.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If `depth` isn't 8, 12 or 16
        ValueError: If `exp_min` isn't above 0 or `exp_max` isn't at least e times as large and finite, or encoding \
            to hex/hexp and an encoded value is outside 0-(2^depth - 1)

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
        HexOrTuple | ndarray: When decoding, linear values as floats. They are scene-referred, so they can \
            exceed 1 (up to `exp_max`). When encoding, the encoded values in the form set by `output`

    ### References:
        - http://www.photo-lovers.org/pdf/color/romm.pdf
        - https://registry.color.org/rgb-registry/erimmrgb
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(
            ERIMM, RGB, decode=decode, depth=depth, output=output, exp_min=exp_min, exp_max=exp_max)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    inputs.check_depth(depth, allowed=checks.SUPPORTED_DEPTHS["ERIMM"])
    checks.check_exposure_range(exp_min, exp_max)
    RGB = photo_kernels.ERIMM(RGB, decode=decode, exp_min=exp_min, exp_max=exp_max, depth=depth)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)
