"""The transfer functions of photography and printing: ROMM, RIMM, ERIMM and ECI"""
# pylint: disable=invalid-name
from math import log, exp, e
from typing import Final

from .._internal import curves, inputs, outputs
from ..data.constants import CIE_E, CIE_K
from ..options import RGBOut, Negatives
from ..types import Triplet, HexOrTuple

__all__ = ["ROMM_LINEAR_THRESHOLD", "ROMM", "ECI", "RIMM", "ERIMM"]

# ROMM RGB encoding: linear values below this use the linear segment (16 * L).
# The ROMM RGB specification (ISO 22028-2:2013) gives 0.001953, which is 1/512.
ROMM_LINEAR_THRESHOLD: Final[float] = 1 / 512  # KODAK_E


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
