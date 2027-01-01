"""The transfer functions of HDR video (PQ and HLG) and digital cinema (DCDM)"""
# pylint: disable=invalid-name
from math import inf

from numpy import ndarray

from .._internal import arrays, inputs, outputs
from .._kernels.transfer_functions import checks
from .._kernels.transfer_functions import hdr as hdr_kernels
from ..options import RGBOut, Negatives
from ..types import Triplet, HexOrTuple

__all__ = ["PQ", "HLG", "DCDM"]


def PQ(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    negatives = Negatives.MIRROR) -> HexOrTuple | ndarray:
    """### Converts between linear and PQ-encoded SMPTE ST 2084 values \
        This is the SMPTE ST 2084 electro-optical transfer function (EOTF) and its inverse, \
        using PQ (Perceptual Quantizer). Absolute / display-referred (fixed luminance up to 10000 cd/m^2).

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted. Linear values are in range 0-1, \
            where 1.0 is 10000 cd/m^2, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            The curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If decoding an encoded value of about 1.99 or more, which no linear value \
            encodes to
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    NOTE: Linear values are normalized: multiply the decoded values by 10000 to get them in cd/m^2, \
        and divide values in cd/m^2 by 10000 before encoding them.

    NOTE: Static HDR10 or dynamic Dolby Vision / HDR10+ metadata needed for tone-mapping.

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats in range 0-1 (multiply by 10000 \
            for cd/m^2). When encoding, the encoded values in the form set by `output`

    ### References:
        - ITU-R BT.2100, Table 4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-3-202502-I!!PDF-E.pdf
        - Miller, Nezamabadi, Daly, SMPTE 2012: \
            https://pdfs.semanticscholar.org/e946/68cd54571e419a4440b85bc6e3f23ab99cb3.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(PQ, RGB, decode=decode, depth=depth, output=output, negatives=negatives)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    checks.check_negatives(negatives)
    RGB = hdr_kernels.PQ(RGB, decode=decode, depth=depth, negatives=negatives)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def HLG(
    RGB: Triplet | ndarray,
    decode: bool = False,
    depth: int = 10,
    output = RGBOut.NORMALIZED,
    *,
    negatives = Negatives.MIRROR) -> HexOrTuple | ndarray:
    """### Converts between linear and HLG-encoded values \
        This is the BT.2100 HLG (Hybrid Log-Gamma, ARIB STD-B67) opto-electronic transfer function (OETF) \
        and its inverse. Relative / scene-referred (scales to the display's brightness).

    ### Args:
        `RGB` (Triplet | ndarray): The R, G, B values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded RGB values. Defaults to 10-bit (range 0-1023)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, with \
            2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: an encoded value outside \
            0-1 gives a value outside their range, or an error for `ROUND` with an array. Defaults to RGBOut.NORMALIZED.
        `negatives` (Negatives, optional): What values below 0 encode and decode to, see `Negatives`. \
            The curve has no linear segment, so `LINEAR` mirrors. Defaults to MIRROR.

    ### Raises:
        TypeError: If `negatives` isn't a Negatives member, or encoding and `output` is not an RGBOut member
        ValueError: If encoding to hex/hexp and an encoded value is outside 0-(2^depth - 1)

    NOTE: To go from HLG's decoded scene light E to actual display light F_D, BT.2100 applies a \
        separate OOTF (opto-optical transfer function) with a system gamma of 1.2 for a display \
        with a nominal peak luminance (L_W) of 1000 cd/m^2, adjusted for other peak luminances.

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats, in range 0-1 for encoded values in \
            range 0-1. When encoding, the encoded values in the form set by `output`

    ### References:
        - https://www.itu.int/rec/r-rec-bt.2100
        - Table 5: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-3-202502-I!!PDF-E.pdf
        - https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2390-10-2021-PDF-E.pdf
    """
    if isinstance(RGB, ndarray):
        return arrays.convert_array(HLG, RGB, decode=decode, depth=depth, output=output, negatives=negatives)
    RGB = inputs.check_color(RGB, depth=depth, normalized=True, limits=None)
    checks.check_negatives(negatives)
    RGB = hdr_kernels.HLG(RGB, decode=decode, depth=depth, negatives=negatives)
    if decode:
        return RGB
    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def DCDM(
    XYZ: Triplet | ndarray,
    decode: bool = False,
    depth: int = 12,
    output = RGBOut.NORMALIZED) -> HexOrTuple | ndarray:
    """### Converts between linear and encoded DCDM X, Y, Z tristimulus values \
        This is the DCDM (Digital Cinema Distribution Master) electro-optical transfer function (EOTF) and its inverse.

    ### Args:
        `XYZ` (Triplet | ndarray): The X, Y, Z tristimulus values to be converted, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `decode` (bool, optional): Decode, convert the values to linear. Defaults to False.
        `depth` (int): The bit depth of the input and the encoded XYZ values. Defaults to 12-bit (range 0-4095)
        `output` (RGBOut, optional): Used only when encoding. The output format, see `RGBOut`, for X', Y', Z' \
            instead of R, G, B, with 2^depth - 1 as the largest value. `ROUND` and `DIRECT` aren't clamped: \
            an encoded value outside 0-1 gives a value outside their range, or an error for `ROUND` with an array. \
            Defaults to RGBOut.NORMALIZED.

    ### Raises:
        TypeError: If encoding and `output` is not an RGBOut member
        ValueError: If a value is below 0, which DCDM has no codes for, or encoding to hex/hexp and an encoded \
            value is outside 0-(2^depth - 1)

    ### Returns:
        HexOrTuple | ndarray: When decoding, linear values as floats in range 0-52.37. \
            When encoding, the encoded values in the form set by `output`

    ### References:
        - DCI Digital Cinema System Specification 1.5.1, 3.2.1, which requires SMPTE ST 428-1: \
            https://documents.dcimovies.com/DCSS/release/1.5.1/
        - The formula, FilmLight's "Standard Colour Spaces" technical note, 9.6: \
            https://www.filmlight.ltd.uk/pdf/whitepapers/FL-TL-TN-0417-StdColourSpaces.pdf
    """
    if isinstance(XYZ, ndarray):
        return arrays.convert_array(DCDM, XYZ, decode=decode, depth=depth, output=output)
    XYZ = inputs.check_color(XYZ, depth=depth, normalized=True, limits=None)
    # The curve is a power without a mirrored part, and a negative base would give a complex number
    check_limits = inputs.check_array_limits if isinstance(XYZ[0], ndarray) else inputs.check_limits
    check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    XYZ = hdr_kernels.DCDM(XYZ, decode=decode, depth=depth)
    if decode:
        return XYZ
    return outputs.return_RGB(XYZ, depth=depth, normalized_input=True, clamp=False, output=output)
