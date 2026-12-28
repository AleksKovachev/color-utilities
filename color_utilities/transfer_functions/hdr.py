"""The transfer functions of HDR video (PQ and HLG) and digital cinema (DCDM)"""
# pylint: disable=invalid-name
from math import log, exp, sqrt

from .._internal import curves, inputs, outputs
from ..constants import RGBOut, Negatives
from ..types import Triplet, HexOrTuple

__all__ = ["PQ", "HLG", "DCDM"]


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
