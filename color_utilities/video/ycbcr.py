"""Conversions between R'G'B' and Y'CbCr"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import floor

from .._internal import inputs, outputs
from .._kernels import ycbcr as ycbcr_kernels
from ..options import RGBOut, ScaleOut, YCbCrStandard
from ..types import AnyColor, HexOrTuple, NumericColor, TupleTriplet

__all__ = ["RGB_to_YCbCr", "YCbCr_to_RGB"]


def RGB_to_YCbCr(
    *color: AnyColor,
    standard = YCbCrStandard.BT_601,
    depth: int = 8,
    target_depth: int | None = None,
    legal: bool = True,
    output = ScaleOut.ROUND) -> TupleTriplet:
    """### Takes an R'G'B' color and returns its Y'CbCr representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    #### Y' is luma: a weighted sum of the gamma-encoded R'G'B' values, not the luminance Y of XYZ.

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255 or \
            float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `standard` (YCbCrStandard, optional): The standard, which sets the luma weights. Defaults to BT_601.
        `depth` (int, optional): The bit depth of the input RGB values. Defaults to 8.
        `target_depth` (int | None, optional): The bit depth of the output code values, for example 10 for \
            10-bit codes from 8-bit RGB. None uses `depth`. Defaults to None.
        `legal` (bool, optional): Legal (studio, narrow) range codes, used by video, or full range codes. \
            Full range with BT_601 at 8 bits is JPEG's Y'CbCr (ITU-T T.871). Defaults to True.
        `output` (ScaleOut, optional): The output format. Y'CbCr has no 0-100 scale:
        *     `ROUND` returns int code values. Legal range: Y' in range 16-235 and Cb, Cr in range 16-240 \
            (x 4 at 10 bits). Full range: all three in range 0-255, with Cb, Cr centered on 128. \
            For int and hex input they're computed in integers, so they're exact, x.5 ties included
        *     `DIRECT` returns the same code values as floats, not clipped
        *     `NORMALIZED` returns the signals E'Y in range 0-1 and E'CB, E'CR in range -0.5 to 0.5

    ### Returns:
        TupleTriplet: Y', Cb, Cr

    ### References:
        - ITU-T H.273, 8.3 (both ranges, any bit depth): https://www.itu.int/rec/T-REC-H.273
        - ITU-T T.871, 7 (JPEG): https://www.itu.int/rec/T-REC-T.871
        - ITU-R BT.601-7, 2.5: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
        - ITU-R BT.709-6, items 3.2 to 3.4: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
        - ITU-R BT.2020-2, Table 4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
    """
    # Ints for int and hex input, floats for float input
    depth = inputs.check_depth(depth)
    target_depth = depth if target_depth is None else inputs.check_depth(target_depth)
    R, G, B = inputs.check_color(color, normalized=None, depth=depth)
    max_value = (2 ** depth) - 1
    target_max_value = (2 ** target_depth) - 1

    # Int input to ROUND codes, in integers. With floats, a code that is exactly x.5 can come out as
    # x.4999... or x.5000...1 and round either way.
    if output == ScaleOut.ROUND and isinstance(R, int):
        kr, kb, denom = ycbcr_kernels.get_YCbCr_integer_weights(standard)

        # With Kr = kr / denom, Kb = kb / denom and R, G, B divided by max_value, the signals are
        # E'Y = ny / (denom * max_value), E'CB = nb / (max_value * db) and E'CR = nr / (max_value * dr)
        ny = kr * R + (denom - kr - kb) * G + kb * B
        nb, nr = denom * B - ny, denom * R - ny
        db, dr = 2 * (denom - kb), 2 * (denom - kr)
        dy = denom * max_value

        # Each code value as a fraction n / d of the same quantization as below (H.273, 8.3)
        if legal:
            # The 2^(n - 8) scale of the target depth multiplies the numerator above 8 bits and divides
            # it below
            up, down = (2 ** (target_depth - 8), 1) if target_depth >= 8 else (1, 2 ** (8 - target_depth))
            ny = (219 * ny + 16 * dy) * up
            nb = (224 * nb + 128 * max_value * db) * up
            nr = (224 * nr + 128 * max_value * dr) * up
            dy, db, dr = dy * down, max_value * db * down, max_value * dr * down
        else:
            # target_max_value * E' (+ the middle code for Cb and Cr)
            mid = 2 ** (target_depth - 1)
            ny = target_max_value * ny
            nb = target_max_value * nb + mid * max_value * db
            nr = target_max_value * nr + mid * max_value * dr
            db, dr = max_value * db, max_value * dr

        # Round(n / d) = Floor(n / d + 1/2) = (2n + d) // 2d, clipped to the code range
        return (min(max((2 * ny + dy) // (2 * dy), 0), target_max_value),
                min(max((2 * nb + db) // (2 * db), 0), target_max_value),
                min(max((2 * nr + dr) // (2 * dr), 0), target_max_value))

    if isinstance(R, int):
        R, G, B = R / max_value, G / max_value, B / max_value
    Kr, Kb = ycbcr_kernels.check_YCbCr_standard(standard)
    Kg = 1 - Kr - Kb

    # Luma and the colour-difference signals. E'CB = (E'B - E'Y) / (2 (1 - Kb)) and
    # E'CR = (E'R - E'Y) / (2 (1 - Kr)) are BT.601's 1.772 and 1.402, BT.709's 1.8556 and 1.5748 and
    # BT.2020's 1.8814 and 1.4746.
    Y = Kr * R + Kg * G + Kb * B
    Cb = (B - Y) / (2 * (1 - Kb))
    Cr = (R - Y) / (2 * (1 - Kr))
    # Float noise can put them a hair outside their range: yellow's Cb is -0.5000000000000001
    Y, Cb, Cr = min(max(Y, 0.0), 1.0), min(max(Cb, -0.5), 0.5), min(max(Cr, -0.5), 0.5)
    if output == ScaleOut.NORMALIZED:
        return Y, Cb, Cr

    # Quantization (ITU-T H.273, 8.3, eq. 30 to 32 and 36 to 38):
    # * Legal (narrow) range: D = (219 E'Y + 16) * 2^(n - 8) and D = (224 E'C + 128) * 2^(n - 8), as in
    #   BT.601-7 2.5.3 and BT.709-6 item 3.4
    # * Full range: D = (2^n - 1) E'Y and D = (2^n - 1) E'C + 2^(n - 1). With the BT.601 weights at 8 bits,
    #   this is JPEG's Y'CbCr (ITU-T T.871, 7)
    if legal:
        scale = 2 ** (target_depth - 8)
        Y, Cb, Cr = (219 * Y + 16) * scale, (224 * Cb + 128) * scale, (224 * Cr + 128) * scale
    else:
        mid = 2 ** (target_depth - 1)
        Y, Cb, Cr = target_max_value * Y, target_max_value * Cb + mid, target_max_value * Cr + mid

    match output:
        case ScaleOut.ROUND:
            # The standards round halves up, Round(x) = Floor(x + 0.5) (H.273 eq. 8, T.871 7, BT.601-7 2.5.3),
            # unlike Python's round(), and clip to the code range (H.273 Clip1, T.871 7): at 8 bits the full
            # range Cb and Cr reach 255.5
            return tuple(min(max(floor(i + 0.5), 0), target_max_value) for i in (Y, Cb, Cr))
        case ScaleOut.DIRECT:
            return Y, Cb, Cr
        case _:
            raise TypeError("Wrong output type!")


def YCbCr_to_RGB(
    *YCbCr: NumericColor,
    standard = YCbCrStandard.BT_601,
    depth: int = 8,
    target_depth: int | None = None,
    legal: bool = True,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes a Y'CbCr color and returns its R'G'B' representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `YCbCr` (NumericColor): Y', Cb, Cr either as int code values (legal range: Y' in range \
            16-235 and Cb, Cr in range 16-240 at 8 bits; full range: 0-255), as floats E'Y in range 0-1 and \
            E'CB, E'CR in range -0.5 to 0.5, or a tuple/list with the same values
        `legal` (bool, optional): Whether int code values are legal (studio, narrow) range or full range \
            (JPEG with BT_601 at 8 bits). Floats are the same in both. Defaults to True.
        `standard` (YCbCrStandard, optional): The standard, which sets the luma weights. Defaults to BT_601.
        `depth` (int, optional): The bit depth of the input code values. Defaults to 8.
        `target_depth` (int | None, optional): The bit depth of the output RGB values, for example 8 for 8-bit \
            RGB from 10-bit codes. None uses `depth`. Defaults to None.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - ITU-T H.273, 8.3 (both ranges, any bit depth): https://www.itu.int/rec/T-REC-H.273
        - ITU-T T.871, 7 (JPEG): https://www.itu.int/rec/T-REC-T.871
        - ITU-R BT.601-7, 2.5: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
        - ITU-R BT.709-6, items 3.2 to 3.4: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
        - ITU-R BT.2020-2, Table 4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
    """
    depth = inputs.check_depth(depth)
    target_depth = depth if target_depth is None else inputs.check_depth(target_depth)
    Y, Cb, Cr = inputs.check_YCbCr(YCbCr, depth=depth, legal=legal)
    Kr, Kb = ycbcr_kernels.check_YCbCr_standard(standard)
    Kg = 1 - Kr - Kb

    # Invert the colour-difference signals of RGB_to_YCbCr, then E'Y = Kr E'R + Kg E'G + Kb E'B for E'G
    R = Y + 2 * (1 - Kr) * Cr
    B = Y + 2 * (1 - Kb) * Cb
    G = (Y - Kr * R - Kb * B) / Kg

    return outputs.return_RGB((R, G, B), normalized_input=True, depth=target_depth, output=output)
