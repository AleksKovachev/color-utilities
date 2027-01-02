"""Conversions between R'G'B' and Y'CbCr"""
# pylint: disable=invalid-name, unpacking-non-sequence, consider-using-generator
import numpy
from numpy import ndarray

from .._internal import arrays, inputs, outputs
from .._kernels import gamut as gamut_kernels
from .._kernels import ycbcr as ycbcr_kernels
from ..data.constants import YCBCR_WEIGHTS
from ..options import (Adaptation, ColorSpace, Gamut, GamutMapping, Negatives, RGBOut, ScaleOut,
                       YCbCrStandard)
from ..settings import settings
from ..types import AnyColor, HexOrTuple, NumericColor, TupleTriplet

__all__ = ["RGB_to_YCbCr", "YCbCr_to_RGB"]


def RGB_to_YCbCr(
    *color: AnyColor,
    standard = YCbCrStandard.BT_601,
    depth: int = 8,
    target_depth: int | None = None,
    legal: bool = True,
    output = ScaleOut.ROUND) -> TupleTriplet | ndarray:
    """### Takes an R'G'B' color and returns its Y'CbCr representation

    #### Y' is luma: a weighted sum of the gamma-encoded R'G'B' values, not the luminance Y of XYZ.

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255 or \
            float in range 0-1 or an RGB list/tuple(R, G, B) with the same values, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `standard` (YCbCrStandard, optional): The standard, which sets the luma weights. Defaults to BT_601.
        `depth` (int, optional): The bit depth of the input RGB values, with ints in range 0-(2^depth - 1). \
            Defaults to 8.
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

    ### Raises:
        TypeError: If `standard` isn't a YCbCrStandard member
        ValueError: If an array of ints has more than 47 bits in `depth` and `target_depth` \
            together and `output` is `ROUND`. A `target_depth` below 8 counts as 8.

    ### Returns:
        TupleTriplet | ndarray: Y', Cb, Cr

    ### References:
        - ITU-T H.273, 8.3 (both ranges, any bit depth): https://www.itu.int/rec/T-REC-H.273
        - ITU-T T.871, 7 (JPEG): https://www.itu.int/rec/T-REC-T.871
        - ITU-R BT.601-7, 2.5: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
        - ITU-R BT.709-6, items 3.2 to 3.4: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
        - ITU-R BT.2020-2, Table 4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            RGB_to_YCbCr, color[0], standard=standard, depth=depth, target_depth=target_depth, legal=legal,
            output=output)
    # Ints for int and hex input, floats for float input
    depth = inputs.check_depth(depth)
    target_depth = depth if target_depth is None else inputs.check_depth(target_depth)
    R, G, B = inputs.check_color(color, normalized=None, depth=depth)
    if not isinstance(standard, YCbCrStandard):
        raise TypeError(f"Standard must be a YCbCrStandard member, one of: {[i.name for i in YCbCrStandard]}")
    max_value = (2 ** depth) - 1
    target_max_value = (2 ** target_depth) - 1

    # Int input to ROUND codes, in integers, so they're exact at any depth. With floats, a code that is exactly x.5
    # can come out as x.4999..., which only the margin of round_half_up rounds up, and codes above 53 bits don't fit.
    is_array = isinstance(R, ndarray)
    is_int = isinstance(R, int) or is_array and R.dtype.kind == "i"
    if output == ScaleOut.ROUND and is_int:
        # The ints of an array have 64 bits, which the numbers below mustn't exceed. They're up to
        # 1.2e7 * 2^depth * 2^(target_depth - 8).
        if is_array and depth + max(target_depth, 8) > 47:
            raise ValueError("An array of ints can have up to 47 bits in depth and target_depth together, "
                             f"got {depth} and {target_depth}!")
        # The luma weights have at most 4 decimals, so as fractions of 10,000 they're whole: 0.2126 = 2126 / 10,000
        denom = 10_000
        Kr, Kg, Kb = YCBCR_WEIGHTS[standard]
        kr, kg, kb = round(Kr * denom), round(Kg * denom), round(Kb * denom)

        # With Kr = kr / denom, Kg = kg / denom, Kb = kb / denom and R, G, B divided by max_value, the signals are
        # E'Y = ny / (denom * max_value), E'CB = nb / (max_value * db) and E'CR = nr / (max_value * dr)
        ny = kr * R + kg * G + kb * B
        nb, nr = denom * B - ny, denom * R - ny
        db, dr = 2 * (denom - kb), 2 * (denom - kr)
        dy = denom * max_value

        # Each code value as a fraction n / d of the same quantization as in return_YCbCr (H.273, 8.3)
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
        if is_array:
            return tuple([numpy.clip((2 * n + d) // (2 * d), 0, target_max_value)
                          for n, d in ((ny, dy), (nb, db), (nr, dr))])
        return (min(max((2 * ny + dy) // (2 * dy), 0), target_max_value),
                min(max((2 * nb + db) // (2 * db), 0), target_max_value),
                min(max((2 * nr + dr) // (2 * dr), 0), target_max_value))

    if is_int:
        R, G, B = R / max_value, G / max_value, B / max_value
    YCbCr = ycbcr_kernels.RGB_to_YCbCr((R, G, B), standard)
    return outputs.return_YCbCr(YCbCr, output, depth=target_depth, legal=legal)


def YCbCr_to_RGB(
    *YCbCr: NumericColor,
    standard = YCbCrStandard.BT_601,
    depth: int = 8,
    target_depth: int | None = None,
    legal: bool = True,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Takes a Y'CbCr color and returns its R'G'B' representation

    ### Args:
        `YCbCr` (NumericColor): Y', Cb, Cr either as int code values (legal range: Y' in range \
            16-235 and Cb, Cr in range 16-240 at 8 bits; full range: 0-255), as floats E'Y in range 0-1 and \
            E'CB, E'CR in range -0.5 to 0.5, or a tuple/list with the same values, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `legal` (bool, optional): Whether int code values are legal (studio, narrow) range or full range \
            (JPEG with BT_601 at 8 bits). Floats are the same in both. Defaults to True.
        `standard` (YCbCrStandard, optional): The standard, which sets the luma weights. Defaults to BT_601.
        `depth` (int, optional): The bit depth of the input code values, which scales their ranges above. Defaults to 8.
        `target_depth` (int | None, optional): The bit depth of the output RGB values, for example 8 for 8-bit \
            RGB from 10-bit codes. None uses `depth`. Defaults to None.
        `gamut` (Gamut, optional): What to do with a combination outside the RGB range, see `Gamut`. Not every Cb \
            and Cr fit every Y'. `MAP` takes the values as sRGB: for the ones of another color space, use `convert` \
            with its `color_space`. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Raises:
        TypeError: If `standard` isn't a YCbCrStandard member, `gamut` isn't a Gamut member or `mapping` isn't a \
            GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the RGB range and a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - ITU-T H.273, 8.3 (both ranges, any bit depth): https://www.itu.int/rec/T-REC-H.273
        - ITU-T T.871, 7 (JPEG): https://www.itu.int/rec/T-REC-T.871
        - ITU-R BT.601-7, 2.5: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
        - ITU-R BT.709-6, items 3.2 to 3.4: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
        - ITU-R BT.2020-2, Table 4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
    """
    if len(YCbCr) == 1 and isinstance(YCbCr[0], ndarray):
        return arrays.convert_array(
            YCbCr_to_RGB, YCbCr[0], standard=standard, depth=depth, target_depth=target_depth, legal=legal,
            gamut=gamut, mapping=mapping, output=output)
    depth = inputs.check_depth(depth)
    target_depth = depth if target_depth is None else inputs.check_depth(target_depth)
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    YCbCr = inputs.check_YCbCr(YCbCr, depth=depth, legal=legal)
    if not isinstance(standard, YCbCrStandard):
        raise TypeError(f"Standard must be a YCbCrStandard member, one of: {[i.name for i in YCbCrStandard]}")

    RGB = ycbcr_kernels.YCbCr_to_RGB(YCbCr, standard)
    # MAP takes the values as sRGB
    if gamut == Gamut.MAP:
        RGB = gamut_kernels.map_encoded_RGB(
            RGB, ColorSpace.SRGB, Adaptation.BRADFORD, mapping, settings.matrix_source, negatives=Negatives.MIRROR)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=target_depth)
    return outputs.return_RGB(RGB, normalized_input=True, depth=target_depth, clamp=False, output=output)
