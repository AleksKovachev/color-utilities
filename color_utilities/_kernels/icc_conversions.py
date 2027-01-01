"""The conversions of colors between ICC profiles and the color spaces of the library, with no checks and no formatting

Preparing a conversion takes up to 10 ms, so the functions `get_...` keep the prepared ones.
"""
# pylint: disable=invalid-name
from functools import lru_cache
from typing import Final

import numpy
from numpy import array, ndarray, where
from numpy.linalg import lstsq, pinv

from . import icc
from .cie import Lab_to_XYZ, XYZ_to_Lab
from .colorimetry import get_working_space_matrix
from .difference import get_DeltaE2000
from .gamut import encode_linear_RGB
from .._internal.icc_profiles import ICCProfile, get_ICC_profile
from .._internal.numeric import apply_matrix
from ..data.color_spaces import COLOR_SPACES as CS
from ..options import (Adaptation, ColorSpace, Gamut, GamutMapping, ICCRenderingIntent, Illuminant, IndependentSpace,
                       MatrixSource, Observer)
from ..types import Triplet

# What colors can be converted from and to: a profile, an RGB color space, or L*a*b* or XYZ with the ICC D50 white
Space = ICCProfile | ColorSpace | IndependentSpace
# The options of the transfer function of a `ColorSpace` and the bit depth, as pairs of a name and a value: the kept
# conversions are found by them, and a dictionary can't be a key
TransferOptions = tuple[tuple[str, object], ...]

# Enough for a program that works with a few profiles, and a prepared conversion holds only a few numbers of its own
_KEPT: Final[int] = 64
# How often `is_printable` improves the inks of a color, and how much it changes an ink to see what that does
MAX_INK_STEPS: Final[int] = 3
INK_CHANGE: Final[float] = 0.01


@lru_cache(maxsize=_KEPT)
def get_ICC_conversion(
    source: str | bytes | ColorSpace | IndependentSpace,
    target: str | bytes | ColorSpace | IndependentSpace,
    intent: ICCRenderingIntent,
    black_point_compensation: bool,
    matrix_source: MatrixSource,
    abstract: str | bytes | None = None,
    source_options: TransferOptions = (),
    target_options: TransferOptions = (),
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH) -> icc.Conversion:
    """### Returns the conversion of `make_ICC_conversion`, with the profiles given by their path or their contents

    It's prepared once and kept, so a file that changes later isn't read again.

    ### Args:
        `source` (str | bytes | ColorSpace | IndependentSpace): The profile or the color space of the colors. The \
            `IndependentSpace` is LAB or XYZ, with the ICC D50 white.
        `target` (str | bytes | ColorSpace | IndependentSpace): What to convert them to, as for `source`

    The other arguments are those of `make_ICC_conversion`.

    ### Returns:
        Conversion: A function that takes a color as one tuple and returns the converted one. \
            Arrays in the tuple, one for each value of a color, convert many colors at once.

    ### Raises:
        ValueError: If a profile has no data for its side of the conversion
    """
    source, target = (get_ICC_profile(side) if isinstance(side, (str, bytes)) else side for side in (source, target))
    return make_ICC_conversion(source, target, intent, black_point_compensation, matrix_source,
                               None if abstract is None else get_ICC_profile(abstract), source_options, target_options,
                               gamut, mapping)


@lru_cache(maxsize=_KEPT)
def get_device_link(profile: str | bytes) -> icc.Conversion:
    """### Returns the conversion of a DeviceLink profile, given by its absolute path or its contents

    ### Raises:
        ValueError: If the profile has no data for it
    """
    return icc.make_device_link(get_ICC_profile(profile))


def simulate_print(
    color: Triplet,
    space: ColorSpace | IndependentSpace,
    profile: str | bytes,
    intent: ICCRenderingIntent,
    black_point_compensation: bool,
    simulate_paper_color: bool,
    simulate_black_ink: bool,
    matrix_source: MatrixSource,
    options: TransferOptions = (),
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH) -> Triplet:
    """### Returns what a color looks like when it's printed: converted to the inks of a press and back

    ### Args:
        `color` (Triplet): The color, as the conversions of `get_ICC_conversion` take it
        `space` (ColorSpace | IndependentSpace): The color space of the color and of the result
        `profile` (str | bytes): The profile of the press, by its path or its contents
        `intent` (ICCRenderingIntent): What happens to the colors that the press can't print
        `black_point_compensation` (bool): Whether the black of `space` becomes the black of the press
        `simulate_paper_color` (bool): Whether white becomes the color of the paper
        `simulate_black_ink` (bool): Whether the black of the press looks as light as it's printed
        `matrix_source` (MatrixSource): Where the matrix of a `ColorSpace` comes from
        `options` (TransferOptions, optional): The options of the transfer function of a `ColorSpace`. \
            Defaults to none.
        `gamut` (Gamut, optional): What a printed color outside a `ColorSpace` gets. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`. Defaults to BINARY_SEARCH.

    ### Raises:
        ValueError: If the profile has no data for one of the two directions
    """
    print_color = get_ICC_conversion(
        space, profile, intent, black_point_compensation, matrix_source, source_options=options)
    # The way back shows the measured colors of the inks, so it's colorimetric for every intent
    view_intent = (ICCRenderingIntent.ABSOLUTE_COLORIMETRIC if simulate_paper_color
                   else ICCRenderingIntent.RELATIVE_COLORIMETRIC)
    view_print = get_ICC_conversion(
        profile, space, view_intent, not simulate_black_ink, matrix_source, target_options=options,
        gamut=gamut, mapping=mapping)
    return view_print(print_color(color))


def is_printable(
    color: Triplet,
    space: ColorSpace | IndependentSpace,
    profile: str | bytes,
    tolerance: float,
    matrix_source: MatrixSource,
    options: TransferOptions = ()) -> bool | ndarray:
    """### Returns whether any inks of a press print a color, relative to the white of the paper

    The black point isn't compensated, so a color that the press can print stays as it is.

    ### Args:
        `color` (Triplet): The color, as the conversions of `get_ICC_conversion` take it
        `space` (ColorSpace | IndependentSpace): The color space of the color
        `profile` (str | bytes): The profile of the press, by its path or its contents
        `tolerance` (float): The largest CIEDE2000 difference that counts as the same color
        `matrix_source` (MatrixSource): Where the matrix of a `ColorSpace` comes from
        `options` (TransferOptions, optional): The options of the transfer function of a `ColorSpace`. \
            Defaults to none.

    ### Raises:
        ValueError: If the profile has no data for one of the two directions
    """
    intent, LAB_space = ICCRenderingIntent.RELATIVE_COLORIMETRIC, IndependentSpace.LAB
    LAB = get_ICC_conversion(space, LAB_space, intent, False, matrix_source, source_options=options)(color)
    inks = get_ICC_conversion(LAB_space, profile, intent, False, matrix_source)(LAB)
    view_print = get_ICC_conversion(profile, LAB_space, intent, False, matrix_source)
    if isinstance(LAB[0], ndarray):
        return _are_printable(array(LAB), array(inks), view_print, tolerance)
    printed = view_print(inks)
    # The tables of the inks are coarse: some printable colors, such as pale blues, get inks that are 3 or more away. The
    # tables of the printed colors are exact, so the inks are improved with them (the Gauss-Newton method).
    for _ in range(MAX_INK_STEPS):
        if get_DeltaE2000(LAB, printed, 1, 1, 1) <= tolerance:
            return True
        slopes = []     # How L*, a* and b* change with each ink
        for index, ink in enumerate(inks):
            change = INK_CHANGE if ink < 0.5 else -INK_CHANGE
            changed = view_print((*inks[:index], ink + change, *inks[index + 1:]))
            slopes.append([(new - old) / change for new, old in zip(changed, printed)])
        # Inks that hardly change the color stay as they are, instead of changing a lot
        steps = lstsq(array(slopes).T, [i - j for i, j in zip(LAB, printed)], rcond=0.02)[0].tolist()
        inks = tuple(min(max(ink + step, 0.0), 1.0) for ink, step in zip(inks, steps))
        printed = view_print(inks)
    return get_DeltaE2000(LAB, printed, 1, 1, 1) <= tolerance


def _are_printable(LAB: ndarray, inks: ndarray, view_print: icc.Conversion, tolerance: float) -> ndarray:
    """Returns whether any inks print each of many L*a*b* colors, for `is_printable`, whose comments explain the steps.
    The arrays have one row for each value of a color."""
    results = numpy.zeros(LAB.shape[1], bool)
    index = numpy.arange(LAB.shape[1])      # The places of the colors that aren't found yet
    for step in range(MAX_INK_STEPS + 1):
        printed = array(view_print(inks))
        is_found = get_DeltaE2000(LAB, printed, 1, 1, 1) <= tolerance
        results[index[is_found]] = True
        if step == MAX_INK_STEPS or is_found.all():
            break
        index, LAB, inks, printed = index[~is_found], LAB[:, ~is_found], inks[:, ~is_found], printed[:, ~is_found]
        slopes = []
        for row, ink in enumerate(inks):
            change = where(ink < 0.5, INK_CHANGE, -INK_CHANGE)
            changed = array(view_print((*inks[:row], ink + change, *inks[row + 1:])))
            slopes.append((changed - printed) / change)
        # One matrix for each color, with a column for each ink. pinv takes many at once, which lstsq doesn't.
        inverses = pinv(numpy.transpose(slopes, (2, 1, 0)), rcond=0.02)
        steps = numpy.matmul(inverses, (LAB - printed).T[:, :, None])[:, :, 0].T
        inks = numpy.clip(inks + steps, 0.0, 1.0)
    return results


def make_ICC_conversion(
    source: Space,
    target: Space,
    intent: ICCRenderingIntent,
    black_point_compensation: bool,
    matrix_source: MatrixSource,
    abstract: ICCProfile | None = None,
    source_options: TransferOptions = (),
    target_options: TransferOptions = (),
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH) -> icc.Conversion:
    """### Returns the conversion from one color space to another, each of an ICC profile or of the library

    ### Args:
        `source` (Space): The profile or the color space of the colors
        `target` (Space): The profile or the color space to convert them to
        `intent` (ICCRenderingIntent): What happens to the colors the target can't show, see `ICCRenderingIntent`
        `black_point_compensation` (bool): Whether the black of the source becomes the black of the target, see \
            `make_black_point_compensation`. `ABSOLUTE_COLORIMETRIC` never does that, since it keeps the colors.
        `matrix_source` (MatrixSource): Where the matrix of a `ColorSpace` comes from
        `abstract` (ICCProfile | None, optional): An Abstract profile that changes the colors on the way. \
            Defaults to None.
        `source_options` (TransferOptions, optional): The options of the transfer function of a `ColorSpace` source. \
            Defaults to none.
        `target_options` (TransferOptions, optional): The same for the target. Defaults to none.
        `gamut` (Gamut, optional): What a color outside the gamut of a `ColorSpace` target gets. R, G, B can still be \
            above 1 with `CLIP`: the caller clips them. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`. Defaults to BINARY_SEARCH.

    ### Raises:
        ValueError: If a profile has no data for its side of the conversion
    """
    steps = [_make_space_to_XYZ(source, intent, matrix_source, dict(source_options))]
    source_black = target_black = None
    if black_point_compensation and intent is not ICCRenderingIntent.ABSOLUTE_COLORIMETRIC:
        source_black, target_black = (
            get_black(space, intent) if isinstance(space, ICCProfile) else 0.0
            for get_black, space in ((icc.get_source_black_point, source), (icc.get_target_black_point, target)))
    is_compensated = source_black is not None and target_black is not None
    if is_compensated and abstract is not None:
        # An Abstract profile changes colors whose black is 0
        steps += [icc.make_black_point_compensation(source_black, 0.0), icc.make_abstract_conversion(abstract),
                  icc.make_black_point_compensation(0.0, target_black)]
    elif is_compensated:
        steps.append(icc.make_black_point_compensation(source_black, target_black))
    elif abstract is not None:
        steps.append(icc.make_abstract_conversion(abstract))
    elif target is not IndependentSpace.LAB and isinstance(source, ICCProfile) and source.connection_space == "Lab":
        # 6.4: tables can hold L*a*b* values that no color has, such as a black with a large chroma. Their X, Y and Z are
        # clipped. Photoshop doesn't clip them with the compensation.
        steps.append(_clip_negatives)
    steps.append(_make_XYZ_to_space(target, intent, matrix_source, dict(target_options), gamut, mapping))
    return icc.chain(steps)


def _clip_negatives(XYZ: Triplet) -> list[float]:
    """Returns X, Y, Z with the negative ones raised to 0"""
    if isinstance(XYZ[0], ndarray):
        return [numpy.maximum(value, 0.0) for value in XYZ]
    return [max(value, 0.0) for value in XYZ]


def _make_space_to_XYZ(
    space: Space, intent: ICCRenderingIntent, matrix_source: MatrixSource, options: dict) -> icc.Conversion:
    """Returns the conversion from a color space to XYZ relative to the ICC D50 white"""
    if isinstance(space, ICCProfile):
        return icc.make_device_to_XYZ(space, intent)
    if isinstance(space, IndependentSpace):
        return (lambda color: Lab_to_XYZ(color, icc.D50)) if space is IndependentSpace.LAB else tuple
    decode = CS[space].transfer_kernel
    matrix = get_working_space_matrix(
        space, Illuminant.ICC_D50, Observer.DEG_2, Adaptation.BRADFORD, True, matrix_source)
    return lambda color: apply_matrix(matrix, decode(color, decode=True, **options))


def _make_XYZ_to_space(
    space: Space, intent: ICCRenderingIntent, matrix_source: MatrixSource, options: dict, gamut: Gamut,
    mapping: GamutMapping) -> icc.Conversion:
    """Returns the inverse of `_make_space_to_XYZ`"""
    if isinstance(space, ICCProfile):
        return icc.make_XYZ_to_device(space, intent)
    if isinstance(space, IndependentSpace):
        return (lambda color: XYZ_to_Lab(color, icc.D50)) if space is IndependentSpace.LAB else tuple
    matrix = get_working_space_matrix(
        space, Illuminant.ICC_D50, Observer.DEG_2, Adaptation.BRADFORD, False, matrix_source)
    return lambda color: encode_linear_RGB(
        apply_matrix(matrix, color), space, gamut, mapping, Adaptation.BRADFORD, matrix_source, **options)
