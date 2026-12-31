"""The conversions of colors between ICC profiles and the color spaces of the library, with no checks and no formatting

Preparing a conversion takes up to 10 ms, so the functions `get_...` keep the prepared ones.
"""
# pylint: disable=invalid-name
from functools import lru_cache
from typing import Final

from . import icc
from .cie import Lab_to_XYZ, XYZ_to_Lab
from .colorimetry import get_working_space_matrix
from .gamut import encode_linear_RGB
from .._internal.icc_profiles import ICCProfile, get_ICC_profile
from .._internal.numeric import apply_matrix
from ..data.color_spaces import COLOR_SPACES as CS
from ..options import (Adaptation, ColorSpace, Gamut, GamutMapping, ICCRenderingIntent, Illuminant, IndependentSpace,
                       MatrixSource, Observer)

# What colors can be converted from and to: a profile, an RGB color space, or L*a*b* with the ICC D50 white
Space = ICCProfile | ColorSpace | IndependentSpace

# Enough for a program that works with a few profiles, and a prepared conversion holds only a few numbers of its own
_KEPT: Final[int] = 64


@lru_cache(maxsize=_KEPT)
def get_conversion(
    source: str | bytes | ColorSpace | IndependentSpace,
    target: str | bytes | ColorSpace | IndependentSpace,
    intent: ICCRenderingIntent,
    black_point_compensation: bool,
    matrix_source: MatrixSource,
    abstract: str | bytes | None = None) -> icc.Conversion:
    """### Returns the conversion of `make_conversion`, with the profiles given by their absolute path or their contents

    ### Raises:
        ValueError: If a profile has no data for its side of the conversion
    """
    source, target = (get_ICC_profile(side) if isinstance(side, (str, bytes)) else side for side in (source, target))
    return make_conversion(source, target, intent, black_point_compensation, matrix_source,
                           None if abstract is None else get_ICC_profile(abstract))


@lru_cache(maxsize=_KEPT)
def get_device_link(profile: str | bytes) -> icc.Conversion:
    """### Returns the conversion of a DeviceLink profile, given by its absolute path or its contents

    ### Raises:
        ValueError: If the profile has no data for it
    """
    return icc.make_device_link(get_ICC_profile(profile))


def make_conversion(
    source: Space,
    target: Space,
    intent: ICCRenderingIntent,
    black_point_compensation: bool,
    matrix_source: MatrixSource,
    abstract: ICCProfile | None = None) -> icc.Conversion:
    """### Returns the conversion from one color space to another, at least one of them of an ICC profile

    ### Args:
        `source` (Space): The profile or the color space of the colors
        `target` (Space): The profile or the color space to convert them to
        `intent` (ICCRenderingIntent): What happens to the colors the target can't show, see `ICCRenderingIntent`
        `black_point_compensation` (bool): Whether the black of the source becomes the black of the target, see \
            `make_black_point_compensation`. `ABSOLUTE_COLORIMETRIC` never does that, since it keeps the colors.
        `matrix_source` (MatrixSource): Where the matrix of a `ColorSpace` comes from
        `abstract` (ICCProfile | None, optional): An Abstract profile that changes the colors on the way. \
            Defaults to None.

    ### Raises:
        ValueError: If a profile has no data for its side of the conversion
    """
    steps = [_make_space_to_XYZ(source, intent, matrix_source)]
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
        steps.append(lambda color: [max(value, 0.0) for value in color])
    steps.append(_make_XYZ_to_space(target, intent, matrix_source))
    return icc.chain(steps)


def _make_space_to_XYZ(space: Space, intent: ICCRenderingIntent, matrix_source: MatrixSource) -> icc.Conversion:
    """Returns the conversion from a color space to XYZ relative to the ICC D50 white"""
    if isinstance(space, ICCProfile):
        return icc.make_device_to_XYZ(space, intent)
    if isinstance(space, IndependentSpace):
        return lambda color: Lab_to_XYZ(color, icc.D50)
    decode = CS[space].transfer_kernel
    matrix = get_working_space_matrix(
        space, Illuminant.ICC_D50, Observer.DEG_2, Adaptation.BRADFORD, True, matrix_source)
    return lambda color: apply_matrix(matrix, decode(color, decode=True))


def _make_XYZ_to_space(space: Space, intent: ICCRenderingIntent, matrix_source: MatrixSource) -> icc.Conversion:
    """Returns the inverse of `_make_space_to_XYZ`. R, G, B can be above 1, and the caller clips them."""
    if isinstance(space, ICCProfile):
        return icc.make_XYZ_to_device(space, intent)
    if isinstance(space, IndependentSpace):
        return lambda color: XYZ_to_Lab(color, icc.D50)
    matrix = get_working_space_matrix(
        space, Illuminant.ICC_D50, Observer.DEG_2, Adaptation.BRADFORD, False, matrix_source)
    return lambda color: encode_linear_RGB(
        apply_matrix(matrix, color), space, Gamut.CLIP, GamutMapping.BINARY_SEARCH, Adaptation.BRADFORD, matrix_source)
