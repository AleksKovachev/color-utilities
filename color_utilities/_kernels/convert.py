"""The conversions between any two color spaces, RGB or independent of a device, with no checks and no formatting"""
# pylint: disable=invalid-name
from collections.abc import Callable
from typing import Final, NamedTuple

from . import cie as cie_kernels
from . import colorimetry as colorimetry_kernels
from . import gamut as gamut_kernels
from . import oklab as oklab_kernels
from . import rgb_xyz as rgb_xyz_kernels
from .._internal import numeric
from ..data.color_spaces import COLOR_SPACES as CS
from ..data.illuminants import ILLUMINANTS
from ..options import (Adaptation, ColorSpace, Gamut, GamutMapping, Illuminant, IndependentSpace, MatrixSource,
                       Observer)
from ..types import Triplet


class Space(NamedTuple):
    """An `IndependentSpace` and its way to the space it's calculated from, its base

    Both conversions take the 3 values and the X, Y, Z of the white.
    """
    base: IndependentSpace | None
    to_base: Callable | None
    from_base: Callable | None
    illuminant: Illuminant          # The default one, as in the functions named after the conversions
    is_alternative: bool = False    # Another way to write the values of the base, so it keeps the white of the base
    has_hue: bool = False


SPACES: Final[dict[IndependentSpace, Space]] = {
    IndependentSpace.XYZ: Space(None, None, None, Illuminant.D65),
    IndependentSpace.YXY: Space(
        IndependentSpace.XYZ, lambda values, white: cie_kernels.Yxy_to_XYZ(*values),
        lambda values, white: cie_kernels.XYZ_to_Yxy(*values, white), Illuminant.D65, is_alternative=True),
    IndependentSpace.LAB: Space(
        IndependentSpace.XYZ, lambda values, white: cie_kernels.Lab_to_XYZ(*values, white),
        lambda values, white: cie_kernels.XYZ_to_Lab(*values, white), Illuminant.ICC_D50),
    IndependentSpace.LCHAB: Space(
        IndependentSpace.LAB, lambda values, white: cie_kernels.LChab_to_Lab(*values),
        lambda values, white: cie_kernels.Lab_to_LChab(*values), Illuminant.ICC_D50, is_alternative=True,
        has_hue=True),
    IndependentSpace.LUV: Space(
        IndependentSpace.XYZ, lambda values, white: cie_kernels.Luv_to_XYZ(*values, white),
        lambda values, white: cie_kernels.XYZ_to_Luv(*values, white), Illuminant.D65),
    IndependentSpace.LCHUV: Space(
        IndependentSpace.LUV, lambda values, white: cie_kernels.LChuv_to_Luv(*values),
        lambda values, white: cie_kernels.Luv_to_LChuv(*values), Illuminant.D65, is_alternative=True, has_hue=True),
    IndependentSpace.OKLAB: Space(
        IndependentSpace.XYZ, lambda values, white: oklab_kernels.Oklab_to_XYZ(*values),
        lambda values, white: oklab_kernels.XYZ_to_Oklab(*values), Illuminant.CSS_D65),
    IndependentSpace.OKLCH: Space(
        IndependentSpace.OKLAB, lambda values, white: oklab_kernels.OkLCh_to_Oklab(*values),
        lambda values, white: oklab_kernels.Oklab_to_OkLCh(*values), Illuminant.CSS_D65, is_alternative=True,
        has_hue=True)}


def convert_space(
    values: Triplet,
    *,
    source: ColorSpace | IndependentSpace,
    target: ColorSpace | IndependentSpace,
    depth: int | None,
    target_depth: int | None,
    source_illuminant: Illuminant | None,
    target_illuminant: Illuminant | None,
    observer: Observer,
    adaptation: Adaptation,
    gamut: Gamut,
    mapping: GamutMapping,
    source_options: dict,
    target_options: dict,
    matrix_source: MatrixSource) -> Triplet:
    """### Converts between any two color spaces the shortest way: two RGB color spaces meet in linear light, a space \
        and its polar form directly, and the others in XYZ

    ### Args:
        `values` (Triplet): The values in `source`: encoded R, G, B and XYZ on the 0-1 scale, Yxy with Y on the \
            0-1 scale, hues in degrees
        `source` (ColorSpace | IndependentSpace): The color space of the values
        `target` (ColorSpace | IndependentSpace): The color space of the output values
        `depth` (int | None): The bit depth for the transfer function of an RGB source. None leaves it its default.
        `target_depth` (int | None): The same for an RGB target
        `source_illuminant` (Illuminant | None): The white of the values, one with values for `observer`. None for \
            an RGB source.
        `target_illuminant` (Illuminant | None): The same for the output values
        `observer` (Observer): The observer of the values that aren't RGB
        `adaptation` (Adaptation): The adaptation method between two whites
        `gamut` (Gamut): What a color outside the gamut of an RGB target gets. The caller applies the rest of it to \
            the encoded values, with `apply_gamut`.
        `mapping` (GamutMapping): The algorithm of `Gamut.MAP`
        `source_options` (dict): The options of the transfer function of an RGB source, without the bit depth
        `target_options` (dict): The same for an RGB target
        `matrix_source` (MatrixSource): Where the matrices of the RGB color spaces come from

    ### Returns:
        Triplet: The values in `target`, on the scales of `values`. R, G, B can be outside 0-1.
    """
    # The transfer functions get the depth only when it's given
    if depth is not None:
        source_options = {**source_options, "depth": depth}
    if target_depth is not None:
        target_options = {**target_options, "depth": target_depth}

    if isinstance(source, ColorSpace):
        if isinstance(target, ColorSpace):
            linear = CS[source].transfer_kernel(values, decode=True, **source_options)
            matrix = colorimetry_kernels.get_conversion_matrix(source, target, adaptation, matrix_source)
            return gamut_kernels.encode_linear_RGB(numeric.apply_matrix(matrix, linear), target, gamut, mapping,
                                                   adaptation, matrix_source, **target_options)
        XYZ = rgb_xyz_kernels.RGB_to_XYZ(
            values, source, target_illuminant, observer, adaptation, matrix_source, **source_options)
        return _convert_independent(
            XYZ, IndependentSpace.XYZ, target, target_illuminant, target_illuminant, observer, adaptation)

    if isinstance(target, ColorSpace):
        XYZ = _convert_independent(
            values, source, IndependentSpace.XYZ, source_illuminant, source_illuminant, observer, adaptation)
        return rgb_xyz_kernels.XYZ_to_RGB(
            XYZ, target, source_illuminant, observer, adaptation, gamut, mapping, matrix_source, **target_options)
    return _convert_independent(values, source, target, source_illuminant, target_illuminant, observer, adaptation)


def _convert_independent(
    values: Triplet,
    source: IndependentSpace,
    target: IndependentSpace,
    source_illuminant: Illuminant,
    target_illuminant: Illuminant,
    observer: Observer,
    adaptation: Adaptation) -> Triplet:
    """Converts between two spaces of `IndependentSpace`: from base to base up to the first one that both share, and \
        from there down to the target. Two whites meet only in XYZ, where they're adapted."""
    # The target and its bases
    way = [target]
    while way[-1] is not IndependentSpace.XYZ:
        way.append(SPACES[way[-1]].base)
    shared = way if source_illuminant is target_illuminant else (IndependentSpace.XYZ,)

    white = ILLUMINANTS[observer][source_illuminant]
    space = source
    while space not in shared:
        values = SPACES[space].to_base(values, white)
        space = SPACES[space].base
    if source_illuminant is not target_illuminant:
        values = colorimetry_kernels.adapt_XYZ(values, source_illuminant, target_illuminant, observer, adaptation)

    white = ILLUMINANTS[observer][target_illuminant]
    for step in reversed(way[:way.index(space)]):
        values = SPACES[step].from_base(values, white)
    return values
