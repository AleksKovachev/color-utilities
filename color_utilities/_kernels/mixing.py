"""The conversions between sRGB and the spaces of `MixSpace`, with no checks and no formatting

The conversions also take one array for each value of a color, for many colors at once, and return the same form.
"""
# pylint: disable=invalid-name
from . import cie as cie_kernels
from . import oklab as oklab_kernels
from . import rgb_xyz as rgb_xyz_kernels
from .transfer_functions import display as display_kernels
from ..data.illuminants import ILLUMINANTS
from ..options import (Adaptation, ColorSpace, Gamut, GamutMapping, Illuminant, MatrixSource, MixSpace, Negatives,
                       Observer)
from ..types import Triplet, TupleTriplet


def sRGB_to_space(RGB: Triplet, space: MixSpace, matrix_source: MatrixSource) -> TupleTriplet:
    """### Converts sRGB values to the space a MixSpace member names

    ### Args:
        `RGB` (Triplet): Encoded R, G, B in range 0-1
        `space` (MixSpace): SRGB keeps the values, SRGB_LINEAR decodes them to linear light \
            (range 0-1), LAB converts them to CIE L*a*b* with the CSS D50 white, adapted from \
            sRGB's D65 with Bradford as CSS Color 4 does, and OKLAB to Oklab. LCHAB and OKLCH are \
            their polar forms, with the hue in degrees.
        `matrix_source` (MatrixSource): Where the matrix of sRGB comes from

    ### Returns:
        TupleTriplet: The 3 values in `space`

    ### References:
        - CSS Color 4, the conversion from sRGB to Lab: https://www.w3.org/TR/css-color-4/#predefined-to-lab
    """
    if space == MixSpace.SRGB:
        return tuple(RGB)
    if space == MixSpace.SRGB_LINEAR:
        return display_kernels.sRGB(RGB, decode=True, negatives=Negatives.MIRROR)

    # The XYZ values in between have the white of the space: CSS_D65 for Oklab and CSS_D50 for L*a*b*
    is_Oklab = space in (MixSpace.OKLAB, MixSpace.OKLCH)
    white = Illuminant.CSS_D65 if is_Oklab else Illuminant.CSS_D50
    XYZ = rgb_xyz_kernels.RGB_to_XYZ(RGB, ColorSpace.SRGB, white, Observer.DEG_2, Adaptation.BRADFORD, matrix_source)
    if is_Oklab:
        OKLAB = oklab_kernels.XYZ_to_Oklab(XYZ)
        return oklab_kernels.Oklab_to_OkLCh(OKLAB) if space == MixSpace.OKLCH else OKLAB
    LAB = cie_kernels.XYZ_to_Lab(XYZ, ILLUMINANTS[Observer.DEG_2][white])
    return cie_kernels.Lab_to_LChab(LAB) if space == MixSpace.LCHAB else LAB


def space_to_sRGB(
    values: Triplet, space: MixSpace, gamut: Gamut, mapping: GamutMapping, matrix_source: MatrixSource) -> TupleTriplet:
    """### Converts values from `sRGB_to_space` (or a mix of them) back to sRGB

    ### Args:
        `values` (Triplet): The 3 values in `space`
        `space` (MixSpace): The space of the values
        `gamut` (Gamut): What values outside the sRGB gamut get. The caller applies the rest of it, with \
            `clip_RGB` or `apply_gamut`.
        `mapping` (GamutMapping): The algorithm of `Gamut.MAP`
        `matrix_source` (MatrixSource): Where the matrices of sRGB come from

    ### Returns:
        TupleTriplet: Encoded R, G, B on the 0-1 scale, possibly outside it
    """
    if space == MixSpace.SRGB:
        return tuple(values)
    if space == MixSpace.SRGB_LINEAR:
        return display_kernels.sRGB(values, negatives=Negatives.MIRROR)

    # The XYZ values in between have the white of the space: CSS_D65 for Oklab and CSS_D50 for L*a*b*
    is_Oklab = space in (MixSpace.OKLAB, MixSpace.OKLCH)
    white = Illuminant.CSS_D65 if is_Oklab else Illuminant.CSS_D50
    if is_Oklab:
        OKLAB = oklab_kernels.OkLCh_to_Oklab(values) if space == MixSpace.OKLCH else values
        XYZ = oklab_kernels.Oklab_to_XYZ(OKLAB)
    else:
        LAB = cie_kernels.LChab_to_Lab(values) if space == MixSpace.LCHAB else values
        XYZ = cie_kernels.Lab_to_XYZ(LAB, ILLUMINANTS[Observer.DEG_2][white])
    return rgb_xyz_kernels.XYZ_to_RGB(
        XYZ, ColorSpace.SRGB, white, Observer.DEG_2, Adaptation.BRADFORD, gamut, mapping, matrix_source)
