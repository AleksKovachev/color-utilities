"""The conversions between encoded RGB and XYZ, with no checks and no formatting"""
# pylint: disable=invalid-name
from . import colorimetry as colorimetry_kernels
from . import gamut as gamut_kernels
from .._internal import numeric
from ..data.color_spaces import COLOR_SPACES as CS
from ..options import Adaptation, ColorSpace, Gamut, GamutMapping, Illuminant, MatrixSource, Observer
from ..types import Triplet, TupleTriplet


def RGB_to_XYZ(
    RGB: Triplet,
    color_space: ColorSpace,
    white: Illuminant | TupleTriplet,
    observer: Observer,
    adaptation: Adaptation,
    matrix_source: MatrixSource,
    **kwargs) -> TupleTriplet:
    """### Converts encoded R, G, B of a color space to XYZ

    ### Args:
        `RGB` (Triplet): Encoded R, G, B on the 0-1 scale, possibly outside it
        `color_space` (ColorSpace): The color space of the values
        `white` (Illuminant | TupleTriplet): The white of the output XYZ, an illuminant with values \
            for `observer` or a tuple of X, Y, Z with Y = 1
        `observer` (Observer): The observer of the output XYZ
        `adaptation` (Adaptation): The adaptation method from the white of `color_space` to `white`
        `matrix_source` (MatrixSource): Where the matrix of the color space comes from
        `kwargs`: The options of the color space's transfer function

    ### Returns:
        TupleTriplet: X, Y, Z on the 0-1 scale
    """
    # Convert to Linear RGB
    linear = CS[color_space].transfer_kernel(RGB, decode=True, **kwargs)

    # Matrix of the color space, adapted to the white when needed
    matrix = colorimetry_kernels.get_working_space_matrix(
        color_space, white, observer, adaptation, True, matrix_source)
    return numeric.apply_matrix(matrix, linear)


def XYZ_to_RGB(
    XYZ: Triplet,
    color_space: ColorSpace,
    white: Illuminant | TupleTriplet,
    observer: Observer,
    adaptation: Adaptation,
    gamut: Gamut,
    mapping: GamutMapping,
    matrix_source: MatrixSource,
    **kwargs) -> TupleTriplet:
    """### Converts XYZ to encoded R, G, B of a color space

    ### Args:
        `XYZ` (Triplet): X, Y, Z on the 0-1 scale
        `color_space` (ColorSpace): The color space of the output values
        `white` (Illuminant | TupleTriplet): The white of the input XYZ, an illuminant with values \
            for `observer` or a tuple of X, Y, Z with Y = 1
        `observer` (Observer): The observer of the input XYZ
        `adaptation` (Adaptation): The adaptation method from `white` to the white of `color_space`
        `gamut` (Gamut): What a color outside the gamut gets. `CLIP` only raises the linear values to the \
            lowest one of the color space: the caller clips the encoded values, with `clip_RGB` or `apply_gamut`.
        `mapping` (GamutMapping): The algorithm of `Gamut.MAP`
        `matrix_source` (MatrixSource): Where the matrices of the color space come from
        `kwargs`: The options of the color space's transfer function

    ### Returns:
        TupleTriplet: Encoded R, G, B on the 0-1 scale, possibly outside it
    """
    # Matrix of the color space, adapted to the white when needed
    matrix = colorimetry_kernels.get_working_space_matrix(
        color_space, white, observer, adaptation, False, matrix_source)
    RGB = numeric.apply_matrix(matrix, XYZ)

    # Apply gamma. CLIP and MAP change the linear values first.
    return gamut_kernels.encode_linear_RGB(RGB, color_space, gamut, mapping, adaptation, matrix_source, **kwargs)
