"""Chromatic adaptation: the conversion of XYZ values from one white to another"""
# pylint: disable=invalid-name
import numpy
from numpy import ndarray

from .._internal import arrays, inputs
from .._kernels import colorimetry as colorimetry_kernels
from ..options import Adaptation, Illuminant, Observer
from ..types import Triplet, TupleTriplet

__all__ = ["get_adaptation_matrix", "apply_chromatic_adaptation", "estimate_10_degrees"]


def get_adaptation_matrix(
    white_src: Triplet | numpy.ndarray,
    white_dst: Triplet | numpy.ndarray,
    adaptation = Adaptation.BRADFORD) -> tuple[tuple[float, ...], ...]:
    """### Calculate the correct transformation matrix based on origin and target
    whites. The observer angle must be the same between whites.

    ### Args:
        `white_src` (Triplet | numpy.ndarray): The tristimulus values of the source white
        `white_dst` (Triplet | numpy.ndarray): The tristimulus values of the target white
        `adaptation` (Adaptation): The adaptation matrix to be used for the conversion. Defaults to BRADFORD

    The adaptation methods are described in the Adaptation enum.

    ### Raises:
        TypeError: If `adaptation` isn't an Adaptation member, or a white isn't 3 numbers
        ValueError: If a white doesn't have 3 values, or a value isn't a finite number greater than 0

    ### Returns:
        tuple[tuple[float, ...], ...]: 3x3 matrix for calculating values between whites

    ### References:
        - Bruce Lindbloom, the chromatic adaptation equations: http://brucelindbloom.com/Eqn_ChromAdapt.html
    """
    adaptation = colorimetry_kernels.check_colorimetry(adaptation=adaptation)[3]
    # Their scale stays: the matrix takes white_src to white_dst as given
    white_src = inputs.check_white(white_src, normalize=False)
    white_dst = inputs.check_white(white_dst, normalize=False)

    matrix = colorimetry_kernels.get_adaptation_matrix(white_src, white_dst, adaptation)
    return tuple(tuple(row) for row in matrix.tolist())


def apply_chromatic_adaptation(
    XYZ: Triplet | ndarray,
    white_src: Illuminant | Triplet,
    white_dst: Illuminant | Triplet,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD) -> TupleTriplet | ndarray:
    """### Applies a chromatic adaptation matrix to convert XYZ values between whites.
        It is important to recognize that color transformation results in color errors, \
        determined by how far the original white is from the target white. \
        For example, D65 to A could result in very high maximum deviance.

    ### Args:
        `XYZ` (Triplet | ndarray): The X, Y, Z values we want to apply the chromatic adaptation to, \
            or a numpy array of many colors, such as an image, which gives an array of the same shape
        `white_src` (Illuminant | Triplet): The white of the XYZ color, see `Illuminant`
        `white_dst` (Illuminant | Triplet): The white we want to convert the XYZ values to
        `observer` (Observer, optional): The observer of the whites. Defaults to DEG_2.
        `adaptation` (Adaptation, optional): The adaptation method (matrix) to be used for the conversion. \
            Defaults to BRADFORD.

    The whites and observers are described in the Illuminant and Observer enums.

    The adaptation methods are described in the Adaptation enum.

    ### Raises:
        TypeError: If `XYZ` or a white given as X, Y, Z isn't 3 numbers, or another argument isn't \
            a member of its enum
        ValueError: If `XYZ` doesn't have 3 values, a value is NaN or infinite, a white has no \
            values for the observer, or its X, Y, Z aren't 3 finite numbers above 0

    ### Returns:
        TupleTriplet | ndarray: The new X, Y, Z

    ### References:
        - Bruce Lindbloom, the average Delta E of each illuminant conversion: \
            http://brucelindbloom.com/ChromAdaptEval.html
    """
    if isinstance(XYZ, ndarray):
        return arrays.convert_array(
            apply_chromatic_adaptation, XYZ, white_src=white_src, white_dst=white_dst,
            observer=observer, adaptation=adaptation)
    # Any scale works (0-1 or 0-100), as the adaptation is linear. Negative values are colors
    # outside the spectral locus (see check_XYZ).
    XYZ = inputs.check_numbers((XYZ,), 3, "X, Y, Z")
    white_src, observer, _, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white_src, observer=observer, adaptation=adaptation)
    white_dst = colorimetry_kernels.check_colorimetry(white=white_dst, observer=observer)[0]

    XYZ = colorimetry_kernels.adapt_XYZ(XYZ, white_src, white_dst, observer, adaptation)
    if isinstance(XYZ[0], ndarray):
        return tuple(i.astype(numpy.float64) for i in XYZ)
    return tuple(float(i) for i in XYZ)


def estimate_10_degrees(M, white: Triplet, adaptation = Adaptation.BRADFORD) -> tuple[tuple[float, ...], ...]:
    """### Turns an RGB -> XYZ matrix for the 2° observer into an estimate for the 10° observer

    #### RGB color spaces define 2° colorimetry. Exact 10° values need the spectra of the colors, which \
        RGB values don't have. This follows ICC White Paper 55: the matrix is adapted to the ICC D50 \
        white, converted to D65/10° with the inverse of `MAT_D65_10_TO_D50_2`, then adapted to the 10° \
        `white`. The result is an estimate (a mean dE*ab of about 3 on print reflectances).

    ### Args:
        `M` (numpy.ndarray | tuple): An RGB -> XYZ matrix for the 2° observer, with any white
        `white` (Triplet): The 10° X, Y, Z of the output white, with Y = 1, \
            like `ILLUMINANTS[Observer.DEG_10][Illuminant.D65]`
        `adaptation` (Adaptation, optional): The adaptation method for both white changes. Defaults to BRADFORD.

    ### Raises:
        TypeError: If `adaptation` isn't an Adaptation member, or `white` isn't 3 numbers
        ValueError: If `white` or the white of `M` doesn't have 3 values, or a value isn't a finite number \
            greater than 0

    ### Returns:
        tuple[tuple[float, ...], ...]: The RGB -> XYZ matrix for the 10° observer. RGB white gives exactly `white`.

    ### References:
        - ICC White Paper 55, Table 1: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    adaptation = colorimetry_kernels.check_colorimetry(adaptation=adaptation)[3]
    M = numpy.asarray(M)
    # The white the matrix itself gives (RGB 1, 1, 1 = the row sums)
    inputs.check_white(M.sum(axis=1), normalize=False)
    white = inputs.check_white(white, normalize=False)

    matrix = colorimetry_kernels.estimate_10_degrees(M, white, adaptation)
    return tuple(tuple(row) for row in matrix.tolist())
