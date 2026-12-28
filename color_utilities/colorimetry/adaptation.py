"""Chromatic adaptation: the conversion of XYZ values from one white to another"""
# pylint: disable=invalid-name
from math import inf

import numpy

from .._internal import inputs
from .._kernels import colorimetry as colorimetry_kernels
from ..data.illuminants import ILLUMINANTS
from ..options import Adaptation, Illuminant, Observer
from ..types import Triplet, TupleTriplet

__all__ = ["get_adaptation_matrix", "apply_chromatic_adaptation", "check_white", "estimate_10_degrees"]


def get_adaptation_matrix(
    wp_src: Triplet | numpy.ndarray,
    wp_dst: Triplet | numpy.ndarray,
    adaptation = Adaptation.BRADFORD) -> numpy.ndarray:
    """### Calculate the correct transformation matrix based on origin and target
    illuminants. The observer angle must be the same between illuminants.

    ### Args:
        `wp_src` (Triplet | numpy.ndarray): The tristimulus values for the source illuminant
        `wp_dst` (Triplet | numpy.ndarray): The tristimulus values for the target illuminant
        `adaptation` (Adaptation): The adaptation matrix to be used for the conversion. Defaults to BRADFORD

    The adaptation methods are described in the Adaptation enum.

    ### Raises:
        TypeError: If `adaptation` isn't an Adaptation member, or a white isn't 3 numbers
        ValueError: If a white doesn't have 3 values, or a value isn't a finite number greater than 0

    ### Returns:
        numpy.ndarray: 3x3 matrix for calculating values between illuminants

    ### References:
        - Bruce Lindbloom, the chromatic adaptation equations: http://brucelindbloom.com/Eqn_ChromAdapt.html
    """
    adaptation = colorimetry_kernels.check_colorimetry(adaptation=adaptation)[3]
    # Their scale stays: the matrix takes wp_src to wp_dst as given
    wp_src = check_white(wp_src, normalize=False)
    wp_dst = check_white(wp_dst, normalize=False)

    return colorimetry_kernels.get_adaptation_matrix(wp_src, wp_dst, adaptation)


def apply_chromatic_adaptation(
    XYZ: Triplet,
    illum_src: Illuminant,
    illum_dst: Illuminant,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD) -> numpy.ndarray:
    """### Applies a chromatic adaptation matrix to convert XYZ values between illuminants.
        It is important to recognize that color transformation results in color errors, \
        determined by how far the original illuminant is from the target illuminant. \
        For example, D65 to A could result in very high maximum deviance.

    ### Args:
        `XYZ` (Triplet): The X, Y, Z values we want to apply the chromatic adaptation to
        `illum_src` (Illuminant): The illuminant of the XYZ color
        `illum_dst` (Illuminant): The illuminant we want to convert the XYZ values to
        `observer` (Observer, optional): The observer of the illuminants. Defaults to DEG_2.
        `adaptation` (Adaptation, optional): The adaptation method (matrix) to be used for the conversion. \
            Defaults to BRADFORD.

    The illuminants and observers are described in the Illuminant and Observer enums.

    The adaptation methods are described in the Adaptation enum.

    ### Raises:
        TypeError: If `XYZ` isn't 3 numbers, or an illuminant, the observer or the adaptation isn't a member \
            of its enum
        ValueError: If `XYZ` doesn't have 3 values, a value is NaN or infinite, or an illuminant has no values \
            for the observer

    ### Returns:
        numpy.ndarray: An array of the 3 new X, Y, Z values

    ### References:
        - Bruce Lindbloom, the average Delta E of each illuminant conversion: \
            http://brucelindbloom.com/ChromAdaptEval.html
    """
    # Any scale works (0-1 or 0-100), as the adaptation is linear. Negative values are colors
    # outside the spectral locus (see check_XYZ).
    XYZ = inputs.check_numbers((XYZ,), 3, "X, Y, Z")
    illum_src, observer, _, adaptation, _ = colorimetry_kernels.check_colorimetry(
        illuminant=illum_src, observer=observer, adaptation=adaptation)
    illum_dst = colorimetry_kernels.check_colorimetry(illuminant=illum_dst, observer=observer)[0]

    # Get white-points for illuminant
    wp_src = ILLUMINANTS[observer][illum_src]
    wp_dst = ILLUMINANTS[observer][illum_dst]

    # Calculate the adaptation matrix from the two white points
    transform_matrix = colorimetry_kernels.get_adaptation_matrix(wp_src, wp_dst, adaptation)

    # Perform the adaptation via matrix multiplication.
    return transform_matrix @ XYZ


def check_white(white: Triplet | numpy.ndarray, normalize: bool = True) -> TupleTriplet:
    """### Checks a white given as X, Y, Z values and returns them as floats, scaled to Y = 1 by default

    #### Scaled to Y = 1, only the chromaticity of a white is kept, so any scale works: \
        (95.047, 100, 108.883) and (0.95047, 1, 1.08883) are the same white.

    ### Args:
        `white` (Triplet | numpy.ndarray): The X, Y, Z values of the white, in any scale: a tuple, \
            a list or a 1-D numpy array
        `normalize` (bool, optional): True scales the white to Y = 1, the form of `ILLUMINANTS`. \
            False keeps its scale. Defaults to True.

    ### Raises:
        TypeError: If the white isn't 3 numbers, or a value is a bool
        ValueError: If there aren't 3 values, or a value isn't a finite number greater than 0, before or after \
            the scaling

    ### Returns:
        TupleTriplet: X, Y, Z of the white as floats
    """
    X, Y, Z = (float(i) for i in inputs.check_numbers((white,), 3, "The X, Y, Z of the white"))
    if not all(i > 0 for i in (X, Y, Z)):
        raise ValueError(f"The X, Y, Z of the white must be greater than 0, got {(X, Y, Z)}!")
    if not normalize:
        return X, Y, Z
    # An extreme Y can scale X or Z to 0 or infinity
    if not (0 < X / Y < inf and 0 < Z / Y < inf):
        raise ValueError(f"The X, Y, Z of the white can't be scaled to Y = 1, got {(X, Y, Z)}!")
    return X / Y, 1.0, Z / Y


def estimate_10_degrees(M, white: Triplet, adaptation = Adaptation.BRADFORD) -> numpy.ndarray:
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
        numpy.ndarray: The RGB -> XYZ matrix for the 10° observer. RGB white gives exactly `white`.

    ### References:
        - ICC White Paper 55, Table 1: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    adaptation = colorimetry_kernels.check_colorimetry(adaptation=adaptation)[3]
    M = numpy.asarray(M)
    # The white the matrix itself gives (RGB 1, 1, 1 = the row sums)
    check_white(M.sum(axis=1), normalize=False)
    white = check_white(white, normalize=False)

    return colorimetry_kernels.estimate_10_degrees(M, white, adaptation)
