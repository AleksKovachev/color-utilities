"""
This module contains helper functions for converting to and from XYZ: chromatic adaptation and the
RGB <-> XYZ matrices of the color spaces. Their data is in the xyz_data module.
"""
# pylint: disable=invalid-name, unsubscriptable-object

# More information: https://ninedegreesbelow.com/photography/srgb-color-space-to-profile.html
# More information: https://www.easyrgb.com/en/math.php


from functools import lru_cache
from math import inf

import numpy
from numpy.linalg import pinv

from . import internal_helpers as ih
from .color_spaces import COLOR_SPACES as CS
from .constants import Adaptation, ColorSpace, Illuminant, Observer
from .types import Triplet, TupleTriplet
from .xyz_data import ILLUMINANTS, ADAPTATION_MATRICES, MAT_D65_10_TO_D50_2

__all__ = ["get_adaptation_matrix", "apply_chromatic_adaptation", "refine_args", "check_white",
    "estimate_10_degrees", "working_space_matrix", "working_space_matrix_custom"]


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

    ### Detailed conversion documentation is available at:
    http://brucelindbloom.com/Eqn_ChromAdapt.html

    ### Raises:
        TypeError: If `adaptation` isn't an Adaptation member, or a white isn't 3 numbers
        ValueError: If a white doesn't have 3 values, or a value isn't a finite number greater than 0

    ### Returns:
        numpy.ndarray: 3x3 matrix for calculating values between illuminants
    """
    adaptation = refine_args(adaptation=adaptation)[3]
    # Their scale stays: the matrix takes wp_src to wp_dst as given
    wp_src = numpy.array(check_white(wp_src, normalize=False))
    wp_dst = numpy.array(check_white(wp_dst, normalize=False))

    # Get the appropriate transformation matrix, [MsubA].
    Ma = ADAPTATION_MATRICES[adaptation]

    # Sharpened cone responses ~ rho gamma beta ~ sharpened r g b
    rgb_src = Ma @ wp_src
    rgb_dst = Ma @ wp_dst

    # Ratio of whitepoint sharpened responses
    m_rat = numpy.diag(rgb_dst / rgb_src)

    #= Manual calculation method
    # m_rat = ((rgb_dst[0] / rgb_src[0], 0, 0),
    #          (0, rgb_dst[1] / rgb_src[1], 0),
    #          (0, 0, rgb_dst[2] / rgb_src[2]))

    # Final transformation matrix
    return pinv(Ma) @ m_rat @ Ma


def apply_chromatic_adaptation(
    XYZ: Triplet,
    illum_src: Illuminant,
    illum_dst: Illuminant,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD) -> numpy.ndarray:
    """### Applies a chromatic adaptation matrix to convert XYZ values between
    illuminants. It is important to recognize that color transformation results
    in color errors, determined by how far the original illuminant is from the
    target illuminant. For example, D65 to A could result in very high maximum
    deviance.

    ### An informative article with estimate average Delta E values for each
    illuminant conversion may be found at: http://brucelindbloom.com/ChromAdaptEval.html

    ### Args:
        `XYZ` (Triplet): The X, Y, Z values we want to apply the chromatic adaptation to
        `illum_src` (Illuminant): The illuminant of the XYZ color
        `illum_dst` (Illuminant): The illuminant we want to convert the XYZ values to
        `observer` (Observer, optional): The observer of the illuminants. Defaults to DEG_2.
        `adaptation` (Adaptation, optional): The adaptation method (matrix) to be used for the conversion.
            Defaults to BRADFORD.

    The illuminants and observers are described in the Illuminant and Observer enums.

    The adaptation methods are described in the Adaptation enum.

    ### Raises:
        TypeError: If `XYZ` isn't 3 numbers, or an illuminant, the observer or the adaptation isn't a member \
            of its enum
        ValueError: If `XYZ` doesn't have 3 values, a value is NaN, infinite or below 0, or an illuminant has \
            no values for the observer

    ### Returns:
        numpy.ndarray: An array of the 3 new X, Y, Z values
    """
    # Any scale works (0-1 or 0-100), as the adaptation is linear
    XYZ = ih.check_numbers((XYZ,), 3, "X, Y, Z")
    ih.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    illum_src, observer, _, adaptation, _ = refine_args(
        illuminant=illum_src, observer=observer, adaptation=adaptation)
    illum_dst = refine_args(illuminant=illum_dst, observer=observer)[0]

    # Get white-points for illuminant
    wp_src = ILLUMINANTS[observer][illum_src]
    wp_dst = ILLUMINANTS[observer][illum_dst]

    # Calculate the adaptation matrix from the two white points
    transform_matrix = get_adaptation_matrix(wp_src, wp_dst, adaptation)

    # Perform the adaptation via matrix multiplication.
    return transform_matrix @ XYZ


def refine_args(
    *,
    illuminant: Illuminant | None = None,
    observer: Observer | None = None,
    color_space: ColorSpace | None = None,
    adaptation: Adaptation | None = None) -> tuple:
    """### Checks that the arguments are members of their enums, and that the illuminant has values \
        for the observer

    ### Args:
        `illuminant` (Illuminant): The illuminant
        `observer` (Observer): The observer
        `color_space` (ColorSpace): The color space
        `adaptation` (Adaptation): The adaptation method

    ### All arguments default to None so the function can be used for any combination of them

    ### Raises:
        TypeError: If an argument isn't a member of its enum
        ValueError: If the illuminant has no values for the observer

    ### Returns:
        tuple: Always 5 values: (illuminant, observer, color_space, adaptation, rgb_illum), where rgb_illum is
        the illuminant of the chosen color_space. With the 10° observer, ICC_D50 and CSS_D50 become D50.
        Arguments that weren't given (and rgb_illum without a color_space) are None.
    """
    if illuminant is not None and not isinstance(illuminant, Illuminant):
        raise TypeError(f"Illuminant must be an Illuminant member, one of: {[i.name for i in Illuminant]}")
    if observer is not None and not isinstance(observer, Observer):
        raise TypeError(f"Observer must be an Observer member, one of: {[i.name for i in Observer]}")
    if adaptation is not None and not isinstance(adaptation, Adaptation):
        raise TypeError(f"Adaptation must be an Adaptation member, one of: {[i.name for i in Adaptation]}")
    if color_space is not None and not isinstance(color_space, ColorSpace):
        raise TypeError("Color space must be a ColorSpace member!")

    if illuminant is not None:
        # ICC_D50 and CSS_D50 are D50 rounded for the 2° observer. For 10°, use the 10° values of D50.
        if observer is Observer.DEG_10 and illuminant in (Illuminant.ICC_D50, Illuminant.CSS_D50):
            illuminant = Illuminant.D50
        # Not every illuminant has values for the 10° observer. Without an observer, any illuminant
        # passes (the 2° table has them all).
        if illuminant not in ILLUMINANTS[observer or Observer.DEG_2]:
            raise ValueError(f"Illuminant {illuminant.name} has no {observer.value}° values! "
                             f"Please choose from:\n{[i.name for i in ILLUMINANTS[observer]]}")

    rgb_illum = None if color_space is None else CS[color_space]["illuminant"]
    return illuminant, observer, color_space, adaptation, rgb_illum


def check_white(white: Triplet | numpy.ndarray, normalize: bool = True) -> TupleTriplet:
    """### Checks a white given as X, Y, Z values and returns them as floats, scaled to Y = 1 by default

    #### Scaled to Y = 1, only the chromaticity of a white is kept, so any scale works: (95.047, 100, 108.883) \
        and (0.95047, 1, 1.08883) are the same white.

    ### Args:
        `white` (Triplet | numpy.ndarray): The X, Y, Z values of the white, in any scale: a tuple, a list \
            or a 1-D numpy array
        `normalize` (bool, optional): True scales the white to Y = 1, the form of `xyz_data.ILLUMINANTS`. \
            False keeps its scale. Defaults to True.

    ### Raises:
        TypeError: If the white isn't 3 numbers, or a value is a bool
        ValueError: If there aren't 3 values, or a value isn't a finite number greater than 0

    ### Returns:
        TupleTriplet: X, Y, Z of the white as floats
    """
    X, Y, Z = (float(i) for i in ih.check_numbers((white,), 3, "The X, Y, Z of the white"))
    if not all(i > 0 for i in (X, Y, Z)):
        raise ValueError(f"The X, Y, Z of the white must be greater than 0, got {(X, Y, Z)}!")
    return (X / Y, 1.0, Z / Y) if normalize else (X, Y, Z)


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

    ### Returns:
        numpy.ndarray: The RGB -> XYZ matrix for the 10° observer. RGB white gives exactly `white`.
    """
    M = numpy.asarray(M)
    # Start from the white the matrix itself gives (RGB 1, 1, 1 = the row sums)
    M = get_adaptation_matrix(M.sum(axis=1), ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50], adaptation) @ M
    M = numpy.linalg.solve(MAT_D65_10_TO_D50_2, M)
    # The white is now within about 1e-4 of the 10° D65 white
    return get_adaptation_matrix(M.sum(axis=1), white, adaptation) @ M


def working_space_matrix(
    color_space: ColorSpace,
    illuminant: Illuminant | None = None,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    to_xyz: bool = True) -> tuple[tuple[float, ...], ...]:
    """### Returns the RGB <-> XYZ matrix of a color space, adapted to the requested illuminant

    #### How the matrix is found
    * A color space with an "override matrix" uses its published "to xyz" as is
    * Otherwise it's calculated from the color space's "primaries" and "whitepoint"
    * If `illuminant` isn't the color space's own illuminant, the matrix (published or calculated)
        is chromatically adapted to it with `adaptation`
    * The XYZ -> RGB matrix is always the inverse of that matrix, at full precision. The published
        "to rgb" matrices are rounded examples that give offsets in a round trip.
    * For the 2° observer, the adaptation starts from the white the matrix itself gives, so RGB
        white becomes exactly the requested illuminant's white
    * For the 10° observer, the matrix is an estimate made with `estimate_10_degrees` (ICC White
        Paper 55): RGB colors define 2° colorimetry, and exact 10° values need spectral data

    #### In every matrix converting to XYZ, the sum of all values in a row equals the illuminant's corresponding value
    * Example: ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041))
    * D65, observer2 = (0.95047, 1.00000, 1.08883)

    ### Args:
        `color_space` (ColorSpace): The color space that the values will be calculated for
        `illuminant` (Illuminant, optional): The illuminant of the X, Y, Z values we want to convert to/from.
                                    Defaults to the color space's own illuminant.
        `observer` (Observer, optional): The observer of the X, Y, Z values we want to convert to/from.
                                    Defaults to DEG_2.
        `adaptation` (Adaptation, optional): The adaptation method (matrix) to be used for the conversion.
            Defaults to BRADFORD.
        `to_xyz` (bool, optional): If the generated matrix will be used for converting to XYZ values or
                                    from XYZ values to something else. Defaults to True (Converting to XYZ).

    The illuminants and observers are described in the Illuminant and Observer enums.

    The adaptation methods are described in the Adaptation enum.

    ### References:
    http://www.brucelindbloom.com/index.html?Eqn_RGB_XYZ_Matrix.html
    http://brucelindbloom.com/index.html?Eqn_ChromAdapt.html
    https://www.color.org/chadtag.xalter
    https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf

    ### Returns:
        tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        A 3x3 conversion matrix in the form of a tuple
    """

    # If target illuminant isn't specified, assume it's the color space's default illuminant
    if illuminant is None:
        illuminant = refine_args(color_space=color_space)[4]

    illuminant, observer, color_space, adaptation, rgb_illum = refine_args(
        illuminant=illuminant, observer=observer, color_space=color_space, adaptation=adaptation)

    return _working_space_matrix(color_space, illuminant, observer, adaptation, rgb_illum, to_xyz)


def working_space_matrix_custom(
    color_space: ColorSpace,
    white: Triplet,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    to_xyz: bool = True) -> tuple[tuple[float, ...], ...]:
    """### Returns the RGB <-> XYZ matrix of a color space, adapted to a white given as X, Y, Z values

    #### The same as `working_space_matrix`, except that the matrix is always adapted, so RGB white gives \
        exactly `white`, even when `white` is the color space's own white.

    ### Args:
        `color_space` (ColorSpace): The color space that the values will be calculated for
        `white` (Triplet): The X, Y, Z values of the white, in any scale (see `check_white`)
        `observer` (Observer, optional): The observer of `white`. Defaults to DEG_2.
        `adaptation` (Adaptation, optional): The adaptation method (matrix) to be used for the conversion.
            Defaults to BRADFORD.
        `to_xyz` (bool, optional): If the generated matrix will be used for converting to XYZ values or
                                    from XYZ values to something else. Defaults to True (Converting to XYZ).

    ### Returns:
        tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        A 3x3 conversion matrix in the form of a tuple
    """
    _, observer, color_space, adaptation, _ = refine_args(
        observer=observer, color_space=color_space, adaptation=adaptation)

    # check_white returns a tuple, which the cache needs
    return _working_space_matrix_custom(color_space, check_white(white, normalize=True), observer, adaptation, to_xyz)


def _native_matrix(color_space: ColorSpace) -> numpy.ndarray:
    """Returns the RGB -> XYZ matrix of a color space for its own white and the 2° observer"""
    # A published "to xyz", when the color space has one, is used as is. The published "to rgb" is
    # only kept for reference and calculated by the callers as the exact inverse of "to xyz".
    override = CS[color_space].get("override matrix")
    if override:
        return numpy.array(override["to xyz"])

    # Normalized primary matrix from the primaries and the color space's own white point:
    # M = P @ diag(inv(P) @ W). P holds the primaries as (x, y, z) columns, so there's no
    # division by a primary's y, which can be 0.
    xr, yr, xg, yg, xb, yb = tuple(CS[color_space]["primaries"].values())
    P = numpy.array(((xr, xg, xb), (yr, yg, yb), (1 - xr - yr, 1 - xg - yg, 1 - xb - yb)))
    xw, yw = CS[color_space]["whitepoint"]
    W = numpy.array((xw / yw, 1.0, (1 - xw - yw) / yw))
    return P @ numpy.diag(numpy.linalg.solve(P, W))


def _adapt_matrix(M: numpy.ndarray, white: tuple, observer: Observer, adaptation: Adaptation) -> numpy.ndarray:
    """Adapts an RGB -> XYZ matrix for the 2° observer to `white` (Y = 1) of `observer`"""
    if observer is Observer.DEG_10:
        return estimate_10_degrees(M, white, adaptation)
    # Start from the white the matrix itself gives (RGB 1, 1, 1 = the row sums), so RGB white
    # lands exactly on the requested white. Published matrices may use a slightly different
    # white than the table, like ICC D50 (0.9642, 1, 0.8249) for D50.
    return get_adaptation_matrix(M.sum(axis=1), white, adaptation) @ M


# Cached: the inverse and the adaptations cost about 80 µs per call, and conversions ask for the
# same few matrices again and again. They take the arguments already checked by refine_args and
# check_white, and return a tuple of tuples, so callers can't change a cached matrix.
@lru_cache(maxsize=256)
def _working_space_matrix(
    color_space: ColorSpace,
    illuminant: Illuminant,
    observer: Observer,
    adaptation: Adaptation,
    rgb_illum: Illuminant,
    to_xyz: bool) -> tuple[tuple[float, ...], ...]:
    """Calculates the matrix for `working_space_matrix`, with its arguments already checked"""
    override = CS[color_space].get("override matrix")
    if override and to_xyz and illuminant is rgb_illum and observer is Observer.DEG_2:
        return override["to xyz"]

    M = _native_matrix(color_space)
    if observer is Observer.DEG_10 or illuminant is not rgb_illum:
        M = _adapt_matrix(M, ILLUMINANTS[observer][illuminant], observer, adaptation)

    return tuple(tuple(i) for i in (M if to_xyz else pinv(M)))


@lru_cache(maxsize=256)
def _working_space_matrix_custom(
    color_space: ColorSpace,
    white: tuple,
    observer: Observer,
    adaptation: Adaptation,
    to_xyz: bool) -> tuple[tuple[float, ...], ...]:
    """Calculates the matrix for `working_space_matrix_custom`, with its arguments already checked"""
    M = _adapt_matrix(_native_matrix(color_space), white, observer, adaptation)
    return tuple(tuple(i) for i in (M if to_xyz else pinv(M)))
