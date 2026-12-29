"""The matrices of the chromatic adaptation and of the RGB color spaces, and the check of the illuminants, \
    observers, color spaces and adaptation methods, which reads the data tables"""
# pylint: disable=invalid-name
from functools import lru_cache

import numpy
from numpy.linalg import pinv

from .._internal import numeric
from ..data.adaptation_matrices import ADAPTATION_MATRICES, MAT_D65_10_TO_D50_2
from ..data.color_spaces import COLOR_SPACES as CS
from ..data.illuminants import ILLUMINANTS
from ..options import Adaptation, ColorSpace, Illuminant, MatrixSource, Observer
from ..types import Triplet, TupleTriplet


def check_colorimetry(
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
        tuple: Always 5 values: (illuminant, observer, color_space, adaptation, rgb_illum), where rgb_illum is \
            the illuminant of the chosen color_space. With the 10° observer, ICC_D50 and CSS_D50 become D50, \
            and CSS_D65 becomes D65. Arguments that weren't given (and rgb_illum without a color_space) are None.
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
        # ICC_D50, CSS_D50 and CSS_D65 are D50 and D65 rounded for the 2° observer. For 10°,
        # use the 10° values of D50 and D65.
        if observer is Observer.DEG_10 and illuminant in (Illuminant.ICC_D50, Illuminant.CSS_D50):
            illuminant = Illuminant.D50
        if observer is Observer.DEG_10 and illuminant is Illuminant.CSS_D65:
            illuminant = Illuminant.D65
        # Not every illuminant has values for the 10° observer. Without an observer, any illuminant
        # passes (the 2° table has them all).
        if illuminant not in ILLUMINANTS[observer or Observer.DEG_2]:
            raise ValueError(f"Illuminant {illuminant.name} has no {observer.value}° values! "
                             f"Please choose from:\n{[i.name for i in ILLUMINANTS[observer]]}")

    rgb_illum = None if color_space is None else CS[color_space].illuminant
    return illuminant, observer, color_space, adaptation, rgb_illum


def get_adaptation_matrix(
    wp_src: Triplet | numpy.ndarray,
    wp_dst: Triplet | numpy.ndarray,
    adaptation: Adaptation) -> numpy.ndarray:
    """### Returns the matrix that takes XYZ values from one white to another

    ### Args:
        `wp_src` (Triplet | numpy.ndarray): The X, Y, Z of the source white
        `wp_dst` (Triplet | numpy.ndarray): The X, Y, Z of the target white
        `adaptation` (Adaptation): The adaptation method

    ### Returns:
        numpy.ndarray: The 3x3 matrix

    ### References:
        - Bruce Lindbloom, the chromatic adaptation equations: http://brucelindbloom.com/Eqn_ChromAdapt.html
    """
    # Get the appropriate transformation matrix, [MsubA].
    Ma = ADAPTATION_MATRICES[adaptation]

    # Sharpened cone responses ~ rho gamma beta ~ sharpened r g b
    rgb_src = Ma @ wp_src
    rgb_dst = Ma @ wp_dst

    # Ratio of whitepoint sharpened responses
    m_rat = numpy.diag(rgb_dst / rgb_src)

    # Final transformation matrix
    return pinv(Ma) @ m_rat @ Ma


# Cached: the matrix costs about 70 microseconds per call, and conversions ask for the same few pairs of
# illuminants again and again. The arguments are already checked by check_colorimetry.
@lru_cache(maxsize=256)
def _get_illuminant_adaptation_matrix(
    illum_src: Illuminant,
    illum_dst: Illuminant,
    observer: Observer,
    adaptation: Adaptation) -> tuple[tuple[float, ...], ...]:
    """Returns the matrix that takes XYZ values from one illuminant to another, for `adapt_XYZ`"""
    whites = ILLUMINANTS[observer]
    matrix = get_adaptation_matrix(whites[illum_src], whites[illum_dst], adaptation)
    return tuple(tuple(row) for row in matrix.tolist())


def adapt_XYZ(
    XYZ: Triplet,
    illum_src: Illuminant,
    illum_dst: Illuminant,
    observer: Observer,
    adaptation: Adaptation) -> TupleTriplet:
    """### Takes XYZ values from one illuminant to another

    ### Args:
        `XYZ` (Triplet): X, Y, Z in any scale
        `illum_src` (Illuminant): The illuminant of the XYZ values, one with values for `observer`
        `illum_dst` (Illuminant): The illuminant to adapt them to, one with values for `observer`
        `observer` (Observer): The observer of both
        `adaptation` (Adaptation): The adaptation method

    ### Returns:
        TupleTriplet: X, Y, Z in the scale of the input. The same illuminant gives them unchanged.
    """
    if illum_src is illum_dst:
        return tuple(XYZ)
    return numeric.apply_matrix(_get_illuminant_adaptation_matrix(illum_src, illum_dst, observer, adaptation), XYZ)


def estimate_10_degrees(M: numpy.ndarray, white: Triplet, adaptation: Adaptation) -> numpy.ndarray:
    """### Turns an RGB -> XYZ matrix for the 2° observer into an estimate for the 10° observer

    ### Args:
        `M` (numpy.ndarray): An RGB -> XYZ matrix for the 2° observer, with any white
        `white` (Triplet): The 10° X, Y, Z of the output white, with Y = 1
        `adaptation` (Adaptation): The adaptation method for both white changes

    ### Returns:
        numpy.ndarray: The RGB -> XYZ matrix for the 10° observer. RGB white gives exactly `white`.

    ### References:
        - ICC White Paper 55, Table 1: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    # Start from the white the matrix itself gives (RGB 1, 1, 1 = the row sums)
    M = get_adaptation_matrix(M.sum(axis=1), ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50], adaptation) @ M
    M = numpy.linalg.solve(MAT_D65_10_TO_D50_2, M)
    # The white is now within about 1e-4 of the 10° D65 white
    return get_adaptation_matrix(M.sum(axis=1), white, adaptation) @ M


def _get_native_matrix(color_space: ColorSpace, matrix_source: MatrixSource) -> numpy.ndarray:
    """Returns the RGB -> XYZ matrix of a color space for its own white and the 2° observer

    ### References:
        - Bruce Lindbloom, the RGB to XYZ matrix: http://www.brucelindbloom.com/index.html?Eqn_RGB_XYZ_Matrix.html
        - SMPTE RP 177, the matrix derivation: https://pub.smpte.org/pub/rp177/rp0177-1993_stable2010.pdf
    """
    published = CS[color_space].published_matrices
    if matrix_source is MatrixSource.PUBLISHED and published:
        return numpy.array(published.to_XYZ)

    # Normalized primary matrix from the primaries and the white W: M = P @ diag(inv(P) @ W). P holds the
    # primaries as (x, y, z) columns, so there's no division by a primary's y, which can be 0.
    # PUBLISHED without a published matrix (Bruce RGB and Mac) falls back to the xy white.
    xr, yr, xg, yg, xb, yb = CS[color_space].primaries
    P = numpy.array(((xr, xg, xb), (yr, yg, yb), (1 - xr - yr, 1 - xg - yg, 1 - xb - yb)))
    if matrix_source is MatrixSource.CALCULATED_TABLE_WHITE:
        # The illuminant table has every illuminant for the 2° observer
        W = numpy.array(ILLUMINANTS[Observer.DEG_2][CS[color_space].illuminant])
    else: # MatrixSource.CALCULATED_XY_WHITE
        xw, yw = CS[color_space].whitepoint
        W = numpy.array((xw / yw, 1.0, (1 - xw - yw) / yw))
    return P @ numpy.diag(numpy.linalg.solve(P, W))


def _get_inverse_matrix(
    color_space: ColorSpace, matrix_source: MatrixSource, native: numpy.ndarray, M: numpy.ndarray) -> numpy.ndarray:
    """Returns the XYZ -> RGB matrix for the RGB -> XYZ matrix `M`, an adaptation of `native`"""
    published = CS[color_space].published_matrices
    if matrix_source is not MatrixSource.PUBLISHED or not published:
        return pinv(M)
    to_rgb = numpy.array(published.to_RGB)
    if M is native:
        return to_rgb
    # M = adaptation @ native, so its inverse is inv(native) @ inv(adaptation), with the printed to_RGB
    # in place of inv(native)
    return to_rgb @ pinv(M @ pinv(native))


def _adapt_matrix(M: numpy.ndarray, white: Triplet, observer: Observer, adaptation: Adaptation) -> numpy.ndarray:
    """Adapts an RGB -> XYZ matrix for the 2° observer to `white` (Y = 1) of `observer`

    ### References:
        - Bruce Lindbloom, the chromatic adaptation equations: http://brucelindbloom.com/index.html?Eqn_ChromAdapt.html
        - ICC White Paper 55, for the 10° observer: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    if observer is Observer.DEG_10:
        return estimate_10_degrees(M, white, adaptation)
    # Start from the white the matrix itself gives (RGB 1, 1, 1 = the row sums), so RGB white
    # lands exactly on the requested white. The color space's xy white point can differ slightly
    # from the table's white for the same illuminant.
    return get_adaptation_matrix(M.sum(axis=1), white, adaptation) @ M


# Cached: the inverse and the adaptations cost about 80 µs per call, and conversions ask for the
# same few matrices again and again. They take the arguments already checked by check_colorimetry
# and check_white, and return a tuple of tuples, so callers can't change a cached matrix. Pass their
# arguments by position: the cache keeps a call with names as a separate one.
@lru_cache(maxsize=256)
def get_working_space_matrix(
    color_space: ColorSpace,
    illuminant: Illuminant,
    observer: Observer,
    adaptation: Adaptation,
    to_xyz: bool,
    matrix_source: MatrixSource) -> tuple[tuple[float, ...], ...]:
    """### Returns the RGB <-> XYZ matrix of a color space, adapted to an illuminant

    ### Args:
        `color_space` (ColorSpace): The color space
        `illuminant` (Illuminant): The illuminant of the X, Y, Z values, one with values for `observer`
        `observer` (Observer): The observer of the X, Y, Z values
        `adaptation` (Adaptation): The adaptation method
        `to_xyz` (bool): True gives the RGB -> XYZ matrix, False the XYZ -> RGB one
        `matrix_source` (MatrixSource): Where the matrix comes from

    ### Returns:
        tuple[tuple[float, ...], ...]: The 3x3 matrix
    """
    # A matrix printed for this white keeps its document's adaptation
    published = CS[color_space].published_matrices
    adapted = published.to_XYZ_adapted.get(illuminant) if published else None
    if matrix_source is MatrixSource.PUBLISHED and observer is Observer.DEG_2 and adapted:
        M = numpy.array(adapted)
        return tuple(tuple(float(i) for i in row) for row in (M if to_xyz else pinv(M)))

    native = M = _get_native_matrix(color_space, matrix_source)
    if observer is Observer.DEG_10 or illuminant is not CS[color_space].illuminant:
        M = _adapt_matrix(native, ILLUMINANTS[observer][illuminant], observer, adaptation)

    M = M if to_xyz else _get_inverse_matrix(color_space, matrix_source, native, M)
    return tuple(tuple(row) for row in M.tolist())


@lru_cache(maxsize=256)
def get_working_space_matrix_custom(
    color_space: ColorSpace,
    white: TupleTriplet,
    observer: Observer,
    adaptation: Adaptation,
    to_xyz: bool,
    matrix_source: MatrixSource) -> tuple[tuple[float, ...], ...]:
    """### Returns the RGB <-> XYZ matrix of a color space, adapted to a white given as X, Y, Z values

    ### Args:
        `color_space` (ColorSpace): The color space
        `white` (TupleTriplet): The X, Y, Z of the white, with Y = 1. A tuple, which the cache needs.
        `observer` (Observer): The observer of `white`
        `adaptation` (Adaptation): The adaptation method
        `to_xyz` (bool): True gives the RGB -> XYZ matrix, False the XYZ -> RGB one
        `matrix_source` (MatrixSource): Where the matrix comes from

    ### Returns:
        tuple[tuple[float, ...], ...]: The 3x3 matrix
    """
    native = _get_native_matrix(color_space, matrix_source)
    M = _adapt_matrix(native, white, observer, adaptation)
    M = M if to_xyz else _get_inverse_matrix(color_space, matrix_source, native, M)
    return tuple(tuple(row) for row in M.tolist())


@lru_cache(maxsize=256)
def get_conversion_matrix(
    source: ColorSpace,
    target: ColorSpace,
    adaptation: Adaptation,
    matrix_source: MatrixSource) -> tuple[tuple[float, ...], ...]:
    """### Returns the matrix from the linear RGB values of one color space to the linear RGB values of another

    ### Args:
        `source` (ColorSpace): The color space of the input values
        `target` (ColorSpace): The color space of the output values
        `adaptation` (Adaptation): The adaptation method from the source's white to the target's
        `matrix_source` (MatrixSource): Where the matrices come from

    ### Returns:
        tuple[tuple[float, ...], ...]: The 3x3 matrix, for RGB values as a column
    """
    if all(getattr(CS[source], field) == getattr(CS[target], field)
           for field in ("primaries", "whitepoint", "illuminant")):
        return tuple(tuple(float(i == j) for j in range(3)) for i in range(3))

    if matrix_source is MatrixSource.PUBLISHED:
        published = CS[source].published_matrices
        printed = published.to_color_spaces.get(target) if published else None
        if printed:
            return tuple(tuple(float(i) for i in row) for row in printed)
        published = CS[target].published_matrices
        printed = published.to_color_spaces.get(source) if published else None
        if printed:
            return tuple(tuple(float(i) for i in row) for row in pinv(numpy.array(printed)))

    # RGB values are 2° colorimetry, so both matrices are for the 2° observer
    to_xyz = _get_native_matrix(source, matrix_source)
    native = _get_native_matrix(target, matrix_source)
    from_xyz = _get_inverse_matrix(target, matrix_source, native, native)
    if CS[source].whitepoint != CS[target].whitepoint:
        # Adapt between the whites the two matrices give (RGB 1, 1, 1 = the row sums), so white stays white and
        # a round trip is exact. The white of the illuminant table can differ slightly from both.
        to_xyz = get_adaptation_matrix(to_xyz.sum(axis=1), native.sum(axis=1), adaptation) @ to_xyz
    return tuple(tuple(row) for row in (from_xyz @ to_xyz).tolist())
