"""The matrices of the chromatic adaptation and of the RGB color spaces, and the check of the whites, \
    observers, color spaces and adaptation methods, which reads the data tables"""
# pylint: disable=invalid-name
from functools import lru_cache
from typing import Any, Final

import numpy
from numpy.linalg import pinv

from .._internal import inputs, numeric
from ..data.adaptation_matrices import ADAPTATION_MATRICES, MAT_D65_10_TO_D50_2
from ..data.color_spaces import COLOR_SPACES as CS
from ..data.illuminants import ILLUMINANTS
from ..options import Adaptation, ColorSpace, Illuminant, MatrixSource, Observer
from ..types import Triplet, TupleTriplet

# The default of check_colorimetry's arguments. It isn't None, so that a None from the user raises an error.
_NOT_GIVEN: Final[Any] = object()


def check_colorimetry(
    *,
    white: Illuminant | Triplet | numpy.ndarray = _NOT_GIVEN,
    observer: Observer = _NOT_GIVEN,
    color_space: ColorSpace = _NOT_GIVEN,
    adaptation: Adaptation = _NOT_GIVEN) -> tuple:
    """### Checks that the arguments are members of their enums, and that the white is one with \
        values for the observer, or X, Y, Z values

    ### Args:
        `white` (Illuminant | Triplet | numpy.ndarray): The white, an `Illuminant` member or X, Y, Z in any scale
        `observer` (Observer): The observer
        `color_space` (ColorSpace): The color space
        `adaptation` (Adaptation): The adaptation method

    ### All arguments are optional, so the function can be used for any combination of them

    ### Raises:
        TypeError: If an argument isn't a member of its enum, or the white isn't one and isn't 3 numbers either
        ValueError: If the white has no values for the observer, or its X, Y, Z aren't 3 finite numbers above 0

    ### Returns:
        tuple: Always 5 values: (white, observer, color_space, adaptation, rgb_illum), where \
            rgb_illum is the illuminant of the chosen color_space. With the 10° observer, ICC_D50 \
            and CSS_D50 become D50, and CSS_D65 becomes D65. A white given as X, Y, Z becomes a tuple \
            with Y = 1. Arguments that weren't given (and rgb_illum without a color_space) are None.
    """
    if white is _NOT_GIVEN:
        white = None
    elif not isinstance(white, Illuminant):
        if not isinstance(white, (tuple, list, numpy.ndarray)):
            raise TypeError(f"White must be X, Y, Z values or an Illuminant member, one of: {[i.name for i in Illuminant]}")
        white = inputs.check_white(white, normalize=True)
    if observer is _NOT_GIVEN:
        observer = None
    elif not isinstance(observer, Observer):
        raise TypeError(f"Observer must be an Observer member, one of: {[i.name for i in Observer]}")
    if adaptation is _NOT_GIVEN:
        adaptation = None
    elif not isinstance(adaptation, Adaptation):
        raise TypeError(f"Adaptation must be an Adaptation member, one of: {[i.name for i in Adaptation]}")
    if color_space is _NOT_GIVEN:
        color_space = None
    elif not isinstance(color_space, ColorSpace):
        raise TypeError("Color space must be a ColorSpace member!")

    if isinstance(white, Illuminant):
        # ICC_D50, CSS_D50 and CSS_D65 are D50 and D65 rounded for the 2° observer. For 10°,
        # use the 10° values of D50 and D65.
        if observer is Observer.DEG_10 and white in (Illuminant.ICC_D50, Illuminant.CSS_D50):
            white = Illuminant.D50
        if observer is Observer.DEG_10 and white is Illuminant.CSS_D65:
            white = Illuminant.D65
        # Not every illuminant has values for the 10° observer. Without an observer, any illuminant
        # passes (the 2° table has them all).
        if white not in ILLUMINANTS[observer or Observer.DEG_2]:
            raise ValueError(f"Illuminant {white.name} has no {observer.value}° values! "
                             f"Please choose from:\n{[i.name for i in ILLUMINANTS[observer]]}")

    rgb_illum = None if color_space is None else CS[color_space].illuminant
    return white, observer, color_space, adaptation, rgb_illum


def get_white_values(white: Illuminant | TupleTriplet, observer: Observer) -> TupleTriplet:
    """Returns the X, Y, Z (Y = 1) of a white from `check_colorimetry`: an `Illuminant` member with values for \
        `observer`, or X, Y, Z values, which are returned as they are"""
    return ILLUMINANTS[observer][white] if isinstance(white, Illuminant) else white


def get_adaptation_matrix(
    white_src: Triplet | numpy.ndarray,
    white_dst: Triplet | numpy.ndarray,
    adaptation: Adaptation) -> numpy.ndarray:
    """### Returns the matrix that takes XYZ values from one white to another

    ### Args:
        `white_src` (Triplet | numpy.ndarray): The X, Y, Z of the source white
        `white_dst` (Triplet | numpy.ndarray): The X, Y, Z of the target white
        `adaptation` (Adaptation): The adaptation method

    ### Returns:
        numpy.ndarray: The 3x3 matrix

    ### References:
        - Bruce Lindbloom, the chromatic adaptation equations: http://brucelindbloom.com/Eqn_ChromAdapt.html
    """
    # Get the appropriate transformation matrix, [MsubA].
    Ma = numpy.array(ADAPTATION_MATRICES[adaptation])

    # Sharpened cone responses ~ rho gamma beta ~ sharpened r g b
    rgb_src = Ma @ white_src
    rgb_dst = Ma @ white_dst

    # Ratio of whitepoint sharpened responses
    m_rat = numpy.diag(rgb_dst / rgb_src)

    # Final transformation matrix
    return pinv(Ma) @ m_rat @ Ma


# Cached: the matrix costs about 70 microseconds per call, and conversions ask for the same few pairs of
# whites again and again. The arguments are already checked by check_colorimetry.
@lru_cache(maxsize=256)
def _get_cached_adaptation_matrix(
    white_src: Illuminant | TupleTriplet,
    white_dst: Illuminant | TupleTriplet,
    observer: Observer,
    adaptation: Adaptation) -> tuple[tuple[float, ...], ...]:
    """Returns the matrix that takes XYZ values from one white to another, for `adapt_XYZ`"""
    matrix = get_adaptation_matrix(
        get_white_values(white_src, observer), get_white_values(white_dst, observer), adaptation)
    return tuple(tuple(row) for row in matrix.tolist())


def adapt_XYZ(
    XYZ: Triplet,
    white_src: Illuminant | TupleTriplet,
    white_dst: Illuminant | TupleTriplet,
    observer: Observer,
    adaptation: Adaptation) -> TupleTriplet:
    """### Takes XYZ values from one white to another

    ### Args:
        `XYZ` (Triplet): X, Y, Z in any scale
        `white_src` (Illuminant | TupleTriplet): The white of the XYZ values, from `check_colorimetry`
        `white_dst` (Illuminant | TupleTriplet): The white to adapt them to, from `check_colorimetry`
        `observer` (Observer): The observer of both
        `adaptation` (Adaptation): The adaptation method

    ### Returns:
        TupleTriplet: X, Y, Z in the scale of the input. The same white gives them unchanged.
    """
    if white_src == white_dst:
        return tuple(XYZ)
    return numeric.apply_matrix(_get_cached_adaptation_matrix(white_src, white_dst, observer, adaptation), XYZ)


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
# same few matrices again and again. They take the arguments already checked by check_colorimetry,
# and return a tuple of tuples, so callers can't change a cached matrix. Pass their arguments by
# position: the cache keeps a call with names as a separate one.
@lru_cache(maxsize=256)
def get_working_space_matrix(
    color_space: ColorSpace,
    white: Illuminant | TupleTriplet,
    observer: Observer,
    adaptation: Adaptation,
    to_xyz: bool,
    matrix_source: MatrixSource) -> tuple[tuple[float, ...], ...]:
    """### Returns the RGB <-> XYZ matrix of a color space, adapted to a white

    ### Args:
        `color_space` (ColorSpace): The color space
        `white` (Illuminant | TupleTriplet): The white of the X, Y, Z values, from `check_colorimetry`
        `observer` (Observer): The observer of the X, Y, Z values
        `adaptation` (Adaptation): The adaptation method
        `to_xyz` (bool): True gives the RGB -> XYZ matrix, False the XYZ -> RGB one
        `matrix_source` (MatrixSource): Where the matrix comes from

    ### Returns:
        tuple[tuple[float, ...], ...]: The 3x3 matrix
    """
    # A matrix printed for this white keeps its document's adaptation
    published = CS[color_space].published_matrices
    adapted = published.to_XYZ_adapted.get(white) if published else None
    if matrix_source is MatrixSource.PUBLISHED and observer is Observer.DEG_2 and adapted:
        M = numpy.array(adapted)
        return tuple(tuple(float(i) for i in row) for row in (M if to_xyz else pinv(M)))

    native = M = _get_native_matrix(color_space, matrix_source)
    # Only the member of the color space's own illuminant keeps the matrix as it is. X, Y, Z values are always
    # adapted to, so RGB white gives exactly those values.
    if observer is Observer.DEG_10 or white is not CS[color_space].illuminant:
        M = _adapt_matrix(native, get_white_values(white, observer), observer, adaptation)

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
