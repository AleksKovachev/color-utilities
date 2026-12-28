"""The RGB <-> XYZ matrices of the color spaces, and the matrices from one color space's RGB to another's"""
# pylint: disable=invalid-name

# More information: https://ninedegreesbelow.com/photography/srgb-color-space-to-profile.html
# More information: https://www.easyrgb.com/en/math.php

from functools import lru_cache

import numpy
from numpy.linalg import pinv

from .adaptation import check_white, estimate_10_degrees, get_adaptation_matrix
from .._kernels import colorimetry as colorimetry_kernels
from ..data.color_spaces import COLOR_SPACES as CS
from ..data.illuminants import ILLUMINANTS
from ..options import Adaptation, ColorSpace, Illuminant, MatrixSource, Observer
from ..settings import settings
from ..types import Triplet

__all__ = ["get_working_space_matrix", "get_working_space_matrix_custom", "get_conversion_matrix"]


def get_working_space_matrix(
    color_space: ColorSpace,
    illuminant: Illuminant | None = None,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    to_xyz: bool = True) -> tuple[tuple[float, ...], ...]:
    """### Returns the RGB <-> XYZ matrix of a color space, adapted to the requested illuminant

    #### How the matrix is found
    * `settings.matrix_source` picks it (see `MatrixSource`): calculated from the color space's \
        `primaries` at full precision, with the white of its illuminant in the illuminant table \
        (the default) or its own xy `whitepoint`, or one of the `published_matrices` of its standard
    * If `illuminant` isn't the color space's own illuminant, the matrix is chromatically adapted \
        to it with `adaptation`
    * The XYZ -> RGB matrix is the exact inverse of that matrix. With `PUBLISHED`, it's the printed \
        `to_RGB` matrix instead, with the same adaptation undone
    * With `PUBLISHED` and the 2° observer, a matrix a document prints for the requested illuminant is used \
        instead of an adaptation, and its inverse for XYZ -> RGB: the ICC's sRGB -> XYZ matrix for the \
        `ICC_D50` white of ICC profiles. It keeps the ICC's Bradford adaptation, whatever `adaptation` says.
    * For the 2° observer, the adaptation starts from the white the matrix itself gives, so RGB \
        white becomes exactly the requested illuminant's white
    * For the 10° observer, the matrix is an estimate made with `estimate_10_degrees` (ICC White \
        Paper 55): RGB colors define 2° colorimetry, and exact 10° values need spectral data

    #### In every matrix converting to XYZ, the sum of all values in a row equals the illuminant's corresponding value
    * Example: ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041))
    * D65, observer2 = (0.95047, 1.00000, 1.08883)

    ### Args:
        `color_space` (ColorSpace): The color space that the values will be calculated for
        `illuminant` (Illuminant, optional): The illuminant of the X, Y, Z values we want to convert to/from. \
                                    Defaults to the color space's own illuminant.
        `observer` (Observer, optional): The observer of the X, Y, Z values we want to convert to/from. \
                                    Defaults to DEG_2.
        `adaptation` (Adaptation, optional): The adaptation method (matrix) to be used for the conversion. \
            Defaults to BRADFORD.
        `to_xyz` (bool, optional): If the generated matrix will be used for converting to XYZ values or \
                                    from XYZ values to something else. Defaults to True (Converting to XYZ).

    The illuminants and observers are described in the Illuminant and Observer enums.

    The adaptation methods are described in the Adaptation enum.

    ### Returns:
        tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        A 3x3 conversion matrix in the form of a tuple

    ### References:
        - Bruce Lindbloom, the RGB to XYZ matrix: http://www.brucelindbloom.com/index.html?Eqn_RGB_XYZ_Matrix.html
        - Bruce Lindbloom, the chromatic adaptation equations: http://brucelindbloom.com/index.html?Eqn_ChromAdapt.html
        - The ICC's chromatic adaptation tag: https://www.color.org/chadtag/
        - The ICC's sRGB note, B.2, the sRGB -> XYZ matrix for ICC D50: \
            https://registry.color.org/rgb-registry/files/sRGB.pdf
        - ICC White Paper 55, profiling with D65 and the 10 degree observer: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """

    # If target illuminant isn't specified, assume it's the color space's default illuminant
    if illuminant is None:
        illuminant = colorimetry_kernels.check_colorimetry(color_space=color_space)[4]

    illuminant, observer, color_space, adaptation, rgb_illum = colorimetry_kernels.check_colorimetry(
        illuminant=illuminant, observer=observer, color_space=color_space, adaptation=adaptation)

    return _get_working_space_matrix(
        color_space, illuminant, observer, adaptation, rgb_illum, to_xyz, settings.matrix_source)


def get_working_space_matrix_custom(
    color_space: ColorSpace,
    white: Triplet,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    to_xyz: bool = True) -> tuple[tuple[float, ...], ...]:
    """### Returns the RGB <-> XYZ matrix of a color space, adapted to a white given as X, Y, Z values

    #### The same as `get_working_space_matrix` (`settings.matrix_source` picks the matrix), except \
        that the matrix is always adapted, so RGB white gives exactly `white`, even when `white` is \
        the color space's own white.

    ### Args:
        `color_space` (ColorSpace): The color space that the values will be calculated for
        `white` (Triplet): The X, Y, Z values of the white, in any scale (see `check_white`)
        `observer` (Observer, optional): The observer of `white`. Defaults to DEG_2.
        `adaptation` (Adaptation, optional): The adaptation method (matrix) to be used for the \
            conversion. Defaults to BRADFORD.
        `to_xyz` (bool, optional): If the generated matrix will be used for converting to XYZ \
            values or from XYZ values to something else. Defaults to True (Converting to XYZ).

    ### Returns:
        tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        A 3x3 conversion matrix in the form of a tuple

    ### References:
        - The references of `get_working_space_matrix`
    """
    _, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        observer=observer, color_space=color_space, adaptation=adaptation)

    # check_white returns a tuple, which the cache needs
    return _get_working_space_matrix_custom(color_space, check_white(white, normalize=True), observer, adaptation, to_xyz,
                                        settings.matrix_source)


def get_conversion_matrix(
    source: ColorSpace,
    target: ColorSpace,
    adaptation = Adaptation.BRADFORD) -> tuple[tuple[float, ...], ...]:
    """### Returns the matrix from the linear RGB values of one color space to the linear RGB values of another

    #### How the matrix is found
    * Two color spaces with the same primaries and white get the identity matrix: only their \
        transfer functions differ, as for ACEScg and ACEScct.
    * With `settings.matrix_source` set to `PUBLISHED`, a document's printed matrix for the pair is \
        used when there is one, or the inverse of the one printed for the other direction. They're \
        the `to_color_spaces` matrices of `COLOR_SPACES`. A printed matrix keeps the chromatic adaptation its \
        document chose, so `adaptation` doesn't change it.
    * Otherwise, the source's RGB -> XYZ matrix adapted to the target's white with `adaptation`, \
        followed by the target's XYZ -> RGB matrix, both as `get_working_space_matrix` finds them.

    ### Args:
        `source` (ColorSpace): The color space of the input values
        `target` (ColorSpace): The color space of the output values
        `adaptation` (Adaptation, optional): The adaptation method from the source's white to the \
            target's. Defaults to BRADFORD.

    ### Raises:
        TypeError: If an argument isn't a member of its enum

    ### Returns:
        tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]: \
            The 3x3 matrix, for RGB values as a column

    ### References:
        - The references of `get_working_space_matrix`
        - ITU-R BT.2087-0, M2 (Rec. 709 to Rec. 2020): \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2087-0-201510-I!!PDF-E.pdf
        - ITU-R BT.2407-0, 2.2 (Rec. 2020 to Rec. 709): \
            https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2407-2017-PDF-E.pdf
        - ACES S-2014-004, 4.6 (ACES2065-1 to and from AP1): http://j.mp/S-2014-004
        - The camera makers' documents linked in `data/color_spaces.py` (ARRI, DJI, Panasonic and RED)
    """
    _, _, source, adaptation, _ = colorimetry_kernels.check_colorimetry(color_space=source, adaptation=adaptation)
    target = colorimetry_kernels.check_colorimetry(color_space=target)[2]
    return _get_conversion_matrix(source, target, adaptation, settings.matrix_source)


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


def _adapt_matrix(M: numpy.ndarray, white: tuple, observer: Observer, adaptation: Adaptation) -> numpy.ndarray:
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
# same few matrices again and again. They take the arguments already checked by check_colorimetry and
# check_white, and return a tuple of tuples, so callers can't change a cached matrix.
@lru_cache(maxsize=256)
def _get_working_space_matrix(
    color_space: ColorSpace,
    illuminant: Illuminant,
    observer: Observer,
    adaptation: Adaptation,
    rgb_illum: Illuminant,
    to_xyz: bool,
    matrix_source: MatrixSource) -> tuple[tuple[float, ...], ...]:
    """Calculates the matrix for `get_working_space_matrix`, with its arguments already checked"""
    # A matrix printed for this white keeps its document's adaptation
    published = CS[color_space].published_matrices
    adapted = published.to_XYZ_adapted.get(illuminant) if published else None
    if matrix_source is MatrixSource.PUBLISHED and observer is Observer.DEG_2 and adapted:
        M = numpy.array(adapted)
        return tuple(tuple(float(i) for i in row) for row in (M if to_xyz else pinv(M)))

    native = M = _get_native_matrix(color_space, matrix_source)
    if observer is Observer.DEG_10 or illuminant is not rgb_illum:
        M = _adapt_matrix(native, ILLUMINANTS[observer][illuminant], observer, adaptation)

    M = M if to_xyz else _get_inverse_matrix(color_space, matrix_source, native, M)
    return tuple(tuple(row) for row in M.tolist())


@lru_cache(maxsize=256)
def _get_working_space_matrix_custom(
    color_space: ColorSpace,
    white: tuple,
    observer: Observer,
    adaptation: Adaptation,
    to_xyz: bool,
    matrix_source: MatrixSource) -> tuple[tuple[float, ...], ...]:
    """Calculates the matrix for `get_working_space_matrix_custom`, with its arguments already checked"""
    native = _get_native_matrix(color_space, matrix_source)
    M = _adapt_matrix(native, white, observer, adaptation)
    M = M if to_xyz else _get_inverse_matrix(color_space, matrix_source, native, M)
    return tuple(tuple(row) for row in M.tolist())


@lru_cache(maxsize=256)
def _get_conversion_matrix(
    source: ColorSpace,
    target: ColorSpace,
    adaptation: Adaptation,
    matrix_source: MatrixSource) -> tuple[tuple[float, ...], ...]:
    """Calculates the matrix for `get_conversion_matrix`, with its arguments already checked"""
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
    white = CS[target].illuminant
    to_xyz = get_working_space_matrix(source, white, Observer.DEG_2, adaptation, to_xyz=True)
    from_xyz = get_working_space_matrix(target, white, Observer.DEG_2, adaptation, to_xyz=False)
    return tuple(tuple(float(i) for i in row) for row in numpy.matmul(from_xyz, to_xyz))
