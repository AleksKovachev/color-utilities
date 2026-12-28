"""
This module contains helper functions for converting to and from XYZ: chromatic adaptation and the
RGB <-> XYZ matrices of the color spaces. Their data is in the data package.
"""
# pylint: disable=invalid-name, unsubscriptable-object

# More information: https://ninedegreesbelow.com/photography/srgb-color-space-to-profile.html
# More information: https://www.easyrgb.com/en/math.php


from functools import lru_cache

import numpy
from numpy.linalg import pinv

from ._internal import inputs
from ._kernels import colorimetry as colorimetry_kernels
from .constants import Adaptation, ColorSpace, Illuminant, MatrixSource, Observer
from .data.adaptation_matrices import ADAPTATION_MATRICES, MAT_D65_10_TO_D50_2
from .data.color_spaces import COLOR_SPACES as CS
from .data.illuminants import ILLUMINANTS
from .settings import settings
from .types import Triplet, TupleTriplet

__all__ = ["get_adaptation_matrix", "apply_chromatic_adaptation", "check_white",
    "estimate_10_degrees", "get_working_space_matrix", "get_working_space_matrix_custom", "get_conversion_matrix"]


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
    wp_src = numpy.array(check_white(wp_src, normalize=False))
    wp_dst = numpy.array(check_white(wp_dst, normalize=False))

    # Get the appropriate transformation matrix, [MsubA].
    Ma = ADAPTATION_MATRICES[adaptation]

    # Sharpened cone responses ~ rho gamma beta ~ sharpened r g b
    rgb_src = Ma @ wp_src
    rgb_dst = Ma @ wp_dst

    # Ratio of whitepoint sharpened responses
    m_rat = numpy.diag(rgb_dst / rgb_src)

    # Final transformation matrix
    return pinv(Ma) @ m_rat @ Ma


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
    transform_matrix = get_adaptation_matrix(wp_src, wp_dst, adaptation)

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
        ValueError: If there aren't 3 values, or a value isn't a finite number greater than 0

    ### Returns:
        TupleTriplet: X, Y, Z of the white as floats
    """
    X, Y, Z = (float(i) for i in inputs.check_numbers((white,), 3, "The X, Y, Z of the white"))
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

    ### References:
        - ICC White Paper 55, Table 1: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    M = numpy.asarray(M)
    # Start from the white the matrix itself gives (RGB 1, 1, 1 = the row sums)
    M = get_adaptation_matrix(M.sum(axis=1), ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50], adaptation) @ M
    M = numpy.linalg.solve(MAT_D65_10_TO_D50_2, M)
    # The white is now within about 1e-4 of the 10° D65 white
    return get_adaptation_matrix(M.sum(axis=1), white, adaptation) @ M


def get_working_space_matrix(
    color_space: ColorSpace,
    illuminant: Illuminant | None = None,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    to_xyz: bool = True) -> tuple[tuple[float, ...], ...]:
    """### Returns the RGB <-> XYZ matrix of a color space, adapted to the requested illuminant

    #### How the matrix is found
    * `settings.matrix_source` picks it (see `MatrixSource`): calculated from the color space's \
        "primaries" at full precision, with the white of its illuminant in the illuminant table \
        (the default) or its own xy "whitepoint", or the "published matrix" of its standard
    * If `illuminant` isn't the color space's own illuminant, the matrix is chromatically adapted \
        to it with `adaptation`
    * The XYZ -> RGB matrix is the exact inverse of that matrix. With `PUBLISHED`, it's the printed \
        "to RGB" matrix instead, with the same adaptation undone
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
        the `"to"` matrices of `COLOR_SPACES`. A printed matrix keeps the chromatic adaptation its \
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
    published = CS[color_space].get("published matrix")
    if matrix_source is MatrixSource.PUBLISHED and published:
        return numpy.array(published["to XYZ"])

    # Normalized primary matrix from the primaries and the white W: M = P @ diag(inv(P) @ W). P holds the
    # primaries as (x, y, z) columns, so there's no division by a primary's y, which can be 0.
    # PUBLISHED without a published matrix (Bruce RGB and Mac) falls back to the xy white.
    xr, yr, xg, yg, xb, yb = tuple(CS[color_space]["primaries"].values())
    P = numpy.array(((xr, xg, xb), (yr, yg, yb), (1 - xr - yr, 1 - xg - yg, 1 - xb - yb)))
    if matrix_source is MatrixSource.CALCULATED_TABLE_WHITE:
        # The illuminant table has every illuminant for the 2° observer
        W = numpy.array(ILLUMINANTS[Observer.DEG_2][CS[color_space]["illuminant"]])
    else: # MatrixSource.CALCULATED_XY_WHITE
        xw, yw = CS[color_space]["whitepoint"]
        W = numpy.array((xw / yw, 1.0, (1 - xw - yw) / yw))
    return P @ numpy.diag(numpy.linalg.solve(P, W))


def _get_inverse_matrix(
    color_space: ColorSpace, matrix_source: MatrixSource, native: numpy.ndarray, M: numpy.ndarray) -> numpy.ndarray:
    """Returns the XYZ -> RGB matrix for the RGB -> XYZ matrix `M`, an adaptation of `native`"""
    published = CS[color_space].get("published matrix")
    if matrix_source is not MatrixSource.PUBLISHED or not published:
        return pinv(M)
    to_rgb = numpy.array(published["to RGB"])
    if M is native:
        return to_rgb
    # M = adaptation @ native, so its inverse is inv(native) @ inv(adaptation), with the printed "to RGB"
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
    adapted = CS[color_space].get("published matrix", {}).get("to XYZ adapted", {}).get(illuminant)
    if matrix_source is MatrixSource.PUBLISHED and observer is Observer.DEG_2 and adapted:
        M = numpy.array(adapted)
        return tuple(tuple(float(i) for i in row) for row in (M if to_xyz else pinv(M)))

    native = M = _get_native_matrix(color_space, matrix_source)
    if observer is Observer.DEG_10 or illuminant is not rgb_illum:
        M = _adapt_matrix(native, ILLUMINANTS[observer][illuminant], observer, adaptation)

    return tuple(tuple(i) for i in (M if to_xyz else _get_inverse_matrix(color_space, matrix_source, native, M)))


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
    return tuple(tuple(i) for i in (M if to_xyz else _get_inverse_matrix(color_space, matrix_source, native, M)))


@lru_cache(maxsize=256)
def _get_conversion_matrix(
    source: ColorSpace,
    target: ColorSpace,
    adaptation: Adaptation,
    matrix_source: MatrixSource) -> tuple[tuple[float, ...], ...]:
    """Calculates the matrix for `get_conversion_matrix`, with its arguments already checked"""
    if all(CS[source].get(key) == CS[target].get(key) for key in ("primaries", "whitepoint", "illuminant")):
        return tuple(tuple(float(i == j) for j in range(3)) for i in range(3))

    if matrix_source is MatrixSource.PUBLISHED:
        printed = CS[source].get("published matrix", {}).get("to", {}).get(target)
        if printed:
            return tuple(tuple(float(i) for i in row) for row in printed)
        printed = CS[target].get("published matrix", {}).get("to", {}).get(source)
        if printed:
            return tuple(tuple(float(i) for i in row) for row in pinv(numpy.array(printed)))

    # RGB values are 2° colorimetry, so both matrices are for the 2° observer
    white = CS[target]["illuminant"]
    to_xyz = get_working_space_matrix(source, white, Observer.DEG_2, adaptation, to_xyz=True)
    from_xyz = get_working_space_matrix(target, white, Observer.DEG_2, adaptation, to_xyz=False)
    return tuple(tuple(float(i) for i in row) for row in numpy.array(from_xyz) @ numpy.array(to_xyz))
