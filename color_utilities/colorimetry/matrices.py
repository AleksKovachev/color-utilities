"""The RGB <-> XYZ matrices of the color spaces, and the matrices from one color space's RGB to another's"""
# pylint: disable=invalid-name

# More information: https://ninedegreesbelow.com/photography/srgb-color-space-to-profile.html
# More information: https://www.easyrgb.com/en/math.php

from .._internal import inputs
from .._kernels import colorimetry as colorimetry_kernels
from ..options import Adaptation, ColorSpace, Illuminant, Observer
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

    illuminant, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        illuminant=illuminant, observer=observer, color_space=color_space, adaptation=adaptation)

    return colorimetry_kernels.get_working_space_matrix(
        color_space, illuminant, observer, adaptation, to_xyz, settings.matrix_source)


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
        `white` (Triplet): The X, Y, Z values of the white, in any scale: \
            (95.047, 100, 108.883) and (0.95047, 1, 1.08883) are the same white.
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
    white = inputs.check_white(white, normalize=True)

    return colorimetry_kernels.get_working_space_matrix_custom(
        color_space, white, observer, adaptation, to_xyz, settings.matrix_source)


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
        the `to_color_spaces` matrices of `COLOR_SPACES`. A printed matrix keeps the chromatic \
        adaptation its document chose, so `adaptation` doesn't change it.
    * Otherwise, the source's RGB -> XYZ matrix adapted to the target's white with `adaptation`, \
        followed by the target's XYZ -> RGB matrix. Both are the matrices \
        `get_working_space_matrix` gives for the color space's own illuminant.
    * The whites of the adaptation are the ones of the two matrices, not of the illuminant table, so white \
        stays white and a round trip with calculated matrices is exact. Going through X, Y, Z values \
        in an illuminant of the table can give slightly different results when the two whites differ.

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
    return colorimetry_kernels.get_conversion_matrix(source, target, adaptation, settings.matrix_source)
