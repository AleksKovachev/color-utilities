"""The data of the RGB color spaces: a record of each one, by its `ColorSpace` member"""
# More: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
# More: https://en.wikipedia.org/wiki/RGB_color_spaces

from collections.abc import Callable, Mapping
from functools import partial
from types import MappingProxyType
from typing import Final, NamedTuple

from .. import transfer_functions as tf
from .._kernels.transfer_functions import aces as aces_kernels
from .._kernels.transfer_functions import camera as camera_kernels
from .._kernels.transfer_functions import display as display_kernels
from .._kernels.transfer_functions import hdr as hdr_kernels
from .._kernels.transfer_functions import photo as photo_kernels
from ..options import ColorSpace, Illuminant

__all__ = ["COLOR_SPACES", "RGBColorSpace", "Primaries", "PublishedMatrices"]

#! The primaries only have x and y values because z = 1 - x - y
#! The primary Yr, Yg, Yb (Luminance) can be found by using the res = get_working_space_matrix() function
    #! for the desired color space and using the second row of the output res[1]
# For reference and more info see notebooks/notes.ipynb

# Note that 525-line and 625-line encodings were previously designated NTSC and PAL respectively in ITU-R BT.1700.
#! A published matrix is the one printed by the color space's standard or inventor, usually rounded.
#! It's used only with settings.matrix_source = MatrixSource.PUBLISHED: by default the matrices are
#! calculated from the primaries and the white point at full precision. The published matrices
#! differ from the calculated ones by up to 2.1e-4, and two color spaces with the same primaries
#! (sRGB and Rec. 709) would give different XYZ with them. Display gamma = EOTF!
#! A printed matrix keeps the chromatic adaptation its document chose, whatever adaptation is asked for.
#+ Some transfer functions take options (EI, reflection, ...), which the converters pass on from
#+ their options dictionaries. The ColorSpace docstring lists them for each color space.

# Three rows of three values
Matrix = tuple[tuple[float, ...], ...]


class Primaries(NamedTuple):
    """### The CIE 1931 x and y of a color space's red, green and blue primaries"""
    xr: float
    yr: float
    xg: float
    yg: float
    xb: float
    yb: float


class PublishedMatrices(NamedTuple):
    """### The matrices printed by a color space's standard or inventor, for linear R, G, B values as a column

    ### Fields:
        `to_RGB` (Matrix): From XYZ, for the color space's own white
        `to_XYZ` (Matrix): To XYZ, for the color space's own white
        `to_XYZ_adapted` (Mapping[Illuminant, Matrix]): To XYZ for other whites, by their `Illuminant`. From XYZ, \
            their inverses are used.
        `to_color_spaces` (Mapping[ColorSpace, Matrix]): To the linear R, G, B of other color spaces, by their \
            `ColorSpace`, for `RGB_to_RGB`
    """
    to_RGB: Matrix
    to_XYZ: Matrix
    to_XYZ_adapted: Mapping[Illuminant, Matrix] = MappingProxyType({})
    to_color_spaces: Mapping[ColorSpace, Matrix] = MappingProxyType({})


class RGBColorSpace(NamedTuple):
    """### The data of an RGB color space

    ### Fields:
        `illuminant` (Illuminant): The color space's white in the illuminant table
        `primaries` (Primaries): The x and y of the red, green and blue primaries
        `whitepoint` (tuple[float, float]): The x and y of the white, as the color space's standard gives them
        `transfer_function` (Callable): Encodes linear values, and decodes them with `decode=True`
        `transfer_kernel` (Callable): The math of `transfer_function`, without the checks and the output \
            forms, in the form of `kernels`: it takes R, G, B on the 0-1 scale as one tuple and `decode`. \
            Its other arguments are internal: the conversions pass them, and they can change in any version.
        `published_matrices` (PublishedMatrices | None): The printed matrices, or None when there aren't any
        `linear_minimum` (float): The lowest linear value, where `Gamut.CLIP` clips the linear values before \
            the encoding
    """
    illuminant: Illuminant
    primaries: Primaries
    whitepoint: tuple[float, float]
    transfer_function: Callable
    transfer_kernel: Callable
    published_matrices: PublishedMatrices | None = None
    linear_minimum: float = 0.0


# ACES2065-1 (AP0) <-> AP1 (ACEScg, ACEScc, ACEScct and ACESproxy), to 10 significant digits, calculated from the
# primaries with SMPTE RP 177 and no adaptation (both have the ACES white). The same pair is printed in all four:
# ACEScg, S-2014-004, 4.6.1 and 4.6.2: http://j.mp/S-2014-004
# ACEScc, S-2014-003: http://j.mp/S-2014-003
# ACEScct, S-2016-001: http://j.mp/S-2016-001
# ACESproxy, S-2013-001: http://j.mp/S-2013-001
ACES_MATRICES: Final[dict[str, Matrix]] = {
    "AP0 to AP1": (( 1.4514393161, -0.2365107469, -0.2149285693),
                   (-0.0765537734,  1.1762296998, -0.0996759264),
                   ( 0.0083161484, -0.0060324498,  0.9977163014)),
    "AP1 to AP0": (( 0.6954522414, 0.1406786965, 0.1638690622),
                   ( 0.0447945634, 0.8596711185, 0.0955343182),
                   (-0.0055258826, 0.0040252103, 1.0015006723))
}

# sRGB -> XYZ for the ICC D50 white of ICC profiles: the ICC's sRGB note, B.2, for ICC Matrix/TRC sRGB profiles.
# It's the note's D65 -> D50 Bradford matrix combined with the inverse of its XYZ -> sRGB matrix of A.7:
# https://registry.color.org/rgb-registry/files/sRGB.pdf
SRGB_TO_ICC_D50: Final[Matrix] = (
    (0.436030342570117, 0.385101860087134, 0.143067806654203),
    (0.222438466210245, 0.716942745571917, 0.060618777416563),
    (0.013897440074263, 0.097076381494207, 0.713926257896652))

# XYZ with the ICC D50 white -> the linear RGB of the first ECI RGB (gamma 1.8):
# https://registry.color.org/rgb-registry/files/eciRGB.pdf
# It isn't the inverse of ECI RGB's to_XYZ: it matches the ECI primaries with the D65 xy white, after a
# Bradford adaptation from the ICC D50 white to D65, to 1.6e-4.
# For D50, XYZ are normalized Y=1, RGB values outside 0-1 range are clipped. RGB = i**(1/1.8) for i in ReGeBe
ICC_D50_TO_REGEBE: Final[Matrix] = (
    ( 1.8951, -0.5943, -0.2824),
    (-0.9666,  1.9783, -0.0561),
    ( 0.0768, -0.1523,  1.3072))

COLOR_SPACES: Final[Mapping[ColorSpace, RGBColorSpace]] = MappingProxyType({
    ColorSpace.ACES2065_1: RGBColorSpace(
        illuminant=Illuminant.ACES,
        primaries=Primaries(
            xr=0.7347, yr=0.2653,
            xg=0,      yg=1,
            xb=0.0001, yb=-0.077,
        ),
        whitepoint=(0.32168, 0.33767),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.04981102, 0.0,        -0.00009748),
                    (-0.49590302, 1.37331305,  0.09824004),
                    ( 0.0,        0.0,         0.99125202)),
            to_XYZ=((0.9525524,  0.0,        0.00009368),
                    (0.34396645, 0.7281661, -0.07213255),
                    (0.0,        0.0,        1.00882518)),
            to_color_spaces={
                ColorSpace.ACESCC:    ACES_MATRICES["AP0 to AP1"],
                ColorSpace.ACESCCT:   ACES_MATRICES["AP0 to AP1"],
                ColorSpace.ACESCG:    ACES_MATRICES["AP0 to AP1"],
                ColorSpace.ACESPROXY: ACES_MATRICES["AP0 to AP1"],
                # RED's white paper, with the REDWIDEGAMUTRGB matrices
                ColorSpace.REDWIDEGAMUTRGB: (
                    ( 1.265561, -0.135228, -0.130321),
                    (-0.020568,  0.943172,  0.077377),
                    ( 0.062575,  0.206536,  0.730792))
            }
        ), #+ Calculation should be the same as published
        transfer_function=tf.linear,
        transfer_kernel=display_kernels.linear
    ),  # http://j.mp/TB-2014-004

    ColorSpace.ACESCC: RGBColorSpace(
        illuminant=Illuminant.ACES,
        primaries=Primaries(
            xr=0.713, yr=0.293,
            xg=0.165, yg=0.83,
            xb=0.128, yb=0.044,
        ),
        whitepoint=(0.32168, 0.33767),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.64102338, -0.32480329, -0.2364247 ),
                    (-0.66366286,  1.61533159,  0.01675635),
                    ( 0.01172189, -0.00828444,  0.98839486)),
            to_XYZ=(( 0.66245418, 0.13400421, 0.15618769),
                    ( 0.27222872, 0.67408177, 0.05368952),
                    (-0.00557465, 0.00406073, 1.0103391 )),
            to_color_spaces={
                ColorSpace.ACES2065_1: ACES_MATRICES["AP1 to AP0"]
            }
        ), #+ Calculation should be the same as published
        transfer_function=tf.ACEScc,
        transfer_kernel=aces_kernels.ACEScc),

    ColorSpace.ACESCCT: RGBColorSpace(
        illuminant=Illuminant.ACES,
        primaries=Primaries(
            xr=0.713, yr=0.293,
            xg=0.165, yg=0.83,
            xb=0.128, yb=0.044,
        ),
        whitepoint=(0.32168, 0.33767),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.64102338, -0.32480329, -0.2364247 ),
                    (-0.66366286,  1.61533159,  0.01675635),
                    ( 0.01172189, -0.00828444,  0.98839486)),
            to_XYZ=(( 0.66245418, 0.13400421, 0.15618769),
                    ( 0.27222872, 0.67408177, 0.05368952),
                    (-0.00557465, 0.00406073, 1.0103391 )),
            to_color_spaces={
                ColorSpace.ACES2065_1: ACES_MATRICES["AP1 to AP0"]
            }
        ), #+ Calculation should be the same as published
        transfer_function=tf.ACEScct,
        transfer_kernel=aces_kernels.ACEScct
    ),

    ColorSpace.ACESCG: RGBColorSpace(
        illuminant=Illuminant.ACES,
        primaries=Primaries(
            xr=0.713, yr=0.293,
            xg=0.165, yg=0.83,
            xb=0.128, yb=0.044,
        ),
        whitepoint=(0.32168, 0.33767),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.64102338, -0.32480329, -0.2364247 ),
                    (-0.66366286,  1.61533159,  0.01675635),
                    ( 0.01172189, -0.00828444,  0.98839486)),
            to_XYZ=(( 0.66245418, 0.13400421, 0.15618769),
                    ( 0.27222872, 0.67408177, 0.05368952),
                    (-0.00557465, 0.00406073, 1.0103391 )),
            to_color_spaces={
                ColorSpace.ACES2065_1: ACES_MATRICES["AP1 to AP0"]
            }
        ), #+ Calculation should be the same as published
        transfer_function=tf.linear,
        transfer_kernel=display_kernels.linear
    ),  # http://j.mp/S-2014-004

    ColorSpace.ACESPROXY: RGBColorSpace(
        illuminant=Illuminant.ACES,
        primaries=Primaries(
            xr=0.713, yr=0.293,
            xg=0.165, yg=0.83,
            xb=0.128, yb=0.044,
        ),
        whitepoint=(0.32168, 0.33767),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.64102338, -0.32480329, -0.2364247 ),
                    (-0.66366286,  1.61533159,  0.01675635),
                    ( 0.01172189, -0.00828444,  0.98839486)),
            to_XYZ=(( 0.66245418, 0.13400421, 0.15618769),
                    ( 0.27222872, 0.67408177, 0.05368952),
                    (-0.00557465, 0.00406073, 1.0103391 )),
            to_color_spaces={ColorSpace.ACES2065_1: ACES_MATRICES["AP1 to AP0"]}
        ), #+ Calculation should be the same as published
        transfer_function=tf.ACESproxy,
        transfer_kernel=aces_kernels.ACESproxy
    ),

    ColorSpace.ARRI_WIDE_GAMUT_3: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.684,  yr=0.313,
            xg=0.221,  yg=0.848,
            xb=0.0861, yb=-0.102,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.789066, -0.482534, -0.200076),
                    (-0.639849,  1.3964,    0.194432),
                    (-0.041532,  0.082335,  0.878868)),
            to_XYZ=((0.638008,  0.214704,  0.097744),
                    (0.291954,  0.823841, -0.115795),
                    (0.002798, -0.067034,  1.153294)),
            # ARRI, "ALEXA Log C Curve - Usage in VFX": ACES adapts the D65 white to the ACES white with CAT02. Rec.
            # 709 is the linear conversion, not the less saturated one ARRI gives for use after its tone-mapping.
            to_color_spaces={
                ColorSpace.ACES2065_1: ((0.680205,  0.236137,  0.083658),
                                        (0.085415,  1.017471, -0.102886),
                                        (0.002057, -0.062563,  1.060506)),
                ColorSpace.REC_709: (( 1.617523, -0.537287, -0.080237),
                                     (-0.070573,  1.334613, -0.26404 ),
                                     (-0.021102, -0.226954,  1.248056))
            }
        ), #+ Actual published matrix
        transfer_function=tf.ARRI_LogC3,
        transfer_kernel=camera_kernels.ARRI_LogC3
    ),

    ColorSpace.ARRI_WIDE_GAMUT_4: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.7347, yr=0.2653,
            xg=0.1424, yg=0.8576,
            xb=0.0991, yb=-0.0308,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.50921547, -0.25059735, -0.16881148),
                    (-0.49154545,  1.36124555,  0.09728294),
                    ( 0.0,         0.0,         0.91822495)),
            to_XYZ=((0.704858320407232064, 0.129760295170463003,  0.115837311473976537),
                    (0.254524176404027025, 0.781477732712002049, -0.036001909116029039),
                    (0.0,                  0.0,                   1.089057750759878429)),
            # ARRI LogC4 specification, 4.3.2: adapts the D65 white to the ACES white with CAT02
            to_color_spaces={
                ColorSpace.ACES2065_1: (( 0.750957362824734131,  0.144422786709757084,  0.104619850465508965),
                                        ( 0.000821837079380207,  1.007397584885003194, -0.008219421964383583),
                                        (-0.000499952143533471, -0.000854177231436971,  1.001354129374970370))
            }
        ), #+ Actual published matrix
        transfer_function=tf.ARRI_LogC4,
        transfer_kernel=camera_kernels.ARRI_LogC4
    ),

    # Source: Adobe RGB (1998) Color Image Encoding, version 2005-05, 4.3.1 (primaries, white point and gamma),
    #   4.3.4.1 and 4.3.5.3 (matrices): https://www.adobe.com/digitalimag/pdfs/AdobeRGB1998.pdf
    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    ColorSpace.ADOBE_RGB: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.64, yr=0.33,
            xg=0.21, yg=0.71,
            xb=0.15, yb=0.06,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(  # As printed in the Adobe RGB (1998) specification and on Wikipedia
            to_RGB=(( 2.04159, -0.56501, -0.34473),
                    (-0.96924,  1.87597,  0.04156),
                    ( 0.01344, -0.11836,  1.01517)),
            to_XYZ=((0.57667, 0.18556, 0.18823),
                    (0.29734, 0.62736, 0.07529),
                    (0.02703, 0.07069, 0.99134)),
            # Lindbloom
            # to_RGB=(( 2.0413690, -0.5649464, -0.3446944),
            #         (-0.9692660,  1.8760108,  0.0415560),
            #         ( 0.0134474, -0.1183897,  1.0154096)),
            # to_XYZ=((0.5767309, 0.1855540, 0.1881852),
            #         (0.2973769, 0.6273491, 0.0752741),
            #         (0.0270343, 0.0706872, 0.9911085))
        ), #+ Actual published matrix
        transfer_function=partial(tf.gamma_function, gamma=2.19921875),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.19921875)
    ), # gamma=2 + 51/256 or 563/256

    # Source: Adobe's "Wide Gamut RGB" ICC profile (WideGamutRGB.icc, Copyright 2000 Adobe Systems, installed with
    #   Adobe applications): its colorants give the primaries to 4 decimals, with the D50 white and gamma 563/256
    # Source: D. Pascale, "A Review of RGB Color Spaces", BabelColor, 2003, Table 5 (primaries at 700, 525 and
    #   450 nm, gamma 2.2): https://babelcolor.com/index_htm_files/A%20review%20of%20RGB%20color%20spaces.pdf
    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html (primaries rounded to 3 decimals, gamma 2.2)
    ColorSpace.ADOBE_WIDE_GAMUT_RGB: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=0.7347, yr=0.2653,
            xg=0.1152, yg=0.8264,
            xb=0.1566, yb=0.0177,
        ),
        whitepoint=(0.3457, 0.3585),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.46230418, -0.18452564, -0.27338105),
                    (-0.52286828,  1.4479884,   0.06812617),
                    ( 0.03460045, -0.09581963,  1.28766046)),
            to_XYZ=((0.71650072, 0.10102057, 0.14677439),
                    (0.25872824, 0.72468231, 0.01658944),
                    (0.0,        0.05121182, 0.77389278))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=2.19921875),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.19921875)
    ),  # gamma=2 + 51/256 or 563/256

    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    ColorSpace.APPLE_RGB: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.625, yr=0.34,
            xg=0.28,  yg=0.595,
            xb=0.155, yb=0.07,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.95197848, -1.2896043, -0.47391531),
                    (-1.08508357,  1.99080934, 0.03720168),
                    ( 0.08547221, -0.26942971, 1.09102767)),
            to_XYZ=((0.44966162, 0.31625612, 0.18453819),
                    (0.24461592, 0.67204425, 0.08333983),
                    (0.02518105, 0.14118577, 0.92269093))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=1.8),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=1.8)
    ),

    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    # Source: https://colour.readthedocs.io/en/v0.3.16_b/generated/colour.models.RGB_COLOURSPACE_BEST_RGB.html
    ColorSpace.BEST_RGB: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=0.7347, yr=0.2653,  # xr=0.73519164, yr=0.26480836,
            xg=0.215,  yg=0.775,   # xg=0.21533613, yg=0.77415966,
            xb=0.13,   yb=0.035,   # xb=0.13012295, yb=0.03483607,
        ),
        whitepoint=(0.3457, 0.3585), # 0.3457029, 0.3585386
        published_matrices=PublishedMatrices(
            # Calculated from the rounded primaries and the whitepoint above
            to_RGB=(( 1.75498002, -0.48360143, -0.25295970),
                    (-0.54415727,  1.50694440,  0.02155376),
                    ( 0.00634756, -0.01757840,  1.22585364)),
            to_XYZ=((0.63277056, 0.20454691, 0.12697821),
                    (0.22849330, 0.73732026, 0.03418644),
                    (0.0,        0.00951381, 0.81559079))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=2.2),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.2)
    ),

    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    ColorSpace.BETA_RGB: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=0.6888, yr=0.3112,
            xg=0.1986, yg=0.7551,
            xb=0.1265, yb=0.0352,
        ),
        whitepoint=(0.3457, 0.3585),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.68297071, -0.42817109, -0.23598255),
                    (-0.77107152,  1.70666472,  0.04469277),
                    ( 0.04000653, -0.08854917,  1.27253082)),
            to_XYZ=((0.6713559,  0.17457238, 0.11836739),
                    (0.30331875, 0.66374423, 0.03293701),
                    (0.0,        0.04069839, 0.78440621))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=2.2),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.2)
    ),

    # Source: https://drive.google.com/file/d/1FF5WO2nvI9GEWb4_EntrBoV9ZIuFToZd/view
    ColorSpace.BLACKMAGIC_WIDE_GAMUT: RGBColorSpace(
        illuminant=Illuminant.BLACKMAGIC_WIDE_GAMUT,
        primaries=Primaries(
            xr=0.7177215, yr=0.3171181,
            xg=0.228041,  yg=0.861569,
            xb=0.1005841, yb=-0.0820452,
        ),
        whitepoint=(0.312717, 0.3290312),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.866382, -0.518397, -0.23461 ),
                    (-0.600342,  1.378149,  0.176732),
                    ( 0.002452,  0.0864,    0.836943)),
            to_XYZ=(( 0.60653,   0.220408,  0.123479),
                    ( 0.267989,  0.832731, -0.10072 ),
                    (-0.029442, -0.086611,  1.204861))
        ), #+ Actual published matrix. Don't USE!
        transfer_function=tf.BlackmagicFilmGen5,
        transfer_kernel=camera_kernels.BlackmagicFilmGen5
    ),

    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    ColorSpace.BRUCE_RGB: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.64, yr=0.33,
            xg=0.28, yg=0.65,
            xb=0.15, yb=0.06,
        ),
        whitepoint=(0.3127, 0.329),
        transfer_function=partial(tf.gamma_function, gamma=2.2),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.2)), #! Not confirmed, no info about transfer function

    # Source: CIE 015:2018, Annex B, equation (B.5): https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    # (B.5) divided by 5.6508 so that Y = 1 for white E. The primaries follow from the matrix columns.
    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces
    ColorSpace.CIE_RGB: RGBColorSpace(
        illuminant=Illuminant.E,
        primaries=Primaries(
            xr=0.73467003, yr=0.26532997,
            xg=0.27375528, yg=0.71741390,
            xb=0.16657843, yb=0.00885836,
        ),
        whitepoint=(1/3, 1/3),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.36460640, -0.89653975, -0.46806665),
                    (-0.51515436,  1.42640680,  0.08874757),
                    ( 0.00520358, -0.01440815,  1.00920457)),
            to_XYZ=((0.49,       0.31,       0.2       ),
                    (0.17696609, 0.81239824, 0.01063566),
                    (0.0,        0.01,       0.99      ))
        ), #+ Calculation should be the same as published
        transfer_function=tf.linear,
        transfer_kernel=display_kernels.linear
    ),  # CIE RGB is a linear colorimetric system with no transfer curve

    ColorSpace.CINEMA_GAMUT: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.74, yr=0.27,
            xg=0.17, yg=1.14,
            xb=0.08, yb=-0.1,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.48981827, -0.2608959,  -0.14242652),
                    (-0.45816657,  1.26162778,  0.15962363),
                    (-0.07034967,  0.22155767,  0.7761816 )),
            to_XYZ=(( 0.71604965,  0.12968348,  0.1047228 ),
                    ( 0.26126136,  0.86964215, -0.1309035 ),
                    (-0.00967635, -0.23648164,  1.33521573))
        ), #+ Calculation should be the same as published
        transfer_function=tf.linear,
        transfer_kernel=display_kernels.linear
    ),

    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    ColorSpace.COLORMATCH_RGB: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=0.63,  yr=0.34,
            xg=0.295, yg=0.605,
            xb=0.15,  yb=0.075,
        ),
        whitepoint=(0.3457, 0.3585),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.64164976, -1.22313179, -0.39291946),
                    (-1.11207173,  2.05919502,  0.01596275),
                    ( 0.08218196, -0.28076676,  1.45620209)),
            to_XYZ=((0.5094668,  0.32087954, 0.13394933),
                    (0.27495034, 0.658075,   0.06697467),
                    (0.02426032, 0.10877273, 0.69207155))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=1.8),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=1.8)
    ),

    ColorSpace.DAVINCI_WIDE_GAMUT: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.8,    yr=0.313,
            xg=0.1682, yg=0.9877,
            xb=0.079,  yb=-0.1155
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.51667204, -0.28147805, -0.14696363),
                    (-0.4649171,   1.25142378,  0.17488461),
                    ( 0.06484905,  0.10913934,  0.76141462)),
            to_XYZ=(( 0.70062239,  0.14877482,  0.10105872),
                    ( 0.27411851,  0.8736319,  -0.14775041),
                    (-0.09896291, -0.13789533,  1.32591599))
        ), #+ Calculation should be the same as published
        transfer_function=tf.DaVinciIntermediate,
        transfer_kernel=camera_kernels.DaVinciIntermediate
    ),

    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces
    ColorSpace.DCI_P3: RGBColorSpace(
        # Or D65: https://registry.color.org/rgb-registry/dcip3 (changes the white point too)
        illuminant=Illuminant.DCI_P3,
        primaries=Primaries(
            xr=0.68,  yr=0.32,
            xg=0.265, yg=0.69,
            xb=0.15,  yb=0.06
        ),
        whitepoint=(0.314, 0.351),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.72539403, -1.01800301, -0.4401632 ),
                    (-0.79516803,  1.68973205,  0.02264719),
                    ( 0.04124189, -0.08763902,  1.10092938)),
            to_XYZ=((0.44516982, 0.27713441, 0.17228267),
                    (0.20949168, 0.72159525, 0.06891307),
                    (0.0,        0.04706056, 0.90735539))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=2.6),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.6)
    ),

    ColorSpace.DCI_P3_P: RGBColorSpace(
        illuminant=Illuminant.DCI_P3,
        primaries=Primaries(
            xr=0.74, yr=0.27,
            xg=0.22, yg=0.78,
            xb=0.09, yb=-0.09
        ),
        whitepoint=(0.314, 0.351),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.99040349, -0.56139586, -0.22966194),
                    (-0.45849279,  1.262346,    0.15487549),
                    ( 0.01563207, -0.00440904,  1.03772867)),
            to_XYZ=(( 0.55907356, 0.24893595,  0.08657739),
                    ( 0.2039863,  0.88259109, -0.08657739),
                    (-0.00755505, 0,           0.961971  ))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=2.6),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.6)
    ),

    # Source: https://dl.djicdn.com/downloads/zenmuse+x7/20171010/D-Log_D-Gamut_Whitepaper.pdf
    # The matrices are as printed there. Both are exactly reproduced (at 4 decimals) from these
    # primaries and the D65 white (0.95047, 1, 1.08883), with no adaptation.
    ColorSpace.DJI_D_GAMUT: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.71, yr=0.31,
            xg=0.21, yg=0.88,
            xb=0.09, yb=-0.08
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.7257, -0.4314, -0.1917),
                    (-0.6025,  1.3906,  0.1671),
                    (-0.0156,  0.0905,  0.8489)),
            to_XYZ=(( 0.6482,  0.194,   0.1082),
                    ( 0.283,   0.8132, -0.0962),
                    (-0.0183, -0.0832,  1.1903)),
            # DJI's white paper. Its Rec. 709 to D-Gamut matrix is with REC_709.
            to_color_spaces={
                ColorSpace.REC_709: (( 1.6746, -0.5797, -0.0949),
                                     (-0.0981,  1.3340, -0.2359),
                                     (-0.0410, -0.2430,  1.2840))
            }
        ), #+ Actual published matrix
        transfer_function=tf.DJI_DLog,
        transfer_kernel=camera_kernels.DJI_DLog
    ),

    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces
    ColorSpace.DISPLAY_P3: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.68,  yr=0.32,
            xg=0.265, yg=0.69,
            xb=0.15,  yb=0.06
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.49349691, -0.93138362, -0.40271078),
                    (-0.82948897,  1.76266406,  0.02362469),
                    ( 0.03584583, -0.07617239,  0.95688452)),
            to_XYZ=((0.48657095, 0.26566769, 0.19821729),
                    (0.22897456, 0.69173852, 0.07928691),
                    (0.0,        0.04511338, 1.04394437))
        ), #+ Calculation should be the same as published
        transfer_function=tf.sRGB,
        transfer_kernel=display_kernels.sRGB
    ),  # The sRGB curve, or a pure 2.2 power with pure_gamma=True

    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    ColorSpace.DON_RGB: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=0.69612069, yr=0.29956897,
            xg=0.21468298, yg=0.76529477,
            xb=0.12993763, yb=0.03534304,
        ),
        whitepoint=(0.3457, 0.3585),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.75819127, -0.48659205, -0.25308814),
                    (-0.7112839,   1.65225302,  0.04076449),
                    ( 0.00717743, -0.03459953,  1.24551283)),
            to_XYZ=((0.64631888, 0.19296024, 0.12501655),
                    (0.27813723, 0.68785827, 0.0340045 ),
                    (0.00400197, 0.01799629, 0.80310634))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=2.2),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.2)
    ),

    # Source: https://github.com/colour-science/colour/blob/develop/colour/models/rgb/datasets/red.py
    # Source: https://www.colour-science.org/api/0.3.5/html/colour.models.dataset.red.html
    ColorSpace.DRAGONCOLOR: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.75865589, yr=0.33035535,
            xg=0.29492362, yg=0.70805324,
            xb=0.0859616,  yb=-0.04587944,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.41407671, -1.00664042, -0.26429553),
                    (-0.61715986,  1.45087355,  0.12461203),
                    ( 0.12073206, -0.04669048,  0.85573054)),
            to_XYZ=(( 0.49831915,  0.34905932,  0.10307746),
                    ( 0.21699218,  0.83802234, -0.05501452),
                    (-0.05846657, -0.00352329,  1.15104761))
        ), #+ Calculation should be the same as published
        transfer_function=tf.REDlogFilm,
        transfer_kernel=camera_kernels.REDlogFilm
    ),

    # Source: https://github.com/colour-science/colour/blob/develop/colour/models/rgb/datasets/red.py
    # Source: https://www.colour-science.org/api/0.3.5/html/colour.models.dataset.red.html
    ColorSpace.DRAGONCOLOR2: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.75865621, yr=0.33035584,
            xg=0.29492389, yg=0.70805336,
            xb=0.14416873, yb=0.05035738,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.72655873, -1.13744045, -0.41690486),
                    (-0.71770143,  1.654923,    0.02499461),
                    ( 0.12073281, -0.04669036,  0.85572978)),
            to_XYZ=(( 0.43856251,  0.30720212, 0.2046913 ),
                    ( 0.19097146,  0.73753094, 0.0714976 ),
                    (-0.05145591, -0.0031012,  1.14361486))
        ), #+ Calculation should be the same as published
        transfer_function=tf.REDlogFilm,
        transfer_kernel=camera_kernels.REDlogFilm
    ),

    ColorSpace.EBU_TECH_3213_E: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.64, yr=0.33,
            xg=0.29, yg=0.6,
            xb=0.15, yb=0.06
        ),
        whitepoint=(0.313, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 3.05350675, -1.38890786, -0.47429309),
                    (-0.97013781,  1.87769818,  0.04159339),
                    ( 0.06792306, -0.22900835,  1.07006656)),
            to_XYZ=((0.43194331, 0.341235,   0.17818948),
                    (0.22272077, 0.70600344, 0.07127579),
                    (0.02024734, 0.12943396, 0.93846459))
        ), #+ Calculation should be the same as published
        transfer_function=tf.linear,
        transfer_kernel=display_kernels.linear
    ),

    # Source: https://registry.color.org/rgb-registry/ecirgb (ISO 22028-4)
    # Source: https://eci.org/
    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    # Source: https://www.russellcottrell.com/photo/matrixCalculator.htm
    ColorSpace.ECI_RGB: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=0.67, yr=0.33, # 0.670103092783505, 0.329896907216495,
            xg=0.21, yg=0.71, # 0.209905660377358, 0.709905660377358,
            xb=0.14, yb=0.08  # 0.140061791967044, 0.080329557157570
        ),
        whitepoint=(0.3457, 0.3585),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.78244, -0.496857, -0.268967),
                    (-0.959417, 1.947907, -0.027587),
                    ( 0.08594, -0.174487,  1.323003)),
            to_XYZ=((0.65031,  0.178051, 0.13592 ),
                    (0.320302, 0.602029, 0.077669),
                    (0,        0.067834, 0.75727 ))
        ), #+ Calculation should be the same as published
        transfer_function=tf.ECI,
        transfer_kernel=photo_kernels.ECI
    ),

    # Source: https://www.josephholmes.com/profiles/my-spaces-and-sets (gamma 2.2)
    # Profile: https://www.josephholmes.com/userfiles/Ekta_Space_PS5_JHolmes.zip
    # to_XYZ is the profile's rXYZ, gXYZ, bXYZ tags (columns); to_RGB is its inverse. The tags are
    # exactly the matrix from these primaries and white point, Bradford-adapted to the profile's
    # white (0.964203, 1, 0.824905), the ICC D50 white as stored in the profile.
    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    ColorSpace.EKTA_SPACE_PS_5: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=0.695, yr=0.305,
            xg=0.26,  yg=0.7,
            xb=0.11,  yb=0.005,
        ),
        whitepoint=(0.3457, 0.3585),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.0040931, -0.7302771, -0.2449678),
                    (-0.7110486,  1.6202234,  0.0792475),
                    ( 0.0381377, -0.0869020,  1.2730303)),
            to_XYZ=((0.5939636, 0.2729340, 0.0973053),
                    (0.2606659, 0.7349243, 0.0044098),
                    (0.0,       0.0419922, 0.7829132))
        ), #+ Actual published matrix
        transfer_function=partial(tf.gamma_function, gamma=2.2),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.2)
    ),

    # Source: https://registry.color.org/rgb-registry/erimmrgb
    # Same primaries as ROMM: https://registry.color.org/rgb-registry/files/ROMMRGB.pdf
    ColorSpace.ERIMM: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=0.7347, yr=0.2653,
            xg=0.1596, yg=0.8404,
            xb=0.0366, yb=0.0001,
        ),
        whitepoint=(0.3457, 0.3585),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.346, -0.2556, -0.0511),
                    (-0.5446, 1.5082,  0.0205),
                    ( 0.0,    0.0,     1.2123)),
            to_XYZ=((0.7977, 0.1352, 0.0314),
                    (0.2881, 0.7118, 0.0001),
                    (0.0,    0.0,    0.8249))
        ), #+ Actual published matrix
        transfer_function=tf.ERIMM,
        transfer_kernel=photo_kernels.ERIMM
    ),

    ColorSpace.F_GAMUT: RGBColorSpace(  #~ FUJI
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.708, yr=0.292,
            xg=0.17,  yg=0.797,
            xb=0.131, yb=0.046,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.71665119, -0.35567078, -0.25336628),
                    (-0.66668435,  1.61648124,  0.01576855),
                    ( 0.01763986, -0.04277061,  0.94210312)),
            to_XYZ=((0.63695805, 0.1446169,  0.16888098),
                    (0.26270021, 0.67799807, 0.05930172),
                    (0.0,        0.02807269, 1.06098506))
        ), #+ Calculation should be the same as published
        transfer_function=tf.FLog,
        transfer_kernel=camera_kernels.FLog
    ),

    ColorSpace.FILMLIGHT_E_GAMUT: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.8,   yr=0.3177,
            xg=0.18,  yg=0.9,
            xb=0.065, yb=-0.0805,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.52505277, -0.31591351, -0.12265826),
                    (-0.50915256,  1.33332741,  0.13828437),
                    ( 0.09571535,  0.05089744,  0.78795577)),
            to_XYZ=(( 0.70539685,  0.16404133,  0.08101775),
                    ( 0.28013072,  0.82020664, -0.10033737),
                    (-0.10378151, -0.07290726,  1.26574652))
        ), #+ Calculation should be the same as published
        transfer_function=tf.FilmLight_TLog,
        transfer_kernel=camera_kernels.FilmLight_TLog
    ),

    ColorSpace.ITU_T_H273_22_UNSPECIFIED: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.63,  yr=0.34,
            xg=0.295, yg=0.605,
            xb=0.155, yb=0.077,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 3.13288278, -1.44707454, -0.48720324),
                    (-1.08850877,  2.01538781,  0.01762239),
                    ( 0.05941301, -0.20297883,  1.05275352)),
            to_XYZ=((0.42942013, 0.3277917,  0.1932441 ),
                    (0.23175055, 0.67225077, 0.09599868),
                    (0.02044858, 0.11111583, 0.95749334))
        ), #+ Calculation should be the same as published
        transfer_function=tf.linear,
        transfer_kernel=display_kernels.linear
    ),

    ColorSpace.ITU_T_H273_GENERIC_FILM: RGBColorSpace(
        illuminant=Illuminant.C,
        primaries=Primaries(
            xr=0.681, yr=0.319,
            xg=0.243, yg=0.692,
            xb=0.145, yb=0.049,
        ),
        whitepoint=(0.31, 0.316),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.19248548, -0.73706449, -0.34962064),
                    (-0.82433417,  1.75978548,  0.04131385),
                    ( 0.04690337, -0.10012914,  0.89064375)),
            to_XYZ=((0.54135308, 0.23820172, 0.20145785),
                    (0.25358536, 0.67833578, 0.06807886),
                    (0.0,        0.06371651, 1.11982779))
        ), #+ Calculation should be the same as published
        transfer_function=tf.linear,
        transfer_kernel=display_kernels.linear
    ),

    # Source: ITU-R BO.650-2, Table 2 (C-, D- and D2-MAC/packet), items 2.6 to 2.8:
    #   https://www.itu.int/dms_pubrec/itu-r/rec/bo/R-REC-BO.650-2-199203-I!!PDF-E.pdf
    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces
    # Source: https://en.wikipedia.org/wiki/Multiplexed_Analogue_Components
    ColorSpace.MAC: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.67, yr=0.33,
            xg=0.21, yg=0.71,
            xb=0.14, yb=0.08
        ),
        whitepoint=(0.313, 0.329),
        # BO.650-2 gives an assumed display gamma of 2.8 and an overall gamma of 1.2, but no curve formula
        transfer_function=partial(tf.gamma_function, gamma=2.8),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.8)
    ),

    ColorSpace.MAX_RGB: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=0.73413379, yr=0.26586621,
            xg=0.10039113, yg=0.89960887,
            xb=0.03621495, yb=0
        ),
        whitepoint=(0.3457, 0.3585),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.2169928, -0.13580933, -0.04572942),
                    (-0.54704638, 1.51055387,  0.02055568),
                    ( 0.0,        0.0,         1.21196755)),
            to_XYZ=((0.85630404, 0.07698771, 0.03100393),
                    (0.31011011, 0.68988989, 0.0       ),
                    (0.0,        0.0,        0.8251046 ))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=2.2),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.2)
    ),

    ColorSpace.N_GAMUT: RGBColorSpace(  #~ NIKON
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.708, yr=0.292,
            xg=0.17,  yg=0.797,
            xb=0.131, yb=0.046,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.71665119, -0.35567078, -0.25336628),
                    (-0.66668435,  1.61648124,  0.01576855),
                    ( 0.01763986, -0.04277061,  0.94210312)),
            to_XYZ=((0.63695805, 0.1446169,  0.16888098),
                    (0.26270021, 0.67799807, 0.05930172),
                    (0.0,        0.02807269, 1.06098506))
        ), #+ Calculation should be the same as published
        transfer_function=tf.NLog,
        transfer_kernel=camera_kernels.NLog
    ),

    # Source: ITU-R BT.470-6, Table 2 (M/NTSC) and Annex 2:
    #   https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.470-6-199811-S!!PDF-E.pdf
    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces
    ColorSpace.NTSC_1953: RGBColorSpace(
        illuminant=Illuminant.C,
        primaries=Primaries(
            xr=0.67, yr=0.33,
            xg=0.21, yg=0.71,
            xb=0.14, yb=0.08,
        ),
        whitepoint=(0.310, 0.316),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.90967543, -0.53236476, -0.28816074),
                    (-0.98496488,  1.99977719, -0.02831678),
                    ( 0.05824071, -0.11824630,  0.89655404)),
            to_XYZ=((0.60699283, 0.17344853, 0.20057130),
                    (0.29896662, 0.58642121, 0.11461217),
                    (0.0,        0.06607563, 1.11746867))
        ), #+ Calculation should be the same as published
        # BT.470-6 gives 2.2 for M/NTSC; 2.8 is the value for the 625-line PAL and SECAM systems
        transfer_function=partial(tf.gamma_function, gamma=2.2),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.2)
    ),

    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html | SMPTE C
    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces
    ColorSpace.NTSC_1987: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.63,  yr=0.34,
            xg=0.31,  yg=0.595,
            xb=0.155, yb=0.07,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 3.50600328, -1.73979073, -0.54405827),
                    (-1.06904756,  1.97777888,  0.03517142),
                    ( 0.05630659, -0.19697565,  1.04995233)),
            to_XYZ=((0.3935209,  0.36525808, 0.19167695),
                    (0.21237636, 0.70105986, 0.08656378),
                    (0.01873909, 0.11193393, 0.95838473))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=2.2),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.2)
    ),

    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    ColorSpace.P3_D65: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.68,  yr=0.32,
            xg=0.265, yg=0.69,
            xb=0.15,  yb=0.06,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.49349691, -0.93138362, -0.40271078),
                    (-0.82948897,  1.76266406,  0.02362469),
                    ( 0.03584583, -0.07617239,  0.95688452)),
            to_XYZ=((0.48657095, 0.26566769, 0.19821729),
                    (0.22897456, 0.69173852, 0.07928691),
                    (0.0,        0.04511338, 1.04394437))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=2.6),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.6)
    ),

    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    # Source: ITU-R BT.470-6, Table 2 (B, D, G, H, I, K, N/PAL and SECAM) and Annex 2, 7:
    #   https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.470-6-199811-S!!PDF-E.pdf
    # Source: https://registry.color.org/rgb-registry/bt601
    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces
    ColorSpace.PAL: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.64, yr=0.33,
            xg=0.29, yg=0.6,
            xb=0.15, yb=0.06,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 3.06336109, -1.39339017, -0.47582374),
                    (-0.96924364,  1.8759675,   0.04155506),
                    ( 0.06786105, -0.22879927,  1.06908962)),
            to_XYZ=((0.43055381, 0.3415498,  0.17835231),
                    (0.22200431, 0.70665477, 0.07134092),
                    (0.02018221, 0.12955337, 0.93932217))
        ), #+ Calculation should be the same as published
        # BT.470-6, Table 2, item 2.3: 2.8 (Lindbloom uses 2.2, and the ICC registry's BT.601 entry 2.4)
        transfer_function=partial(tf.gamma_function, gamma=2.8),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.8)
    ),

    # Source: https://registry.color.org/rgb-registry/files/ROMMRGB.pdf (ISO 22028-2)
    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    # The primaries are the standard's, which has 4 decimals. CSS Color 4 has 6: (0.734699, 0.265301),
    # (0.159597, 0.840403) and (0.036598, 0.000105). They aren't more accurate: they match the x, y of the
    # X, Y, Z values in Adobe's ProPhoto.icm, rounded to 5 decimals. The matrices differ by less than 1e-5.
    # Source: https://www.w3.org/TR/css-color-4/#predefined-prophoto-rgb
    ColorSpace.PROPHOTO: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=0.7347, yr=0.2653,
            xg=0.1596, yg=0.8404,
            xb=0.0366, yb=0.0001,
        ),
        whitepoint=(0.3457, 0.3585),
        # Both as printed in ROMMRGB.pdf. They aren't exact inverses of each other.
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.346, -0.2556, -0.0511),
                    (-0.5446, 1.5082,  0.0205),
                    ( 0.0,    0.0,     1.2123)),
            to_XYZ=((0.7977, 0.1352, 0.0314),
                    (0.2881, 0.7118, 0.0001),
                    (0.0,    0.0,    0.8249))
        ), #+ Actual published matrix
        transfer_function=tf.ROMM,
        transfer_kernel=photo_kernels.ROMM
    ),  # gamma = 1.8

    ColorSpace.PROTUNE_NATIVE: RGBColorSpace(  #~ GoPro
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.69848046, yr=0.19302645,
            xg=0.32955538, yg=1.02459662,
            xb=0.10844263, yb=-0.03467857,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.2668965, -0.83163359, -0.29654225),
                    (-0.35733783, 1.24337315,  0.08838899),
                    (-0.21823445, 0.34417515,  0.79265501)),
            to_XYZ=((0.50225719,  0.29296671,  0.15523203),
                    (0.13879976,  0.91084146, -0.04964122),
                    (0.07801426, -0.31483251,  1.325876  ))
        ),#+ Calculation should be the same as published
        transfer_function=tf.Protune,
        transfer_kernel=camera_kernels.Protune
    ),

    # Source: ITU-R BT.601-7, item 2.6: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
    # Source: SMPTE RP 177 (the matrix derivation): https://pub.smpte.org/pub/rp177/rp0177-1993_stable2010.pdf
    # Source: https://registry.color.org/rgb-registry/bt601
    # Source: https://en.wikipedia.org/wiki/Rec._601
    ColorSpace.REC_601_525: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.63,  yr=0.34,
            xg=0.31,  yg=0.595,
            xb=0.155, yb=0.07,
        ),
        whitepoint=(0.3127, 0.329),
        # No matrix is published: calculated with SMPTE RP 177, the same as NTSC 1987
        published_matrices=PublishedMatrices(
            to_RGB=(( 3.50600328, -1.73979073, -0.54405827),
                    (-1.06904756,  1.97777888,  0.03517142),
                    ( 0.05630659, -0.19697565,  1.04995233)),
            to_XYZ=((0.3935209,  0.36525808, 0.19167695),
                    (0.21237636, 0.70105986, 0.08656378),
                    (0.01873909, 0.11193393, 0.95838473))
        ), #+ Calculation should be the same as published
        transfer_function=tf.Rec709,
        transfer_kernel=display_kernels.Rec709
    ),  # The camera OETF (BT.709's), or the BT.1886 display EOTF with bt1886=True

    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces
    ColorSpace.REC_709: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.64, yr=0.33,
            xg=0.3,  yg=0.6,
            xb=0.15, yb=0.06,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 3.24096994, -1.53738318, -0.49861076),
                    (-0.96924364,  1.8759675,   0.04155506),
                    ( 0.05563008, -0.20397696,  1.05697151)),
            to_XYZ=((0.4123908,  0.35758434, 0.18048079),
                    (0.21263901, 0.71516868, 0.07219232),
                    (0.01933082, 0.11919478, 0.95053215)),
            to_color_spaces={
                # ITU-R BT.2087-0, M2, rounded to 4 decimals:
                #   https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2087-0-201510-I!!PDF-E.pdf
                ColorSpace.REC_2020: ((0.6274, 0.3293, 0.0433),
                                      (0.0691, 0.9195, 0.0114),
                                      (0.0164, 0.0880, 0.8956)),
                # DJI's D-Log and D-Gamut white paper, with the DJI_D_GAMUT matrices
                ColorSpace.DJI_D_GAMUT: ((0.6163, 0.2857, 0.0980),
                                         (0.0505, 0.7990, 0.1505),
                                         (0.0292, 0.1604, 0.8104)),
                # RED's white paper, with the REDWIDEGAMUTRGB matrices
                ColorSpace.REDWIDEGAMUTRGB: ((0.541973, 0.360148, 0.097891),
                                             (0.076993, 0.767969, 0.155019),
                                             (0.058875, 0.273495, 0.667533))
            }
        ), #+ Calculation should be the same as published
        transfer_function=tf.Rec709,
        transfer_kernel=display_kernels.Rec709
    ),  # The camera OETF, or the BT.1886 display EOTF with bt1886=True

    # Source: http://www.russellcottrell.com/photo/matrixCalculator.htm
    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces (UHDTV)
    ColorSpace.REC_2020: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.708, yr=0.292, # xr=0.708499, yr=0.293541,
            xg=0.17,  yg=0.797, # xg=0.190188, yg=0.775391,
            xb=0.131, yb=0.046, # xb=0.129244, yb=0.049140
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.71665119, -0.35567078, -0.25336628),
                    (-0.66668435,  1.61648124,  0.01576855),
                    ( 0.01763986, -0.04277061,  0.94210312)),
            to_XYZ=((0.63695805, 0.1446169,  0.16888098),
                    (0.26270021, 0.67799807, 0.05930172),
                    (0.0,        0.02807269, 1.06098506)),
            to_color_spaces={
                # ITU-R BT.2407-0, 2.2, equation (1), rounded to 4 decimals:
                #   https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2407-2017-PDF-E.pdf
                ColorSpace.REC_709: (( 1.6605, -0.5876, -0.0728),
                                     (-0.1246,  1.1329, -0.0083),
                                     (-0.0182, -0.1006,  1.1187)),
                # RED's white paper, with the REDWIDEGAMUTRGB matrices
                ColorSpace.REDWIDEGAMUTRGB: ((0.853263, 0.079695, 0.067042),
                                             (0.029375, 0.809195, 0.161430),
                                             (0.051575, 0.208097, 0.740329))
            }
        ), #+ Calculation should be the same as published
        transfer_function=tf.Rec2020,
        transfer_kernel=display_kernels.Rec2020
    ),  # The camera OETF, or the BT.1886 display EOTF with bt1886=True

    # Source: https://en.wikipedia.org/wiki/Rec._2100
    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces (UHDTV)
    ColorSpace.REC_2100: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.708, yr=0.292,
            xg=0.17,  yg=0.797,
            xb=0.131, yb=0.046,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.71665119, -0.35567078, -0.25336628),
                    (-0.66668435,  1.61648124,  0.01576855),
                    ( 0.01763986, -0.04277061,  0.94210312)),
            to_XYZ=((0.63695805, 0.1446169,  0.16888098),
                    (0.26270021, 0.67799807, 0.05930172),
                    (0.0,        0.02807269, 1.06098506))
        ), #+ Calculation should be the same as published
        # Rec. 2100 defines two HDR transfer functions: perceptual quantization (PQ) and
        # hybrid log-gamma (HLG). HLG's display light also depends on the display's peak luminance
        # (system gamma 1.2 at 1000 cd/m^2), so PQ is used here.
        transfer_function=tf.PQ,
        transfer_kernel=hdr_kernels.PQ
    ),

    ColorSpace.REDCOLOR: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.70105856, yr=0.33018098,
            xg=0.29881132, yg=0.62516925,
            xb=0.13503868, yb=0.03526178,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.99433635, -1.37906534, -0.42873703),
                    (-0.79472663,  1.69283865,  0.0574019 ),
                    ( 0.12764085, -0.17911636,  0.97129776)),
            to_XYZ=(( 0.42302331, 0.36210731, 0.16532531),
                    ( 0.19923335, 0.75759632, 0.04317033),
                    (-0.01885014, 0.09212233, 1.01578557))
        ), #+ Calculation should be the same as published
        transfer_function=tf.REDlogFilm,
        transfer_kernel=camera_kernels.REDlogFilm
    ),

    ColorSpace.REDCOLOR2: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.89740722, yr=0.33077623,
            xg=0.29602209, yg=0.68463555,
            xb=0.09979951, yb=-0.02300051,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.55060735, -1.09426927, -0.30298724),
                    (-0.48063394,  1.36324834,  0.0859211 ),
                    ( 0.2572561,  -0.13431523,  0.81704083)),
            to_XYZ=(( 0.44957762, 0.3734296,   0.12744871),
                    ( 0.16571026, 0.86366248, -0.02937275),
                    (-0.11431396, 0.02440023,  1.17897148))
        ), #+ Calculation should be the same as published
        transfer_function=tf.REDlogFilm,
        transfer_kernel=camera_kernels.REDlogFilm
    ),

    # Source: https://github.com/colour-science/colour/blob/develop/colour/models/rgb/datasets/red.py
    # Source: https://www.colour-science.org/api/0.3.5/html/colour.models.dataset.red.html
    ColorSpace.REDCOLOR3: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.70259866, yr=0.33018559,
            xg=0.29578224, yg=0.68974826,
            xb=0.11109053, yb=-0.00433232,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.58673915, -1.10240102, -0.32705386),
                    (-0.74762558,  1.6008681,   0.10074495),
                    ( 0.06405867, -0.04645456,  0.90497461)),
            to_XYZ=(( 0.47986312, 0.33439883,  0.13619398),
                    ( 0.22551123, 0.77980008, -0.00531131),
                    (-0.02239109, 0.01635861,  1.09509023))
        ), #+ Calculation should be the same as published
        transfer_function=tf.REDlogFilm,
        transfer_kernel=camera_kernels.REDlogFilm
    ),

    # Source: https://github.com/colour-science/colour/blob/develop/colour/models/rgb/datasets/red.py
    ColorSpace.REDCOLOR4: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.70259815, yr=0.3301851,
            xg=0.29578233, yg=0.68974825,
            xb=0.14445924, yb=0.05083772,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 2.78855329, -1.18687705, -0.42561558),
                    (-0.81255797,  1.73265028,  0.03640786),
                    ( 0.06405707, -0.04645378,  0.90497530)),
            to_XYZ=(( 0.44431783, 0.30962925, 0.19650885),
                    ( 0.20880659, 0.72203852, 0.06915489),
                    (-0.02073188, 0.0151468,  1.09464284))
        ), #+ Calculation should be the same as published
        transfer_function=tf.REDlogFilm,
        transfer_kernel=camera_kernels.REDlogFilm
    ),

    ColorSpace.REDWIDEGAMUTRGB: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.780308, yr=0.304253,
            xg=0.121595, yg=1.493994,
            xb=0.095612, yb=-0.084589,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.41280661, -0.17752237, -0.15177038),
                    (-0.48620319,  1.29069621,  0.15740028),
                    (-0.03713878,  0.28637576,  0.68767961)),
            to_XYZ=(( 0.735275,  0.068609,  0.146571),
                    ( 0.286694,  0.842979, -0.129673),
                    (-0.079681, -0.347343,  1.516082)),
            # RED's white paper. The matrices from ACES AP0, Rec. 709 and Rec. 2020 to RWG are with those spaces.
            to_color_spaces={
                ColorSpace.ACES2065_1: (( 0.785043,  0.083844,  0.131118),
                                        ( 0.023172,  1.087892, -0.111055),
                                        (-0.073769, -0.314639,  1.388537)),
                ColorSpace.REC_709: (( 1.981880, -0.900388, -0.081540),
                                     (-0.178143,  1.500467, -0.322325),
                                     (-0.101811, -0.535343,  1.637304)),
                ColorSpace.REC_2020: (( 1.180431, -0.094040, -0.086391),
                                      (-0.028017,  1.311442, -0.283425),
                                      (-0.074360, -0.362078,  1.436437))
            }
        ),  #+ Actual published matrix
        transfer_function=tf.Log3G10,
        transfer_kernel=camera_kernels.Log3G10
    ),

    # Source: https://registry.color.org/rgb-registry/rimmrgb
    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces
    ColorSpace.RIMM: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=0.7347, yr=0.2653,
            xg=0.1596, yg=0.8404,
            xb=0.0366, yb=0.0001
        ),
        whitepoint=(0.3457, 0.3585),
        # Same primaries as ROMM: https://registry.color.org/rgb-registry/files/ROMMRGB.pdf
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.346, -0.2556, -0.0511),
                    (-0.5446, 1.5082,  0.0205),
                    ( 0.0,    0.0,     1.2123)),
            to_XYZ=((0.7977, 0.1352, 0.0314),
                    (0.2881, 0.7118, 0.0001),
                    (0.0,    0.0,    0.8249))
        ),  #+ Actual published matrix
        transfer_function=tf.RIMM,
        transfer_kernel=photo_kernels.RIMM
    ),  # gamma =  2.222 | 20/9

    ColorSpace.RUSSELL_RGB: RGBColorSpace(
        illuminant=Illuminant.D55,
        primaries=Primaries(
            xr=0.69, yr=0.31,
            xg=0.18, yg=0.77,
            xb=0.1,  yb=0.02
        ),
        whitepoint=(0.33243, 0.34744),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.58699918, -0.35980738, -0.17216338),
                    (-0.75352154,  1.67719311,  0.04750942),
                    ( 0.03704107, -0.08244626,  1.13632451)),
            to_XYZ=((0.70158375, 0.15541622, 0.09979833),
                    (0.31520429, 0.66483604, 0.01995967),
                    (0.0,        0.04317117, 0.87822533))
        ),  #+ Actual published matrix
        transfer_function=partial(tf.gamma_function, gamma=2.2),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.2)
    ),

    ColorSpace.S_GAMUT: RGBColorSpace(  #~ SONY
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.73, yr=0.28,
            xg=0.14, yg=0.855,
            xb=0.1,  yb=-0.05,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.5073999,  -0.24582214, -0.17161168),
                    (-0.51815173,  1.35539124,  0.12587867),
                    ( 0.0155117,  -0.00787277,  0.91191637)),
            to_XYZ=(( 0.70648271, 0.12880105,  0.11517216),
                    ( 0.27097967, 0.78660641, -0.05758608),
                    (-0.00967785, 0.00460004,  1.09413556))
        ), #+ Calculation should be the same as published
        transfer_function=tf.SLog2,
        transfer_kernel=camera_kernels.SLog2
    ),

    ColorSpace.S_GAMUT3: RGBColorSpace(  #~ SONY
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.73, yr=0.28,
            xg=0.14, yg=0.855,
            xb=0.1,  yb=-0.05,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.5073999,  -0.24582214, -0.17161168),
                    (-0.51815173,  1.35539124,  0.12587867),
                    ( 0.0155117,  -0.00787277,  0.91191637)),
            to_XYZ=(( 0.70648271, 0.12880105,  0.11517216),
                    ( 0.27097967, 0.78660641, -0.05758608),
                    (-0.00967785, 0.00460004,  1.09413556))
        ), #+ Calculation should be the same as published
        transfer_function=tf.SLog3,
        transfer_kernel=camera_kernels.SLog3
    ),

    # Source: https://github.com/aces-aswf/aces-core/blob/710ecbe52c87ce9f4a1e02c8ddf7ea0d6b611cc8/transforms/ctl/idt/vendorSupplied/sony/IDT.Sony.SLog3_SGamut3Cine.ctl
    # Source: https://colour.readthedocs.io/en/v0.3.11/generated/colour.models.S_GAMUT3_CINE_COLOURSPACE.html
    ColorSpace.S_GAMUT3_CINE: RGBColorSpace( # SONY
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.766, yr=0.275,
            xg=0.225, yg=0.8,
            xb=0.089, yb=-0.087,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.84677897, -0.52598612, -0.21054521),
                    (-0.44415326,  1.2594429,   0.14939997),
                    ( 0.04085542,  0.01564089,  0.86820725)),
            to_XYZ=(( 0.59908392,  0.24892552,  0.10244649),
                    ( 0.21507582,  0.8850685,  -0.10014432),
                    (-0.03206585, -0.02765839,  1.14878199))
        ), #+ Calculation should be the same as published
        transfer_function=tf.SLog3,
        transfer_kernel=camera_kernels.SLog3
    ),

    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces
    # Source: https://en.wikipedia.org/wiki/ScRGB
    # IEC 61966-2-2:2003, clause 4 (read in the free preview): sRGB's primaries and D65, XYZ with white Y = 1.
    #   to_XYZ: equation 4 (the 4-decimal sRGB matrix), to_RGB: equation 1.
    #   https://cdn.standards.iteh.ai/samples/35876/24e0310d04e54233abf5d067e49a8eb7/IEC-61966-2-2-2003.pdf
    ColorSpace.SCRGB: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.64, yr=0.33,
            xg=0.30, yg=0.60,
            xb=0.15, yb=0.06,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 3.240625, -1.537208, -0.498629),
                    (-0.968931,  1.875756,  0.041518),
                    ( 0.05571,  -0.204021,  1.056996)),
            to_XYZ=((0.4124, 0.3576, 0.1805),
                    (0.2126, 0.7152, 0.0722),
                    (0.0193, 0.1192, 0.9505))
        ),  #+ Actual published matrix
        # The 16-bit codes, 8192 x + 4096, hold linear values from -0.5 to 7.4999. The 12-bit scRGB-nl of
        # Annex B isn't in the preview, so it isn't supported.
        linear_minimum=-0.5,
        transfer_function=tf.scRGB,
        transfer_kernel=display_kernels.scRGB
    ),

    ColorSpace.SHARP_RGB: RGBColorSpace(
        illuminant=Illuminant.E,
        primaries=Primaries(
            xr=0.6898, yr=0.3206,
            xg=0.0736, yg=0.9003,
            xb=0.1166, yb=0.0374,
        ),
        whitepoint=(1/3, 1/3),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.26941888, -0.09883024, -0.17058864),
                    (-0.83638581,  1.80071706,  0.03566876),
                    ( 0.02973006, -0.03147126,  1.0017412 )),
            to_XYZ=(( 0.8156226,  0.0471626,  0.1372148 ),
                    ( 0.37907887, 0.57690884, 0.04401229),
                    (-0.01229701, 0.01672478, 0.99557223))
        ), #+ Calculation should be the same as published
        transfer_function=tf.linear,
        transfer_kernel=display_kernels.linear
    ),

    ColorSpace.SMPTE_240M: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.63,  yr=0.34,
            xg=0.31,  yg=0.595,
            xb=0.155, yb=0.07,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 3.50600328, -1.73979073, -0.54405827),
                    (-1.06904756,  1.97777888,  0.03517142),
                    ( 0.05630659, -0.19697565,  1.04995233)),
            to_XYZ=((0.3935209,  0.36525808, 0.19167695),
                    (0.21237636, 0.70105986, 0.08656378),
                    (0.01873909, 0.11193393, 0.95838473))
        ), #+ Calculation should be the same as published
        transfer_function=tf.SMPTE_240M,
        transfer_kernel=display_kernels.SMPTE_240M
    ),

    # Source: http://brucelindbloom.com/index.html?WorkingSpaceInfo.html
    # Source: https://en.wikipedia.org/wiki/RGB_color_spaces
    # to_XYZ: IEC 61966-2-1:1999/AMD1:2003, F.7. to_RGB: the inverse of F.7 to 7 decimals, which the amendment
    # recommends above 8 bits and the ICC prints: https://registry.color.org/rgb-registry/files/sRGB.pdf
    ColorSpace.SRGB: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.64, yr=0.33,
            xg=0.30, yg=0.60,
            xb=0.15, yb=0.06,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 3.2406255, -1.5372080, -0.4986286),
                    (-0.9689307,  1.8757561,  0.0415175),
                    ( 0.0557101, -0.2040211,  1.0569959)),
            to_XYZ=((0.4124, 0.3576, 0.1805),
                    (0.2126, 0.7152, 0.0722),
                    (0.0193, 0.1192, 0.9505)),
            to_XYZ_adapted={
                Illuminant.ICC_D50: SRGB_TO_ICC_D50
            }
        ),  #+ Actual published matrix
        # The sRGB encoding: a 2.4 power with an offset and a linear segment near black, close to a 2.2 gamma.
        # pure_gamma=True uses the pure 2.2 power instead.
        transfer_function=tf.sRGB,
        transfer_kernel=display_kernels.sRGB
    ),

    # sRGB without its encoding. With Gamut.KEEP its values have no range limit, as the float scRGB of Windows:
    # https://learn.microsoft.com/en-us/windows/win32/direct3darticles/high-dynamic-range
    ColorSpace.SRGB_LINEAR: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.64, yr=0.33,
            xg=0.30, yg=0.60,
            xb=0.15, yb=0.06,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 3.2406255, -1.5372080, -0.4986286),
                    (-0.9689307,  1.8757561,  0.0415175),
                    ( 0.0557101, -0.2040211,  1.0569959)),
            to_XYZ=((0.4124, 0.3576, 0.1805),
                    (0.2126, 0.7152, 0.0722),
                    (0.0193, 0.1192, 0.9505)),
            to_XYZ_adapted={
                Illuminant.ICC_D50: SRGB_TO_ICC_D50
            }
        ),  #+ Actual published matrix, the one of SRGB
        transfer_function=tf.linear,
        transfer_kernel=display_kernels.linear
    ),

    ColorSpace.V_GAMUT: RGBColorSpace(  #~ PANASONIC
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.73,  yr=0.28,
            xg=0.165, yg=0.84,
            xb=0.1,   yb=-0.03,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.589012, -0.313204, -0.180965),
                    (-0.534053,  1.396011,  0.102458),
                    ( 0.011179,  0.003194,  0.905535)),
            to_XYZ=(( 0.679644,  0.152211,  0.1186 ),
                    ( 0.260686,  0.774894, -0.03558),
                    (-0.00931,  -0.004612,  1.10298)),
            # Panasonic's V-Log/V-Gamut reference manual, 4.2. Its ACES matrix includes a chromatic adaptation it
            # doesn't name; Bradford comes nearest, within 2.4e-4.
            to_color_spaces={
                ColorSpace.REC_709: (( 1.806576, -0.695697, -0.110879),
                                     (-0.170090,  1.305955, -0.135865),
                                     (-0.025206, -0.154468,  1.179674)),
                ColorSpace.ACES2065_1: (( 0.724383,  0.166748,  0.108497),
                                        ( 0.021354,  0.985138, -0.006319),
                                        (-0.009234, -0.001043,  1.010273))
            }
        ),  #+ Actual published matrix
        transfer_function=tf.VLog,
        transfer_kernel=camera_kernels.VLog
    ),

    ColorSpace.VENICE_S_GAMUT3: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.74046426, yr=0.27936437,
            xg=0.08924115, yg=0.89380953,
            xb=0.11048824, yb=-0.05257933,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.39026398, -0.13557353, -0.17061639),
                    (-0.49777193,  1.32876782,  0.13253885),
                    ( 0.03205319, -0.02043803,  0.9090178 )),
            to_XYZ=(( 0.74422299, 0.07790652,  0.12832642),
                    ( 0.28078248, 0.78028572, -0.0610682 ),
                    (-0.01992929, 0.01479657,  1.09419047))
        ), #+ Calculation should be the same as published
        transfer_function=tf.SLog3,
        transfer_kernel=camera_kernels.SLog3
    ),

    ColorSpace.VENICE_S_GAMUT3_CINE: RGBColorSpace(
        illuminant=Illuminant.D65,
        primaries=Primaries(
            xr=0.77590187, yr=0.27450239,
            xg=0.1886829,  yg=0.82868494,
            xb=0.10133738, yb=-0.08918752,
        ),
        whitepoint=(0.3127, 0.329),
        published_matrices=PublishedMatrices(
            to_RGB=(( 1.70701129, -0.39308248, -0.21060088),
                    (-0.42750858,  1.23694441,  0.1555323 ),
                    ( 0.05417788,  0.00580601,  0.86561094)),
            to_XYZ=(( 0.63226084,  0.20037001,  0.11782508),
                    ( 0.22368436,  0.88001406, -0.10369842),
                    (-0.04107303, -0.01844361,  1.14857439))
        ), #+ Calculation should be the same as published
        transfer_function=tf.SLog3,
        transfer_kernel=camera_kernels.SLog3
    ),

    ColorSpace.XTREME_RGB: RGBColorSpace(
        illuminant=Illuminant.D50,
        primaries=Primaries(
            xr=1, yr=0,
            xg=0, yg=1,
            xb=0, yb=0,
        ),
        whitepoint=(0.3457, 0.3585),
        published_matrices=PublishedMatrices(
            to_RGB=((1.03702632, 0.0, 0.0       ),
                    (0.0,        1.0, 0.0       ),
                    (0.0,        0.0, 1.21196755)),
            to_XYZ=((0.96429568, 0.0, 0.0      ),
                    (0.0,        1.0, 0.0      ),
                    (0.0,        0.0, 0.8251046))
        ), #+ Calculation should be the same as published
        transfer_function=partial(tf.gamma_function, gamma=2.2),
        transfer_kernel=partial(display_kernels.gamma_function, gamma=2.2)
    ),
})
