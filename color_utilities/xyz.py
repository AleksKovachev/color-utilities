"""
This module contains some information about converting from and to XYZ color space.
It contains a few functions and a number of constants regarding different color spaces.
"""
# pylint: disable=invalid-name, unsubscriptable-object

# More information: https://ninedegreesbelow.com/photography/srgb-color-space-to-profile.html
# More information: https://www.easyrgb.com/en/math.php


from functools import lru_cache

import numpy
from numpy.linalg import pinv

from .color_spaces import color_spaces as cs
from .constants import Adaptation

# Make it so that every floating point number numpy returns is displayed to the 15th digit after the decimal point
numpy.set_printoptions(formatter={'float': '{:0.15f}'.format}, suppress=True)


# Tristimulus values (Y = 1) of the illuminants, per observer.
# A, C, D50, D55, D65, D75, FL2, FL7 and FL11: ASTM E308 white points, the only illuminants ASTM E308 lists.
#   ASTM E308 is paywalled; these are its widely quoted values. They agree with a calculation from the CIE's
#   own spectral data to within 1e-5 (D50 to within 1.2e-4).
# FL1, FL3-FL6, FL8-FL10, FL12: not in ASTM E308. Calculated from the CIE's 1 nm data per CIE 015:2018, 7.1
#   (see additionals.ILLUMINANTS_CALCULATED), rounded to 5 decimals.
# B: in no current standard (CIE 015:2018 deprecates it). From B's xy (0.34842, 0.35161) / (0.34980, 0.35270).
# E: equal energy, X = Y = Z by definition.
# 'CIE D65' is printed by CIE 015:2018 (Tables 9.1, 9.2).
# 'ICC D50': ICC.1:2022, 7.2.16 and Annex A: https://www.color.org/specification/ICC.1-2022-05.pdf
#   The PCS illuminant is D50 rounded to 4 decimals, for the CIE 1931 (2°) observer only.
#   Its chromaticity is given as x = 0.3457, y = 0.3585: https://registry.color.org/rgb-registry/rommrgb
# 'CSS D50': D50 as CSS Color 4 defines it (2° only), from the 4-figure xy (0.3457, 0.3585) of section 2,
#   https://www.w3.org/TR/css-color-4/#d50, with X = x / y and Z = (1 - x - y) / y as its sample code
#   (section 19) computes them: https://www.w3.org/TR/css-color-4/#color-conversion-code
# ACES, DCI-P3 and Blackmagic Wide Gamut: from the xy their standards define (2° only):
#   ACES (0.32168, 0.33767), SMPTE ST 2065-1; DCI-P3 (0.314, 0.351), SMPTE RP 431-2, both as used in
#   https://github.com/ampas/aces-dev/blob/master/transforms/ctl/lib/ACESlib.Utilities_Color.ctl
#   Blackmagic Wide Gamut (0.312717, 0.3290312): the value in color_spaces, source not confirmed.
ILLUMINANTS = {
    # 2° Observer angle
    '2': {
        'A'      : (1.09850, 1.00000, 0.35585),
        'B'      : (0.99093, 1.00000, 0.85313),
        'C'      : (0.98074, 1.00000, 1.18232),
        'D50'    : (0.96422, 1.00000, 0.82521),
        'ICC D50': (0.9642,  1.00000, 0.8249),
        'CSS D50': (0.3457 / 0.3585, 1.00000, (1 - 0.3457 - 0.3585) / 0.3585),
        'D55'    : (0.95682, 1.00000, 0.92149),
        'D65'    : (0.95047, 1.00000, 1.08883),
        'CIE D65': (0.9504,  1.00000, 1.0888),
        'D75'    : (0.94972, 1.00000, 1.22638),
        'E'      : (1.00000, 1.00000, 1.00000),
        'FL1'    : (0.92868, 1.00000, 1.03775),
        'FL2'    : (0.99186, 1.00000, 0.67393),
        'FL3'    : (1.03799, 1.00000, 0.49933),
        'FL4'    : (1.09201, 1.00000, 0.38882),
        'FL5'    : (0.90902, 1.00000, 0.98818),
        'FL6'    : (0.97342, 1.00000, 0.60261),
        'FL7'    : (0.95041, 1.00000, 1.08747),
        'FL8'    : (0.96427, 1.00000, 0.82421),
        'FL9'    : (1.00380, 1.00000, 0.67944),
        'FL10'   : (0.96385, 1.00000, 0.82355),
        'FL11'   : (1.00962, 1.00000, 0.64350),
        'FL12'   : (1.08117, 1.00000, 0.39276),
        'ACES'   : (0.95265, 1.00000, 1.00883),
        'DCI-P3' : (0.89459, 1.00000, 0.95442),
        'BLACKMAGIC WIDE GAMUT': (0.95042, 1.00000, 1.08881),
    },
    # 10° Observer angle
    '10': {
        'A'      : (1.11144, 1.00000, 0.35200),
        'B'      : (0.99178, 1.00000, 0.84349),
        'C'      : (0.97285, 1.00000, 1.16145),
        'D50'    : (0.96720, 1.00000, 0.81427),
        'D55'    : (0.95799, 1.00000, 0.90926),
        'D65'    : (0.94811, 1.00000, 1.07304),
        'CIE D65': (0.9481,  1.00000, 1.0732),
        'D75'    : (0.94416, 1.00000, 1.20641),
        'E'      : (1.00000, 1.00000, 1.00000),
        'FL1'    : (0.94815, 1.00000, 1.03232),
        'FL2'    : (1.03280, 1.00000, 0.69026),
        'FL3'    : (1.09010, 1.00000, 0.51978),
        'FL4'    : (1.15013, 1.00000, 0.40975),
        'FL5'    : (0.93390, 1.00000, 0.98671),
        'FL6'    : (1.02180, 1.00000, 0.62087),
        'FL7'    : (0.95792, 1.00000, 1.07687),
        'FL8'    : (0.97118, 1.00000, 0.81166),
        'FL9'    : (1.02125, 1.00000, 0.67844),
        'FL10'   : (0.98955, 1.00000, 0.83271),
        'FL11'   : (1.03866, 1.00000, 0.65627),
        'FL12'   : (1.11480, 1.00000, 0.40346),
    }
}

# Monitor tristimulus values
# DXX = (0.95105, 1.00000, 1.085480)

# Chromatic Adaptation Matrices
# http://brucelindbloom.com/Eqn_ChromAdapt.html
# More about CATs: https://colorjs.io/docs/adaptation.html
# [Ma] #~ Used for RGB to XYZ. Invert for the other way around
ADAPTATION_MATRICES = { # Also known as CATs (Chromatic Adaptation Transforms)
    Adaptation.XYZ_SCALING: numpy.array((
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0))),
    Adaptation.BRADFORD: numpy.array((
        ( 0.8951,  0.2664, -0.1614),
        (-0.7502,  1.7135,  0.0367),
        ( 0.0389, -0.0685,  1.0296))),
    Adaptation.VON_KRIES: numpy.array((
        ( 0.40024, 0.70760, -0.08081),
        (-0.22630, 1.16532,  0.04570),
        ( 0.00000, 0.00000,  0.91822))),
    Adaptation.FAIRCHILD: numpy.array((
        ( 0.8562,  0.3372, -0.1934),
        (-0.8360,  1.8327,  0.0033),
        ( 0.0357, -0.0469,  1.0112))),
    Adaptation.CAT02: numpy.array((
        ( 0.7328, 0.4296, -0.1624),
        (-0.7036, 1.6975,  0.0061),
        ( 0.0030, 0.0136,  0.9834))),
    Adaptation.SHARP: numpy.array((
        ( 1.2694, -0.0988, -0.1706),
        (-0.8364,  1.8006,  0.0357),
        ( 0.0297, -0.0315,  1.0018))),
    Adaptation.CMCCAT2000: numpy.array((
        ( 0.7982, 0.3389, -0.1371),
        (-0.5918, 1.5512,  0.0406),
        ( 0.0008, 0.0239,  0.9753))),
    Adaptation.CAT02_BRILL2008: numpy.array((
        ( 0.7328, 0.4296, -0.1624),
        (-0.7036, 1.6975,  0.0061),
        ( 0.000,  0.0000,  1.0000))),
    Adaptation.CAT16: numpy.array((
        ( 0.401288, 0.650173, -0.051461),
        (-0.250268, 1.204414,  0.045854),
        (-0.002079, 0.048952,  0.953127))),
    Adaptation.BIANCO2010: numpy.array((
        ( 0.8752, 0.2787, -0.1539),
        (-0.8904, 1.8709,  0.0195),
        (-0.0061, 0.0162,  0.9899))),
    Adaptation.PC_BIANCO2010: numpy.array((
        ( 0.6489, 0.3915, -0.0404),
        (-0.3775, 1.3055,  0.0720),
        (-0.0271, 0.0888,  0.9383))),
    Adaptation.HUNT_POINTER_ESTEVEZ: numpy.array((
        ( 0.38971, 0.68898, -0.07868),
        (-0.22981, 1.18340,  0.04641),
        ( 0.00000, 0.00000,  1.00000)))
}

# ICC White Paper 55 (2020), Table 1: converts D65/10° colorimetry to D50/2° (the ICC PCS).
# It's a Material Adjustment Transform fitted to print reflectances, since the observer changes too,
# and its inverse estimates D65/10° from D50/2°. On the paper's test set it has a mean dE*ab of 3.05,
# against 4.29 for Bradford: https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
MAT_D65_10_TO_D50_2 = numpy.array((
    ( 1.2584, -0.1616, -0.0626),
    ( 0.1537,  0.9438, -0.0834),
    (-0.0906,  0.1071,  0.7486)))


def get_adaptation_matrix(
    wp_src: tuple | list,
    wp_dst: tuple | list,
    adaptation: Adaptation = Adaptation.BRADFORD):
    """### Calculate the correct transformation matrix based on origin and target
    illuminants. The observer angle must be the same between illuminants.

    ### Args:
        `wp_src` (tuple | list): The tristimulus values for the source illuminant
        `wp_dst` (tuple | list): The tristimulus values for the target illuminant
        `adaptation` (Adaptation): The adaptation matrix to be used for the conversion. Defaults to BRADFORD

    ### Available adaptation matrices (Adaptation members):
        * XYZ_SCALING
        * BRADFORD      >>> The default. Recommended by the ICC.
        * VON_KRIES
        * FAIRCHILD
        * CAT02
        * SHARP
        * CMCCAT2000
        * CAT02_BRILL2008
        * CAT16
        * BIANCO2010
        * PC_BIANCO2010
        * HUNT_POINTER_ESTEVEZ

    ### Detailed conversion documentation is available at:
    http://brucelindbloom.com/Eqn_ChromAdapt.html

    ### Returns:
        numpy.ndarray: 3x3 matrix for calculating values between illuminants
    """

    # Get the appropriate transformation matrix, [MsubA].
    Ma = ADAPTATION_MATRICES[adaptation]

    # Sharpened cone responses ~ rho gamma beta ~ sharpened r g b
    rgb_src = Ma @ wp_src
    rgb_dst = Ma @ wp_dst

    # Ratio of whitepoint sharpened responses
    m_rat = numpy.diag(rgb_dst / rgb_src)

    #= Manual calculation mathod
    # diag_matrix = ((rgb_dst[0] / rgb_src[0], 0, 0),
    #               (0, rgb_dst[1] / rgb_src[1], 0),
    #               (0, 0, rgb_dst[2] / rgb_src[2]))

    # Final transformation matrix
    return pinv(Ma) @ m_rat @ Ma


def apply_chromatic_adaptation(
    XYZ: tuple | list,
    orig_illum: str,
    targ_illum: str,
    observer: str | int | float = "2",
    adaptation: Adaptation = Adaptation.BRADFORD):
    """### Applies a chromatic adaptation matrix to convert XYZ values between
    illuminants. It is important to recognize that color transformation results
    in color errors, determined by how far the original illuminant is from the
    target illuminant. For example, D65 to A could result in very high maximum
    deviance.

    ### An informative article with estimate average Delta E values for each
    illuminant conversion may be found at: http://brucelindbloom.com/ChromAdaptEval.html

    ### Args:
        `XYZ` (tuple | list): The X, Y, Z values we want to apply the chromatic adaptation to
        `orig_illum` (str): The illuminant of the XYZ color
        `targ_illum` (str): The illuminant we want to convert the XYZ values to
        `observer` (str | int | float, optional): The observer angle of the illuminants. Defaults to "2".
        `adaptation` (Adaptation, optional): The adaptation method (matrix) to be used for the conversion.
            Defaults to BRADFORD.

    ### Illuminants | Lighting type:

        `A`   : Incandescent/tungsten
        `B`   : Old direct sunlight at noon
        `C`   : Old daylight
        `D50` : ICC profile PCS `used for printing`
        `D55` : Mid-morning daylight
        `D65` : Daylight, sRGB, Adobe RGB. Simulates noon daylight with correlated color temperature of 6504 K.
        `D75` : North sky daylight
        `E`   : Equal energy
        `FL1` : Daylight Fluorescent
        `FL2` : Cool fluorescent
        `FL3` : White Fluorescent
        `FL4` : Warm White Fluorescent
        `FL5` : Daylight Fluorescent
        `FL6` : Lite White Fluorescent
        `FL7` : Daylight fluorescent, D65 simulator
        `FL8` : Sylvania F40, D50 simulator
        `FL9` : Cool White Fluorescent
        `FL10`: Ultralume 50, Philips TL85
        `FL11`: Ultralume 40, Philips TL84
        `FL12`: Ultralume 30, Philips TL83
        `CIE D65`, `ICC D50`: D65 and D50 exactly as printed by CIE 015:2018 and ICC.1:2022
        `CSS D50`: D50 as CSS Color 4 defines it (2° only)
        `ACES`, `DCI-P3`, `BLACKMAGIC WIDE GAMUT`: White points of those color spaces (2° only)

    ### Observers can either be `2`° or `10`°

    Available adaptation matrices (Adaptation members):
        * XYZ_SCALING
        * BRADFORD      >>> The default. Recommended by the ICC.
        * VON_KRIES
        * FAIRCHILD
        * CAT02
        * SHARP
        * CMCCAT2000
        * CAT02_BRILL2008
        * CAT16
        * BIANCO2010
        * PC_BIANCO2010
        * HUNT_POINTER_ESTEVEZ

    ### Returns:
        numpy.ndarray: 1x3 matrix (array) containing the new X, Y, Z values
    """
    orig_illum, observer, _, adaptation, _ = refine_args(
        illuminant=orig_illum, observer=observer, adaptation=adaptation)
    targ_illum = refine_args(illuminant=targ_illum, observer=observer)[0]

    # Get white-points for illuminant
    wp_src = ILLUMINANTS[observer][orig_illum]
    wp_dst = ILLUMINANTS[observer][targ_illum]

    # Retrieve the appropriate transformation matrix from the constants.
    transform_matrix = get_adaptation_matrix(wp_src, wp_dst, adaptation)

    # Perform the adaptation via matrix multiplication.
    return transform_matrix @ XYZ


def refine_args(
    *,
    illuminant: str = None,
    observer: str | int | float = None,
    color_space: str = None,
    adaptation: Adaptation = None) -> tuple:
    """### Makes sure the input arguments are the correct type. Appropriate errors are raised otherwise

    ### Args:
        `illuminant` (str): The illuminant should be an all caps string
        `observer` (int | float | str): The observer angle should be a string
        `color_space` (str): The color space should be an all caps string
        `adaptation` (Adaptation): The adaptation method

    ### All arguments default to None so the function can be used for any combination of them

    ### Returns:
        tuple: Always 5 values: (illuminant, observer, color_space, adaptation, rgb_illum), where rgb_illum is
        the illuminant of the chosen color_space. Arguments that weren't given (and rgb_illum without a
        color_space) are None.
    """
    # Check if illuminant is correct type and among of available illuminants
    if illuminant is not None:
        if not isinstance(illuminant, str):
            raise TypeError("Iluminant must be a string type!")
        illuminant = illuminant.upper().strip()
        # Accept the older F1-F12 names for the FL1-FL12 fluorescent illuminants
        if illuminant[:1] == "F" and illuminant[1:].isdigit():
            illuminant = "FL" + illuminant[1:]

    # Check (and fix) the observer angle. Numbers equal to 2 or 10 (like 2.0) become "2" or "10". Any
    # other number becomes a string that fails the check below (2.5 -> "2.5", True -> "True").
    if observer is not None:
        if isinstance(observer, (int, float)):
            observer = str(int(observer)) if observer in (2, 10) else str(observer)
        elif not isinstance(observer, str):
            raise TypeError("Observer must be [str | int | float] type!")
        observer = observer.strip()
        if observer not in ILLUMINANTS:
            raise ValueError(f'Observer "{observer}" is not supported! Please choose from: {tuple(ILLUMINANTS)}')

    # ICC D50 is D50 as rounded by the ICC, which defines it for 2° only. For 10°, use the CIE D50.
    if illuminant == "ICC D50" and observer == "10":
        illuminant = "D50"

    # Not every illuminant has values for the 10° observer. Without an observer, any known illuminant
    # passes (the 2° table has them all).
    if illuminant is not None:
        acc_tristimulus = list(ILLUMINANTS[observer or '2'])
        if illuminant not in acc_tristimulus:
            if illuminant in ILLUMINANTS['2']:
                raise ValueError(f'Illuminant "{illuminant}" has no {observer}° values! '
                                 f'Please choose from:\n{acc_tristimulus}')
            raise ValueError(f'Illuminant "{illuminant}" is not supported! Please choose from:\n{acc_tristimulus}')

    # Create an empty variable in case there's no color space input
    rgb_illum = None

    # Check adaptation input
    if adaptation is not None and not isinstance(adaptation, Adaptation):
        raise TypeError(f"Adaptation must be an Adaptation member, one of: {[i.name for i in Adaptation]}")

    # Check color space input
    if color_space is not None:
        if not isinstance(color_space, str):
            raise TypeError("Color space must be a string type!")
        # Match the name without case: some keys keep their official mixed case, like "ACEScg"
        color_space = color_space.upper().strip()
        color_space = next((name for name in cs if name.upper() == color_space), color_space)

        # Find the iluminant of the requested color space
        if rgb_illum := cs.get(color_space):
            rgb_illum = rgb_illum["illuminant"].upper()
        else:
            msg = [i for i in cs if not i.startswith("__")]
            msg.sort()
            raise ValueError(f'The "{color_space}" color space is not supported! '
                            f'Please choose one of the following:\n{msg}')

    return illuminant, observer, color_space, adaptation, rgb_illum


def estimate_10_degrees(M, illuminant: str, adaptation: Adaptation = Adaptation.BRADFORD) -> numpy.ndarray:
    """### Turns an RGB -> XYZ matrix for the 2° observer into an estimate for the 10° observer

    #### RGB color spaces define 2° colorimetry. Exact 10° values need the spectra of the colors, which \
        RGB values don't have. This follows ICC White Paper 55: the matrix is adapted to the ICC D50 \
        white, converted to D65/10° with the inverse of `MAT_D65_10_TO_D50_2`, then adapted to the 10° \
        white of `illuminant`. The result is an estimate (a mean dE*ab of about 3 on print reflectances).

    ### Args:
        `M` (numpy.ndarray | tuple): An RGB -> XYZ matrix for the 2° observer, with any white
        `illuminant` (str): The illuminant of the output XYZ values. It must have 10° values.
        `adaptation` (Adaptation, optional): The adaptation method for both white changes. Defaults to BRADFORD.

    ### Returns:
        numpy.ndarray: The RGB -> XYZ matrix for the 10° observer. RGB white gives exactly the 10° white.
    """
    M = numpy.asarray(M)
    # Start from the white the matrix itself gives (RGB 1, 1, 1 = the row sums)
    M = get_adaptation_matrix(M.sum(axis=1), ILLUMINANTS["2"]["ICC D50"], adaptation) @ M
    M = numpy.linalg.solve(MAT_D65_10_TO_D50_2, M)
    # The white is now within about 1e-4 of the 10° D65 white
    return get_adaptation_matrix(M.sum(axis=1), ILLUMINANTS["10"][illuminant], adaptation) @ M


def working_space_matrix(
    color_space: str,
    illuminant: str = None,
    observer: str | int | float = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    to_xyz: bool = True):
    """### Returns the RGB <-> XYZ matrix of a color space, adapted to the requested illuminant

    #### How the matrix is found
    * A color space with an `override_matrix` uses its published `to_xyz` as is
    * Otherwise it's calculated from the color space's `primaries` and `whitepoint`
    * If `illuminant` isn't the color space's own illuminant, the matrix (published or calculated)
        is chromatically adapted to it with `adaptation`
    * `to_rgb` is always the inverse of that matrix, at full precision. The published `to_rgb`
        matrices are rounded examples that give offsets in a round trip.
    * For the 2° observer, the adaptation starts from the white the matrix itself gives, so RGB
        white becomes exactly the requested illuminant's white
    * For the 10° observer, the matrix is an estimate made with `estimate_10_degrees` (ICC White
        Paper 55): RGB colors define 2° colorimetry, and exact 10° values need spectral data

    #### In every matrix converting to XYZ, the sum of all values in a row equals the illuminant's corresponding value
    * Example: ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041))
    * D65, observer2 = (0.95047, 1.00000, 1.08883)

    ### Args:
        `color_space` (str): The color space that the values will be calculated for
        `illuminant` (str, optional): The illuminant of the X, Y, Z values we want to convert to/from.
                                    Defaults to the color space's own illuminant.
        `observer` (str | int | float, optional): The observer angle of the X, Y, Z values we want to
                                                convert to/from. Defaults to "2".
        `adaptation` (Adaptation, optional): The adaptation method (matrix) to be used for the conversion.
            Defaults to BRADFORD.
        `to_xyz` (bool, optional): If the generated matrix will be used for converting to XYZ values or
                                    from XYZ values to something else. Defaults to True (Converting to XYZ).

    ### Illuminants | Lighting type:

        `A`   : Incandescent/tungsten
        `B`   : Old direct sunlight at noon
        `C`   : Old daylight
        `D50` : ICC profile PCS `used for printing`
        `D55` : Mid-morning daylight
        `D65` : Daylight, sRGB, Adobe RGB. Simulates noon daylight with correlated color temperature of 6504 K.
        `D75` : North sky daylight
        `E`   : Equal energy
        `FL1` : Daylight Fluorescent
        `FL2` : Cool fluorescent
        `FL3` : White Fluorescent
        `FL4` : Warm White Fluorescent
        `FL5` : Daylight Fluorescent
        `FL6` : Lite White Fluorescent
        `FL7` : Daylight fluorescent, D65 simulator
        `FL8` : Sylvania F40, D50 simulator
        `FL9` : Cool White Fluorescent
        `FL10`: Ultralume 50, Philips TL85
        `FL11`: Ultralume 40, Philips TL84
        `FL12`: Ultralume 30, Philips TL83
        `CIE D65`, `ICC D50`: D65 and D50 exactly as printed by CIE 015:2018 and ICC.1:2022
        `CSS D50`: D50 as CSS Color 4 defines it (2° only)
        `ACES`, `DCI-P3`, `BLACKMAGIC WIDE GAMUT`: White points of those color spaces (2° only)

    ### Observers can either be `2`° or `10`°

    Available adaptation matrices (Adaptation members):
        * XYZ_SCALING
        * BRADFORD      >>> The default. Recommended by the ICC.
        * VON_KRIES
        * FAIRCHILD
        * CAT02
        * SHARP
        * CMCCAT2000
        * CAT02_BRILL2008
        * CAT16
        * BIANCO2010
        * PC_BIANCO2010
        * HUNT_POINTER_ESTEVEZ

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


# Cached: the inverse and the adaptations cost about 80 µs per call, and conversions ask for the
# same few matrices again and again. It takes the arguments already checked by refine_args, and
# returns a tuple of tuples, so callers can't change a cached matrix.
@lru_cache(maxsize=256)
def _working_space_matrix(
    color_space: str,
    illuminant: str,
    observer: str,
    adaptation: Adaptation,
    rgb_illum: str,
    to_xyz: bool):
    """Calculates the matrix for `working_space_matrix`, with its arguments already checked"""
    # A published to_xyz, when the color space has one, is used as is. The published to_rgb is only
    # kept for reference and calculated below as the exact inverse of to_xyz.
    override = cs[color_space].get("override_matrix")
    if override and to_xyz and illuminant == rgb_illum and observer == "2":
        return override["to_xyz"]

    if override:
        M = numpy.array(override["to_xyz"])
    else:
        # Normalized primary matrix from the primaries and the color space's own white point:
        # M = P @ diag(inv(P) @ W). P holds the primaries as (x, y, z) columns, so there's no
        # division by a primary's y, which can be 0.
        xr, yr, xg, yg, xb, yb = tuple(cs[color_space]["primaries"].values())
        P = numpy.array(((xr, xg, xb), (yr, yg, yb), (1 - xr - yr, 1 - xg - yg, 1 - xb - yb)))
        xw, yw = cs[color_space]["whitepoint"]
        W = numpy.array((xw / yw, 1.0, (1 - xw - yw) / yw))
        M = P @ numpy.diag(numpy.linalg.solve(P, W))

    if observer == "10":
        M = estimate_10_degrees(M, illuminant, adaptation)
    elif illuminant != rgb_illum:
        # Start from the white the matrix itself gives (RGB 1, 1, 1 = the row sums), so RGB white
        # lands exactly on the requested white. Published matrices may use a slightly different
        # white than the table, like ICC D50 (0.9642, 1, 0.8249) for D50.
        M = get_adaptation_matrix(M.sum(axis=1), ILLUMINANTS["2"][illuminant], adaptation) @ M

    return tuple(tuple(i) for i in (M if to_xyz else pinv(M)))
