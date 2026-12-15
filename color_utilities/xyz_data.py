"""
This module contains the data for converting to and from XYZ: the tristimulus values of the illuminants,
the chromatic adaptation matrices, the ICC D65/10° to D50/2° transform and the Oklab matrices. It imports
nothing else from the package, so every module can use it.
"""
# pylint: disable=invalid-name

import numpy

from .constants import Adaptation, Illuminant, Observer

__all__ = ["ILLUMINANTS", "ADAPTATION_MATRICES", "MAT_D65_10_TO_D50_2", "OKLAB_MATRICES"]

# Tristimulus values (Y = 1) of the illuminants, per observer.
# A, C, D50, D55, D65, D75, FL2, FL7 and FL11: ASTM E308 white points, the only illuminants
#   ASTM E308 lists. ASTM E308 is paywalled; these are its widely quoted values. A calculation from the
#   CIE's own 1 nm spectral data (ILLUMINANTS_CALCULATED in notes/additionals.ipynb) gives A, C, D65 and
#   the 2° FL2, FL7 and FL11 to within 2e-5, and D50, D55, D75 and the 10° FL2, FL7 and FL11 to within 3.7e-4.
# FL1, FL3-FL6, FL8-FL10, FL12: not in ASTM E308. Calculated from the CIE's 1 nm data
#   per CIE 015:2018, 7.1 (see ILLUMINANTS_CALCULATED in notes/additionals.ipynb), rounded to 5 decimals.
# FL3.1-FL3.15, HP1-HP5 and LED-B1 to LED-V2: the other illuminants of CIE 015:2018 (Tables 10.2, 10.3, 11,
#   12.1 and 12.2), calculated per its 7.1 (see ILLUMINANTS_CALCULATED in notes/additionals.ipynb), rounded
#   to 5 decimals.
# No standard gives the 10° FL whites, except ASTM E308 for FL2, FL7 and FL11: CIE 015:2018, Table 13.1
#   prints the FL xy for 2° only, with 4 decimals. Other published 10° tables are their authors' own
#   calculations, so their values differ slightly. The same goes for FL3.x, HP and LED (Tables 13.2, 13.3,
#   14 and 15 print their xy for 2° only).
# B: in no current standard (CIE 015:2018 deprecates it). From B's xy (0.34842, 0.35161) / (0.34980, 0.35270).
# E: equal energy, X = Y = Z by definition.
# CIE_D65 is printed by CIE 015:2018 (Tables 9.1, 9.2).
# ICC_D50: ICC.1:2022, 7.2.16 and Annex A: https://www.color.org/specification/ICC.1-2022-05.pdf
#   The PCS illuminant is D50 rounded to 4 decimals, for the CIE 1931 (2°) observer only.
#   Its chromaticity is given as x = 0.3457, y = 0.3585: https://registry.color.org/rgb-registry/rommrgb
# CSS_D50: D50 as CSS Color 4 defines it (2° only), from the 4-figure xy (0.3457, 0.3585) of section 2,
#   https://www.w3.org/TR/css-color-4/#d50, with X = x / y and Z = (1 - x - y) / y as its sample code
#   (section 19) computes them: https://www.w3.org/TR/css-color-4/#color-conversion-code
# CSS_D65: D65 as CSS Color 4 defines it (2° only), from the xy (0.3127, 0.3290) of sRGB, computed as CSS_D50.
#   It's the white of Oklab: CSS's Oklab matrices give it exactly L = 1, a = b = 0.
# ACES, DCI_P3 and BLACKMAGIC_WIDE_GAMUT: from the xy their standards define (2° only):
#   ACES (0.32168, 0.33767), SMPTE ST 2065-1; DCI-P3 (0.314, 0.351), SMPTE RP 431-2, both as used in
#   https://github.com/ampas/aces-dev/blob/master/transforms/ctl/lib/ACESlib.Utilities_Color.ctl
#   Blackmagic Wide Gamut (0.312717, 0.3290312): Blackmagic Design, "Blackmagic Generation 5 Color Science",
#   Technical Reference, May 2021: https://drive.google.com/file/d/1FF5WO2nvI9GEWb4_EntrBoV9ZIuFToZd/view
ILLUMINANTS = {
    # 2° Observer angle
    Observer.DEG_2: {
        Illuminant.A       : (1.09850, 1.00000, 0.35585),
        Illuminant.B       : (0.99093, 1.00000, 0.85313),
        Illuminant.C       : (0.98074, 1.00000, 1.18232),
        Illuminant.D50     : (0.96422, 1.00000, 0.82521),
        Illuminant.ICC_D50 : (0.9642,  1.00000, 0.8249),
        Illuminant.CSS_D50 : (0.3457 / 0.3585, 1.00000, (1 - 0.3457 - 0.3585) / 0.3585),
        Illuminant.D55     : (0.95682, 1.00000, 0.92149),
        Illuminant.D65     : (0.95047, 1.00000, 1.08883),
        Illuminant.CIE_D65 : (0.9504,  1.00000, 1.0888),
        Illuminant.CSS_D65 : (0.3127 / 0.3290, 1.00000, (1 - 0.3127 - 0.3290) / 0.3290),
        Illuminant.D75     : (0.94972, 1.00000, 1.22638),
        Illuminant.E       : (1.00000, 1.00000, 1.00000),
        Illuminant.FL1     : (0.92868, 1.00000, 1.03775),
        Illuminant.FL2     : (0.99186, 1.00000, 0.67393),
        Illuminant.FL3     : (1.03799, 1.00000, 0.49933),
        Illuminant.FL4     : (1.09201, 1.00000, 0.38882),
        Illuminant.FL5     : (0.90902, 1.00000, 0.98818),
        Illuminant.FL6     : (0.97342, 1.00000, 0.60261),
        Illuminant.FL7     : (0.95041, 1.00000, 1.08747),
        Illuminant.FL8     : (0.96427, 1.00000, 0.82421),
        Illuminant.FL9     : (1.00380, 1.00000, 0.67944),
        Illuminant.FL10    : (0.96385, 1.00000, 0.82355),
        Illuminant.FL11    : (1.00962, 1.00000, 0.64350),
        Illuminant.FL12    : (1.08117, 1.00000, 0.39276),
        Illuminant.FL3_1   : (1.09268, 1.00000, 0.38688),
        Illuminant.FL3_2   : (1.01987, 1.00000, 0.65854),
        Illuminant.FL3_3   : (0.91689, 1.00000, 0.99126),
        Illuminant.FL3_4   : (1.09543, 1.00000, 0.37783),
        Illuminant.FL3_5   : (1.02108, 1.00000, 0.70254),
        Illuminant.FL3_6   : (0.96890, 1.00000, 0.80887),
        Illuminant.FL3_7   : (1.08379, 1.00000, 0.38821),
        Illuminant.FL3_8   : (0.99686, 1.00000, 0.61288),
        Illuminant.FL3_9   : (0.97429, 1.00000, 0.81054),
        Illuminant.FL3_10  : (0.97065, 1.00000, 0.83872),
        Illuminant.FL3_11  : (0.94507, 1.00000, 0.96724),
        Illuminant.FL3_12  : (1.08425, 1.00000, 0.39304),
        Illuminant.FL3_13  : (1.02848, 1.00000, 0.65649),
        Illuminant.FL3_14  : (0.95508, 1.00000, 0.81549),
        Illuminant.FL3_15  : (0.95108, 1.00000, 1.09071),
        Illuminant.HP1     : (1.28448, 1.00000, 0.12543),
        Illuminant.HP2     : (1.14898, 1.00000, 0.25579),
        Illuminant.HP3     : (1.05574, 1.00000, 0.39815),
        Illuminant.HP4     : (1.00381, 1.00000, 0.62967),
        Illuminant.HP5     : (1.01679, 1.00000, 0.67610),
        Illuminant.LED_B1  : (1.11810, 1.00000, 0.33406),
        Illuminant.LED_B2  : (1.08599, 1.00000, 0.40670),
        Illuminant.LED_B3  : (1.00891, 1.00000, 0.67718),
        Illuminant.LED_B4  : (0.97719, 1.00000, 0.87861),
        Illuminant.LED_B5  : (0.96342, 1.00000, 1.12644),
        Illuminant.LED_BH1 : (1.10040, 1.00000, 0.35914),
        Illuminant.LED_RGB1: (1.08220, 1.00000, 0.29261),
        Illuminant.LED_V1  : (1.12451, 1.00000, 0.34834),
        Illuminant.LED_V2  : (1.00163, 1.00000, 0.64755),
        Illuminant.ACES    : (0.95265, 1.00000, 1.00883),
        Illuminant.DCI_P3  : (0.89459, 1.00000, 0.95442),
        Illuminant.BLACKMAGIC_WIDE_GAMUT: (0.95042, 1.00000, 1.08881),
    },
    # 10° Observer angle
    Observer.DEG_10: {
        Illuminant.A      :  (1.11144, 1.00000, 0.35200),
        Illuminant.B      :  (0.99178, 1.00000, 0.84349),
        Illuminant.C      :  (0.97285, 1.00000, 1.16145),
        Illuminant.D50    :  (0.96720, 1.00000, 0.81427),
        Illuminant.D55    :  (0.95799, 1.00000, 0.90926),
        Illuminant.D65    :  (0.94811, 1.00000, 1.07304),
        Illuminant.CIE_D65:  (0.9481,  1.00000, 1.0732),
        Illuminant.D75    :  (0.94416, 1.00000, 1.20641),
        Illuminant.E      :  (1.00000, 1.00000, 1.00000),
        Illuminant.FL1    :  (0.94815, 1.00000, 1.03232),
        Illuminant.FL2    :  (1.03280, 1.00000, 0.69026),
        Illuminant.FL3    :  (1.09010, 1.00000, 0.51978),
        Illuminant.FL4    :  (1.15013, 1.00000, 0.40975),
        Illuminant.FL5    :  (0.93390, 1.00000, 0.98671),
        Illuminant.FL6    :  (1.02180, 1.00000, 0.62087),
        Illuminant.FL7    :  (0.95792, 1.00000, 1.07687),
        Illuminant.FL8    :  (0.97118, 1.00000, 0.81166),
        Illuminant.FL9    :  (1.02125, 1.00000, 0.67844),
        Illuminant.FL10   :  (0.98955, 1.00000, 0.83271),
        Illuminant.FL11   :  (1.03866, 1.00000, 0.65627),
        Illuminant.FL12   :  (1.11480, 1.00000, 0.40346),
        Illuminant.FL3_1  :  (1.15274, 1.00000, 0.40984),
        Illuminant.FL3_2  :  (1.05788, 1.00000, 0.67619),
        Illuminant.FL3_3  :  (0.94326, 1.00000, 0.99361),
        Illuminant.FL3_4  :  (1.12857, 1.00000, 0.38992),
        Illuminant.FL3_5  :  (1.03053, 1.00000, 0.69712),
        Illuminant.FL3_6  :  (0.97477, 1.00000, 0.79467),
        Illuminant.FL3_7  :  (1.11967, 1.00000, 0.40036),
        Illuminant.FL3_8  :  (1.02995, 1.00000, 0.62746),
        Illuminant.FL3_9  :  (1.00352, 1.00000, 0.82583),
        Illuminant.FL3_10 :  (0.98422, 1.00000, 0.83290),
        Illuminant.FL3_11 :  (0.97166, 1.00000, 0.97935),
        Illuminant.FL3_12 :  (1.10229, 1.00000, 0.39014),
        Illuminant.FL3_13 :  (1.03205, 1.00000, 0.63973),
        Illuminant.FL3_14 :  (0.94669, 1.00000, 0.77950),
        Illuminant.FL3_15 :  (0.94369, 1.00000, 1.05551),
        Illuminant.HP1    :  (1.34061, 1.00000, 0.12676),
        Illuminant.HP2    :  (1.17485, 1.00000, 0.25933),
        Illuminant.HP3    :  (1.09217, 1.00000, 0.41534),
        Illuminant.HP4    :  (1.04594, 1.00000, 0.66942),
        Illuminant.HP5    :  (1.03737, 1.00000, 0.69027),
        Illuminant.LED_B1 :  (1.14756, 1.00000, 0.33355),
        Illuminant.LED_B2 :  (1.11472, 1.00000, 0.40655),
        Illuminant.LED_B3 :  (1.03344, 1.00000, 0.68014),
        Illuminant.LED_B4 :  (1.00954, 1.00000, 0.88840),
        Illuminant.LED_B5 :  (0.98402, 1.00000, 1.12100),
        Illuminant.LED_BH1:  (1.13186, 1.00000, 0.36806),
        Illuminant.LED_RGB1: (1.07440, 1.00000, 0.27665),
        Illuminant.LED_V1 :  (1.13911, 1.00000, 0.37226),
        Illuminant.LED_V2 :  (1.00858, 1.00000, 0.66170),
    }
}

# Monitor tristimulus values
# DXX = (0.95105, 1.00000, 1.085480)

# Chromatic Adaptation Matrices
# http://brucelindbloom.com/Eqn_ChromAdapt.html
# More about CATs: https://colorjs.io/docs/adaptation.html
# [Ma] #~ Converts XYZ to a cone response (LMS-like) space. Invert it for the other way around
ADAPTATION_MATRICES = { # Also known as CATs (Chromatic Adaptation Transforms)
    Adaptation.XYZ_SCALING: numpy.array((
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0))),
    # 0.8951 as in the ICC v4 specification, E.1.2 (quoted by ICC Technical Note 02-2003,
    #   https://www.color.org/chadtag/), and Lindbloom. The ICC registry's sRGB note, B.2
    #   (https://registry.color.org/rgb-registry/files/sRGB.pdf), prints a D65 to D50 matrix that 0.8950
    #   gives exactly, with the whites (0.9505, 1, 1.0890) and (0.9642, 1, 0.8249).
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

# Oklab (Ottosson 2020): https://bottosson.github.io/posts/oklab/
# XYZ (relative to CSS_D65) -> LMS -> cube root -> Oklab, and back. These are the matrices of CSS Color 4's sample
# code (section 19), Ottosson's M1 recalculated for its D65 white and all four at 64-bit precision:
# https://www.w3.org/TR/css-color-4/#color-conversion-code
OKLAB_MATRICES = {
    "XYZ to LMS": numpy.array((
        (0.8190224379967030, 0.3619062600528904, -0.1288737815209879),
        (0.0329836539323885, 0.9292868615863434,  0.0361446663506424),
        (0.0481771893596242, 0.2642395317527308,  0.6335478284694309))),
    "LMS to Lab": numpy.array((
        (0.2104542683093140,  0.7936177747023054, -0.0040720430116193),
        (1.9779985324311684, -2.4285922420485799,  0.4505937096174110),
        (0.0259040424655478,  0.7827717124575296, -0.8086757549230774))),
    "Lab to LMS": numpy.array((
        (1.0000000000000000,  0.3963377773761749,  0.2158037573099136),
        (1.0000000000000000, -0.1055613458156586, -0.0638541728258133),
        (1.0000000000000000, -0.0894841775298119, -1.2914855480194092))),
    "LMS to XYZ": numpy.array((
        ( 1.2268798758459243, -0.5578149944602171,  0.2813910456659647),
        (-0.0405757452148008,  1.1122868032803170, -0.0717110580655164),
        (-0.0763729366746601, -0.4214933324022432,  1.5869240198367816)))
}
