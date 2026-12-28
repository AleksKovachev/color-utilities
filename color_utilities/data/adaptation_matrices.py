"""This module contains the chromatic adaptation matrices and the ICC D65/10° to D50/2° transform"""
from typing import Final

import numpy

from ..options import Adaptation

__all__ = ["ADAPTATION_MATRICES", "MAT_D65_10_TO_D50_2"]

# Chromatic Adaptation Matrices
# http://brucelindbloom.com/Eqn_ChromAdapt.html
# More about CATs: https://colorjs.io/docs/adaptation.html
# [Ma] #~ Converts XYZ to a cone response (LMS-like) space. Invert it for the other way around
ADAPTATION_MATRICES: Final[dict[Adaptation, numpy.ndarray]] = { # Also known as CATs (Chromatic Adaptation Transforms)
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
MAT_D65_10_TO_D50_2: Final[numpy.ndarray] = numpy.array((
    ( 1.2584, -0.1616, -0.0626),
    ( 0.1537,  0.9438, -0.0834),
    (-0.0906,  0.1071,  0.7486)))
