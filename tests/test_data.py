"""Tests for the tables of the `data` package, and the matrices calculated from them"""
# pylint: disable=invalid-name
import unittest
from decimal import Decimal

import numpy

from color_utilities import Adaptation, ColorSpace, Illuminant, MatrixSource, Observer, YCbCrStandard, settings
from color_utilities.colorimetry import (estimate_10_degrees, get_adaptation_matrix,
                                         get_working_space_matrix)
from color_utilities.data.adaptation_matrices import ADAPTATION_MATRICES, MAT_D65_10_TO_D50_2
from color_utilities.data.arri_logc3 import DATA_ALEXA_LOG_C_CURVE_CONVERSION
from color_utilities.data.color_spaces import COLOR_SPACES, ICC_D50_TO_REGEBE, RGBColorSpace
from color_utilities.data.constants import YCBCR_WEIGHTS
from color_utilities.data.illuminants import ILLUMINANTS
from color_utilities.data.oklab import OKLAB_MATRICES
from color_utilities.transfer_functions import PQ

from .constants import ILLUMINANTS_CALCULATED
from .helpers import all_close


class TestDataTables(unittest.TestCase):
    """Tests for the tables of the data package"""

    # The xy of the illuminants, for the 2° observer. A to FL12: CIE 015 as colour-science 0.4.7 lists them
    # (CCS_ILLUMINANTS, citing CIE 015:2004), with 4 or 5 decimals. The others: the xy of their own
    # definitions, the same as data/illuminants.py quotes.
    XY_2 = {
        Illuminant.A: (0.44758, 0.40745), Illuminant.B: (0.34842, 0.35161), Illuminant.C: (0.31006, 0.31616),
        Illuminant.D50: (0.3457, 0.3585), Illuminant.D55: (0.33243, 0.34744), Illuminant.D65: (0.3127, 0.3290),
        Illuminant.CIE_D65: (0.3127, 0.3290), Illuminant.D75: (0.29903, 0.31488), Illuminant.E: (1 / 3, 1 / 3),
        Illuminant.FL1: (0.3131, 0.3371), Illuminant.FL2: (0.3721, 0.3751), Illuminant.FL3: (0.4091, 0.3941),
        Illuminant.FL4: (0.4402, 0.4031), Illuminant.FL5: (0.3138, 0.3452), Illuminant.FL6: (0.3779, 0.3882),
        Illuminant.FL7: (0.3129, 0.3292), Illuminant.FL8: (0.3458, 0.3586), Illuminant.FL9: (0.3741, 0.3727),
        Illuminant.FL10: (0.3458, 0.3588), Illuminant.FL11: (0.3805, 0.3769), Illuminant.FL12: (0.4370, 0.4042),
        Illuminant.ICC_D50: (0.3457, 0.3585), Illuminant.CSS_D50: (0.3457, 0.3585),
        Illuminant.CSS_D65: (0.3127, 0.3290), Illuminant.ACES: (0.32168, 0.33767), Illuminant.DCI_P3: (0.314, 0.351),
        Illuminant.BLACKMAGIC_WIDE_GAMUT: (0.312717, 0.3290312),
    }
    # The same for the 10° observer, without the FL illuminants: CIE 015 prints their xy for 2° only
    XY_10 = {
        Illuminant.A: (0.45117, 0.40594), Illuminant.B: (0.3498, 0.3527), Illuminant.C: (0.31039, 0.31905),
        Illuminant.D50: (0.34773, 0.35952), Illuminant.D55: (0.33412, 0.34877), Illuminant.D65: (0.31382, 0.331),
        Illuminant.CIE_D65: (0.31382, 0.331), Illuminant.D75: (0.29968, 0.3174), Illuminant.E: (1 / 3, 1 / 3),
    }

    @staticmethod
    def primaries_matrix(data: RGBColorSpace) -> numpy.ndarray:
        """The RGB -> XYZ matrix of a color space's primaries and white point"""
        xr, yr, xg, yg, xb, yb = data.primaries
        P = numpy.array(((xr, xg, xb), (yr, yg, yb), (1 - xr - yr, 1 - xg - yg, 1 - xb - yb)))
        xw, yw = data.whitepoint
        W = numpy.array((xw / yw, 1.0, (1 - xw - yw) / yw))
        return P @ numpy.diag(numpy.linalg.solve(P, W))

    def test_illuminants(self):
        """Test that every illuminant has 2° values, every white has Y = 1, and the xy are those of the
        references within their rounding (5e-5)"""
        self.assertEqual(set(ILLUMINANTS[Observer.DEG_2]), set(Illuminant))
        for observer, expected_xy in ((Observer.DEG_2, self.XY_2), (Observer.DEG_10, self.XY_10)):
            for illuminant, (X, Y, Z) in ILLUMINANTS[observer].items():
                with self.subTest(observer=observer, illuminant=illuminant):
                    self.assertEqual(Y, 1)
                    self.assertTrue(X > 0 and Z > 0)
                    if illuminant in expected_xy:
                        xy = (X / (X + Y + Z), Y / (X + Y + Z))
                        self.assertTrue(all_close(xy, expected_xy[illuminant], 5e-5), xy)
        # ICC.1:2022, 7.2.16: the PCS white as the profiles store it
        self.assertEqual(ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50], (0.9642, 1.0, 0.8249))

    def test_fluorescent_illuminants(self):
        """Test the FL, HP and LED whites against the calculation of ILLUMINANTS_CALCULATED: the
        ones ASTM E308 doesn't list are that calculation rounded to 5 decimals, and the ASTM E308 ones (FL2, FL7
        and FL11) are within 2e-5 of it for 2° and 3.7e-4 for 10°"""
        astm = (Illuminant.FL2, Illuminant.FL7, Illuminant.FL11)
        for observer, key, astm_tolerance in ((Observer.DEG_2, "2", 2e-5), (Observer.DEG_10, "10", 3.7e-4)):
            for name, calculated in ILLUMINANTS_CALCULATED[key].items():
                if not name.startswith(("FL", "HP", "LED")):
                    continue
                illuminant = Illuminant(name)
                with self.subTest(observer=observer, illuminant=illuminant):
                    result = ILLUMINANTS[observer][illuminant]
                    if illuminant in astm:
                        self.assertTrue(all_close(result, calculated, astm_tolerance), result)
                    else:
                        self.assertEqual(result, tuple(round(value, 5) for value in calculated))

    def test_cie_2018_illuminants(self):
        """Test the 2° xy of FL3.1-FL3.15, HP1-HP5 and LED-B1 to LED-V2 against the 4 decimals CIE 015:2018
        prints in Tables 13.2, 13.3, 14 and 15. Table 15 matches a sum of the LEDs' 5 nm data: summed at 1 nm,
        LED-V1 has x = 0.45474, so it's checked within 1e-4"""
        printed = {
            "FL3.1": (0.4407, 0.4033), "FL3.2": (0.3808, 0.3734), "FL3.3": (0.3153, 0.3439),
            "FL3.4": (0.4429, 0.4043), "FL3.5": (0.3749, 0.3672), "FL3.6": (0.3488, 0.3600),
            "FL3.7": (0.4384, 0.4045), "FL3.8": (0.3820, 0.3832), "FL3.9": (0.3499, 0.3591),
            "FL3.10": (0.3455, 0.3560), "FL3.11": (0.3245, 0.3434), "FL3.12": (0.4377, 0.4037),
            "FL3.13": (0.3831, 0.3724), "FL3.14": (0.3447, 0.3609), "FL3.15": (0.3127, 0.3288),
            "HP1": (0.5330, 0.4150), "HP2": (0.4778, 0.4158), "HP3": (0.4302, 0.4075), "HP4": (0.3812, 0.3797),
            "HP5": (0.3776, 0.3713), "LED-B1": (0.4560, 0.4078), "LED-B2": (0.4357, 0.4012),
            "LED-B3": (0.3756, 0.3723), "LED-B4": (0.3422, 0.3502), "LED-B5": (0.3118, 0.3236),
            "LED-BH1": (0.4474, 0.4066), "LED-RGB1": (0.4557, 0.4211), "LED-V1": (0.4548, 0.4044),
            "LED-V2": (0.3781, 0.3775)}
        for name, xy in printed.items():
            with self.subTest(illuminant=name):
                X, Y, Z = ILLUMINANTS[Observer.DEG_2][Illuminant(name)]
                tolerance = 1e-4 if name == "LED-V1" else 5e-5
                self.assertTrue(all_close((X / (X + Y + Z), Y / (X + Y + Z)), xy, tolerance), name)

    def test_adaptation_matrices(self):
        """Test that every Adaptation member has a matrix, that XYZ scaling is the identity, and that the
        third (S) row of von Kries, Hunt-Pointer-Estevez and CAT02 Brill 2008 uses Z alone"""
        self.assertEqual(set(ADAPTATION_MATRICES), set(Adaptation))
        for adaptation in (Adaptation.VON_KRIES, Adaptation.HUNT_POINTER_ESTEVEZ, Adaptation.CAT02_BRILL2008):
            with self.subTest(adaptation=adaptation):
                self.assertEqual(ADAPTATION_MATRICES[adaptation][2][:2], (0, 0))
        self.assertTrue(numpy.array_equal(ADAPTATION_MATRICES[Adaptation.XYZ_SCALING], numpy.eye(3)))

    def test_d65_10_to_d50_2(self):
        """Test that MAT_D65_10_TO_D50_2 takes the 10° D65 white to within 5e-4 of ICC D50 (it's fitted to
        reflectances, not to the white), and that estimate_10_degrees gives the 10° white exactly"""
        d65_10, icc_d50 = ILLUMINANTS[Observer.DEG_10][Illuminant.D65], ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50]
        self.assertTrue(all_close(numpy.array(MAT_D65_10_TO_D50_2) @ d65_10, icc_d50, 5e-4))
        matrix = estimate_10_degrees(get_working_space_matrix(ColorSpace.SRGB), d65_10)
        self.assertTrue(all_close([sum(row) for row in matrix], d65_10, 1e-12))

    def test_read_only(self):
        """Test that the tables, the ones inside them included, can't be changed"""
        curves = DATA_ALEXA_LOG_C_CURVE_CONVERSION
        for table in (COLOR_SPACES, ILLUMINANTS, *ILLUMINANTS.values(), ADAPTATION_MATRICES, OKLAB_MATRICES, YCBCR_WEIGHTS,
                      curves, *curves.values(), *(methods for firmware in curves.values() for methods in firmware.values())):
            key = next(iter(table))
            with self.subTest(key=key), self.assertRaises(TypeError):
                table[key] = table[key]

    def test_ycbcr_weights(self):
        """Test that every YCbCrStandard member has its three luma weights, that they add up to exactly 1 as
        decimals, and that they have at most the 4 decimals RGB_to_YCbCr's integer calculation needs"""
        self.assertEqual(set(YCBCR_WEIGHTS), set(YCbCrStandard))
        for standard, weights in YCBCR_WEIGHTS.items():
            with self.subTest(standard=standard):
                decimals = [Decimal(repr(weight)) for weight in weights]
                self.assertEqual(len(decimals), 3)
                self.assertEqual(sum(decimals), 1)
                self.assertTrue(all(weight == round(weight, 4) for weight in decimals), decimals)

    def test_color_spaces(self):
        """Test that every color space's white point is its illuminant's (they're printed with 3 or 4
        decimals) and that it has a transfer function"""
        for space, data in COLOR_SPACES.items():
            with self.subTest(space=space):
                X, Y, Z = ILLUMINANTS[Observer.DEG_2][data.illuminant]
                self.assertTrue(all_close(data.whitepoint, (X / (X + Y + Z), Y / (X + Y + Z)), 5e-4))
                self.assertTrue(callable(data.transfer_function))

    def test_published_matrices(self):
        """Test that every published `to_XYZ` is the matrix of the primaries and the white point within
        3e-4 (the farthest, ROMM RGB's with 4 decimals, is off by 2.1e-4), and `to_RGB` its inverse
        within 2e-4"""
        for space, data in COLOR_SPACES.items():
            published = data.published_matrices
            if not published:
                continue
            with self.subTest(space=space):
                to_xyz = numpy.array(published.to_XYZ)
                self.assertLess(numpy.abs(to_xyz - self.primaries_matrix(data)).max(), 3e-4)
                self.assertLess(numpy.abs(numpy.linalg.inv(to_xyz) - published.to_RGB).max(), 2e-4)

    def test_adapted_published_matrices(self):
        """Test the ICC's sRGB -> XYZ matrix for ICC D50: its rows sum to the ICC D50 white, it's within 5e-5
        of the calculated Bradford adaptation, and PUBLISHED uses it (and its inverse) for sRGB and linear sRGB
        with any adaptation, but not for the 10° observer"""
        printed = COLOR_SPACES[ColorSpace.SRGB].published_matrices.to_XYZ_adapted[Illuminant.ICC_D50]
        icc_d50 = ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50]
        self.assertTrue(all_close(numpy.array(printed).sum(axis=1), icc_d50, 1e-7))
        calculated = numpy.array(get_working_space_matrix(ColorSpace.SRGB, Illuminant.ICC_D50))
        self.assertLess(numpy.abs(calculated - printed).max(), 5e-5)
        with settings(matrix_source=MatrixSource.PUBLISHED):
            for space in (ColorSpace.SRGB, ColorSpace.SRGB_LINEAR):
                for adaptation in (Adaptation.BRADFORD, Adaptation.CAT02):
                    with self.subTest(space=space, adaptation=adaptation):
                        self.assertEqual(get_working_space_matrix(space, Illuminant.ICC_D50, adaptation=adaptation),
                                         printed)
                        to_rgb = get_working_space_matrix(space, Illuminant.ICC_D50, to_xyz=False)
                        self.assertLess(numpy.abs(numpy.array(to_rgb) @ printed - numpy.eye(3)).max(), 1e-12)
            self.assertNotEqual(
                get_working_space_matrix(ColorSpace.SRGB, Illuminant.ICC_D50, observer=Observer.DEG_10), printed)

    def test_calculated_matrices(self):
        """Test that the conversions use the matrix calculated from the primaries and the white point, not
        the published one, so sRGB and Rec. 709 (same primaries and white) give the same XYZ"""
        for space, data in COLOR_SPACES.items():
            with self.subTest(space=space):
                matrix = numpy.array(get_working_space_matrix(space))
                self.assertLess(numpy.abs(matrix - self.primaries_matrix(data)).max(), 1e-15)
        self.assertEqual(get_working_space_matrix(ColorSpace.SRGB), get_working_space_matrix(ColorSpace.REC_709))

    def test_conversion_matrices(self):
        """Test every published matrix between two color spaces (`to_color_spaces`) against the conversion
        through XYZ, with the adaptation each publisher used. Every printed matrix needs a case here. The
        4-decimal ITU-R and DJI ones and the RED ones are off by up to 2.4e-4, and Panasonic's ACES one, whose
        adaptation isn't named, by 2.4e-4 with Bradford."""
        S, A = ColorSpace, Adaptation
        ap1 = (S.ACESCC, S.ACESCCT, S.ACESCG, S.ACESPROXY)
        cases = {
            **{(S.ACES2065_1, space): (A.BRADFORD, 1e-9) for space in ap1},
            **{(space, S.ACES2065_1): (A.BRADFORD, 1e-9) for space in ap1},
            (S.ARRI_WIDE_GAMUT_3, S.ACES2065_1): (A.CAT02, 1e-5),
            (S.ARRI_WIDE_GAMUT_3, S.REC_709): (A.BRADFORD, 1e-6),
            (S.ARRI_WIDE_GAMUT_4, S.ACES2065_1): (A.CAT02, 1e-5),
            (S.DJI_D_GAMUT, S.REC_709): (A.BRADFORD, 3e-4),
            (S.REC_709, S.DJI_D_GAMUT): (A.BRADFORD, 3e-4),
            (S.REC_709, S.REC_2020): (A.BRADFORD, 5e-5),
            (S.REC_2020, S.REC_709): (A.BRADFORD, 5e-5),
            (S.REDWIDEGAMUTRGB, S.ACES2065_1): (A.BRADFORD, 3e-4),
            (S.ACES2065_1, S.REDWIDEGAMUTRGB): (A.BRADFORD, 3e-4),
            (S.REDWIDEGAMUTRGB, S.REC_709): (A.BRADFORD, 3e-4),
            (S.REC_709, S.REDWIDEGAMUTRGB): (A.BRADFORD, 3e-4),
            (S.REDWIDEGAMUTRGB, S.REC_2020): (A.BRADFORD, 1e-6),
            (S.REC_2020, S.REDWIDEGAMUTRGB): (A.BRADFORD, 1e-6),
            (S.V_GAMUT, S.REC_709): (A.BRADFORD, 1e-6),
            (S.V_GAMUT, S.ACES2065_1): (A.BRADFORD, 3e-4),
        }
        printed = {(source, target): matrix for source, data in COLOR_SPACES.items()
                   if data.published_matrices for target, matrix in data.published_matrices.to_color_spaces.items()}
        self.assertEqual(set(printed), set(cases))
        for (source, target), (adaptation, tolerance) in cases.items():
            with self.subTest(source=source, target=target):
                illuminant = COLOR_SPACES[target].illuminant
                from_xyz = numpy.array(get_working_space_matrix(target, white=illuminant, to_xyz=False))
                to_xyz = numpy.array(get_working_space_matrix(source, white=illuminant, adaptation=adaptation))
                self.assertLess(numpy.abs(from_xyz @ to_xyz - printed[source, target]).max(), tolerance)

    def test_eci_regebe(self):
        """Test `ICC_D50_TO_REGEBE`: the ECI primaries with the D65 white xy (0.3127, 0.3290), after
        Bradford from ICC D50 to that white, to within 2e-4"""
        eci_d65 = COLOR_SPACES[ColorSpace.ECI_RGB]._replace(whitepoint=(0.3127, 0.3290))
        d65 = (0.3127 / 0.3290, 1.0, (1 - 0.3127 - 0.3290) / 0.3290)
        icc_d50 = ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50]
        expected = numpy.linalg.inv(self.primaries_matrix(eci_d65)) @ get_adaptation_matrix(icc_d50, d65)
        self.assertLess(numpy.abs(expected - ICC_D50_TO_REGEBE).max(), 2e-4)

    def test_rec_2100(self):
        """Test that Rec. 2100 has the primaries, white and RGB <-> XYZ matrices of Rec. 2020, with PQ. The
        matrices to other RGB spaces are printed for Rec. 2020 only."""
        rec_2020, rec_2100 = COLOR_SPACES[ColorSpace.REC_2020], COLOR_SPACES[ColorSpace.REC_2100]
        for field in ("illuminant", "primaries", "whitepoint"):
            self.assertEqual(getattr(rec_2100, field), getattr(rec_2020, field))
        for field in ("to_XYZ", "to_RGB"):
            self.assertEqual(getattr(rec_2100.published_matrices, field), getattr(rec_2020.published_matrices, field))
        self.assertIs(rec_2100.transfer_function, PQ)
