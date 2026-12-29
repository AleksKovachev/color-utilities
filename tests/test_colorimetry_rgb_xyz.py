"""Tests for the `colorimetry.rgb_xyz` module"""
# pylint: disable=invalid-name
import itertools
import unittest

import numpy

from color_utilities import (Adaptation, ColorSpace, Gamut, Illuminant, Lab_to_RGB, MatrixSource,
                             Observer, RGB_to_Lab, RGBOut, ScaleOut, settings, YCbCrStandard)
from color_utilities.colorimetry import (get_conversion_matrix, get_working_space_matrix,
                                         RGB_to_RGB, RGB_to_XYZ, RGB_to_XYZ_custom, XYZ_to_RGB,
                                         XYZ_to_RGB_custom)
from color_utilities.data.color_spaces import COLOR_SPACES
from color_utilities.data.illuminants import ILLUMINANTS
from color_utilities.transfer_functions import Rec2020, Rec709, SLog
from color_utilities.video import RGB_to_YCbCr

from .helpers import all_close


class TestXYZConverters(unittest.TestCase):
    """Tests for the RGB<->XYZ conversions

    The expected values are calculated independently of the library: sRGB decoding/encoding of
    IEC 61966-2-1, the RGB<->XYZ matrix calculated from its primaries and the xy white (0.3127, 0.3290),
    and Bradford adaptation to D50 (from ILLUMINANTS) starting from the white of that matrix
    (its row sums: 0.9504559, 1, 1.0890578)"""

    def test_rgb_to_xyz(self):
        """Test RGB->XYZ conversion for sRGB"""
        res = RGB_to_XYZ('7838d5', illuminant=Illuminant.D50, color_space=ColorSpace.SRGB)
        expected = (19.233534358618137, 11.047520279601853, 48.16692125219864)
        self.assertTrue(all_close(res, expected, 1e-9), res)

        res = RGB_to_XYZ(254/255, 220/255, 145/255, output=ScaleOut.DIRECT)
        expected = (71.57450814706772, 74.30297029704606, 37.36077258089662)
        self.assertTrue(all_close(res, expected, 1e-9), res)

    def test_xyz_to_rgb(self):
        """Test XYZ->RGB conversion for sRGB"""
        self.assertEqual(XYZ_to_RGB(21, 12, 64, color_space=ColorSpace.SRGB), (117, 62, 213))

        res = XYZ_to_RGB(71.57450814706772, 74.30297029704606, 37.36077258089662)
        self.assertEqual(res, (254, 220, 145))

    def test_custom_white(self):
        """Test the custom white functions against the illuminant ones and their round trip"""
        d50 = ILLUMINANTS[Observer.DEG_2][Illuminant.D50]
        res = RGB_to_XYZ_custom('7838d5', white=d50)
        self.assertEqual(res, RGB_to_XYZ('7838d5', illuminant=Illuminant.D50))
        # Any scale of the white is the same white
        self.assertTrue(all_close(RGB_to_XYZ_custom('7838d5', white=[i * 100 for i in d50]), res, 1e-12))
        self.assertEqual(XYZ_to_RGB_custom(res, white=d50), (120, 56, 213))

        d65_10 = ILLUMINANTS[Observer.DEG_10][Illuminant.D65]
        res = RGB_to_XYZ_custom('7838d5', white=d65_10, observer=Observer.DEG_10, color_space=ColorSpace.ADOBE_RGB)
        expected = RGB_to_XYZ(
            '7838d5', illuminant=Illuminant.D65, observer=Observer.DEG_10, color_space=ColorSpace.ADOBE_RGB)
        self.assertEqual(res, expected)

        # RGB white gives exactly the custom white
        res = RGB_to_XYZ_custom(255, 255, 255, white=(0.9, 1.0, 0.8), output=ScaleOut.NORMALIZED)
        self.assertTrue(all_close(res, (0.9, 1.0, 0.8), 1e-12), res)

        for white in ((0.9, 1.0), (0.9, 0, 0.8), (0.9, float("nan"), 0.8), Illuminant.D50, "D50"):
            with self.subTest(white=white), self.assertRaises((TypeError, ValueError)):
                RGB_to_XYZ_custom('7838d5', white=white)

    def test_enum_arguments(self):
        """Test that illuminants, observers and color spaces take only their enum members, and the aliases"""
        self.assertIs(Illuminant.F2, Illuminant.FL2)
        self.assertIs(ColorSpace.BT_709, ColorSpace.REC_709)
        self.assertIs(COLOR_SPACES[ColorSpace.ROMM_RGB], COLOR_SPACES[ColorSpace.PROPHOTO])
        with self.assertRaises(TypeError):
            RGB_to_XYZ('7838d5', illuminant="D50")
        with self.assertRaises(TypeError):
            RGB_to_XYZ('7838d5', observer=2)
        with self.assertRaises(TypeError):
            RGB_to_XYZ('7838d5', color_space="SRGB")
        with self.assertRaises(TypeError):
            RGB_to_YCbCr('7838d5', standard="ITU-R BT.601")
        # BT.470-6 has the weights of BT.601, but it's a member of its own, not an alias
        self.assertIsNot(YCbCrStandard.BT_470_6, YCbCrStandard.BT_601)
        self.assertEqual(RGB_to_YCbCr('7838d5', standard=YCbCrStandard.BT_470_6),
                         RGB_to_YCbCr('7838d5', standard=YCbCrStandard.BT_601))

    def test_10_degree_whites(self):
        """Test the 10° observer: ICC D50 and CSS D50 use the 10° D50, CSS D65 the 10° D65, the 2°-only
        whites raise"""
        res = RGB_to_XYZ('7838d5', illuminant=Illuminant.D50, observer=Observer.DEG_10)
        for white in (Illuminant.ICC_D50, Illuminant.CSS_D50):
            with self.subTest(illuminant=white):
                self.assertEqual(RGB_to_XYZ('7838d5', illuminant=white, observer=Observer.DEG_10), res)
        res = RGB_to_XYZ('7838d5', illuminant=Illuminant.D65, observer=Observer.DEG_10)
        self.assertEqual(RGB_to_XYZ('7838d5', illuminant=Illuminant.CSS_D65, observer=Observer.DEG_10), res)
        for white in (Illuminant.ACES, Illuminant.DCI_P3, Illuminant.BLACKMAGIC_WIDE_GAMUT):
            with self.subTest(illuminant=white), self.assertRaises(ValueError):
                RGB_to_XYZ('7838d5', illuminant=white, observer=Observer.DEG_10)

    def test_transfer_function_options(self):
        """Test that an option a transfer function doesn't take raises, and the XYZ functions pass them on"""
        with self.assertRaises(TypeError):
            SLog((0.5, 0.5, 0.5), wrong_spelling=False)
        with self.assertRaisesRegex(TypeError, "EI"):
            RGB_to_XYZ(0.5, 0.5, 0.5, options={"EI": 1600})
        for EI in (800, 1600):
            with self.subTest(EI=EI):
                arguments = {"color_space": ColorSpace.ARRI_WIDE_GAMUT_3, "options": {"EI": EI}}
                XYZ = RGB_to_XYZ(0.4, 0.5, 0.3, output=ScaleOut.NORMALIZED, **arguments)
                result = XYZ_to_RGB(XYZ, big_float=False, output=RGBOut.NORMALIZED, **arguments)
                self.assertTrue(all_close(result, (0.4, 0.5, 0.3), 1e-12), result)
        # The depth goes to the transfer function, but not into the caller's dictionary
        options = {"EI": 1600}
        RGB_to_XYZ(0.4, 0.5, 0.3, depth=10, color_space=ColorSpace.ARRI_WIDE_GAMUT_3, options=options)
        self.assertEqual(options, {"EI": 1600})
        # A misspelled argument is named together with the function that was called
        with self.assertRaisesRegex(TypeError, "RGB_to_XYZ.*iluminant"):
            RGB_to_XYZ(0.5, 0.5, 0.5, iluminant=Illuminant.D50)  # pylint: disable=unexpected-keyword-arg

    def test_depth(self):
        """Test the depth of the XYZ functions: of the input, the output and the transfer function"""
        self.assertTrue(all_close(RGB_to_XYZ(1023, 512, 0, depth=10), RGB_to_XYZ(1.0, 512 / 1023, 0.0), 1e-12))
        self.assertEqual(XYZ_to_RGB(RGB_to_XYZ(1023, 512, 0, depth=10), depth=10), (1023, 512, 0))
        # S-Log of 0.5 depends on the depth (its legal range)
        options = {"color_space": ColorSpace.S_GAMUT, "output": ScaleOut.NORMALIZED}
        self.assertNotEqual(RGB_to_XYZ(0.5, 0.5, 0.5, depth=10, **options),
                            RGB_to_XYZ(0.5, 0.5, 0.5, depth=12, **options))
        self.assertEqual(Lab_to_RGB(RGB_to_Lab(1000, 20, 500, depth=10), depth=10), (1000, 20, 500))


class TestRGBToRGB(unittest.TestCase):
    """Tests for RGB_to_RGB and get_conversion_matrix"""

    def through_XYZ(self, color, source, target):
        """The conversion as RGB_to_XYZ and XYZ_to_RGB do it, in the target's white, as normalized floats"""
        white = COLOR_SPACES[target].illuminant
        XYZ = RGB_to_XYZ(color, color_space=source, illuminant=white, output=ScaleOut.NORMALIZED)
        return XYZ_to_RGB(XYZ, big_float=False, color_space=target, illuminant=white, gamut=Gamut.KEEP,
                          output=RGBOut.NORMALIZED)

    def test_same_as_through_XYZ(self):
        """Test that the calculated matrix gives the same result as going through XYZ. With different whites, that
        needs the white of the illuminant table in the matrices too."""
        S = ColorSpace
        for source, target, matrix_source in (
                (S.SRGB, S.DISPLAY_P3, MatrixSource.CALCULATED_XY_WHITE),
                (S.REC_2020, S.ADOBE_RGB, MatrixSource.CALCULATED_XY_WHITE),
                (S.PROPHOTO, S.SRGB, MatrixSource.CALCULATED_TABLE_WHITE),
                (S.V_GAMUT, S.ACES2065_1, MatrixSource.CALCULATED_TABLE_WHITE),
                (S.ACESCCT, S.REC_709, MatrixSource.CALCULATED_TABLE_WHITE)):
            with self.subTest(source=source, target=target), settings(matrix_source=matrix_source):
                color = (0.8, 0.3, 0.2)
                result = RGB_to_RGB(color, source=source, target=target, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(result, self.through_XYZ(color, source, target), 1e-12))

    def test_white_and_round_trip(self):
        """Test that for every pair of color spaces white stays white, and the matrices of the two directions are
        inverses. The published matrices are rounded, so they only come close."""
        for matrix_source, tolerance in ((MatrixSource.CALCULATED_XY_WHITE, 1e-13),
                                         (MatrixSource.CALCULATED_TABLE_WHITE, 1e-13),
                                         (MatrixSource.PUBLISHED, 6e-4)):
            with settings(matrix_source=matrix_source):
                for source, target in itertools.combinations(ColorSpace, 2):
                    with self.subTest(matrix_source=matrix_source, source=source, target=target):
                        there = numpy.array(get_conversion_matrix(source, target))
                        back = numpy.array(get_conversion_matrix(target, source))
                        self.assertLess(numpy.abs(there.sum(axis=1) - 1).max(), tolerance)
                        self.assertLess(numpy.abs(back.sum(axis=1) - 1).max(), tolerance)
                        self.assertLess(numpy.abs(back @ there - numpy.eye(3)).max(), tolerance)

    def test_CSS(self):
        """Test sRGB <-> ProPhoto RGB against the sRGB and the D65 to D50 matrices of CSS Color 4's sample code

        CSS's ProPhoto RGB matrix isn't used, because its primaries aren't the standard's (ISO 22028-2, 4 decimals). \
        Their 6 decimals match the x, y of the rounded X, Y, Z values in Adobe's ProPhoto ICC profile.

        ### References:
            - The sample code: https://github.com/w3c/csswg-drafts/blob/main/css-color-4/conversions.js
        """
        sRGB_to_XYZ = ((506752 / 1228815, 87881 / 245763, 12673 / 70218),
                       (87098 / 409605, 175762 / 245763, 12673 / 175545),
                       (7918 / 409605, 87881 / 737289, 1001167 / 1053270))
        D65_to_D50 = ((1.0479297925449969, 0.022946870601609652, -0.05019226628920524),
                      (0.02962780877005599, 0.9904344267538799, -0.017073799063418826),
                      (-0.009243040646204504, 0.015055191490298152, 0.7518742814281371))
        XYZ_to_ProPhoto = get_working_space_matrix(ColorSpace.PROPHOTO, to_xyz=False)
        expected = numpy.array(XYZ_to_ProPhoto) @ numpy.array(D65_to_D50) @ numpy.array(sRGB_to_XYZ)
        there = numpy.array(get_conversion_matrix(ColorSpace.SRGB, ColorSpace.PROPHOTO))
        back = numpy.array(get_conversion_matrix(ColorSpace.PROPHOTO, ColorSpace.SRGB))
        self.assertLess(numpy.abs(there - expected).max(), 1e-12)
        self.assertLess(numpy.abs(back - numpy.linalg.inv(expected)).max(), 1e-12)

    def test_outputs(self):
        """Test the output forms, the bit depths, a gray staying gray and the same color space"""
        self.assertEqual(RGB_to_RGB("ff8040", source=ColorSpace.SRGB, target=ColorSpace.SRGB), (255, 128, 64))
        self.assertEqual(RGB_to_RGB("ff0000", source=ColorSpace.SRGB, target=ColorSpace.DISPLAY_P3,
                                    output=RGBOut.HEX), "ea3323")
        # 8-bit input, 10-bit output
        result = RGB_to_RGB(255, 0, 0, source=ColorSpace.SRGB, target=ColorSpace.REC_2020, target_depth=10)
        self.assertTrue(all(0 <= i <= 1023 for i in result) and max(result) > 255)
        gray = RGB_to_RGB(0.5, 0.5, 0.5, source=ColorSpace.ARRI_WIDE_GAMUT_3, target=ColorSpace.REC_709,
                          source_options={"EI": 800}, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(gray, (gray[0],) * 3, 1e-12))

    def test_options(self):
        """Test that each color space's options go to its own transfer function, and stay in the caller's dict"""
        options = {"EI": 1600}
        base = RGB_to_RGB(0.5, 0.5, 0.5, source=ColorSpace.ARRI_WIDE_GAMUT_3, target=ColorSpace.REC_709,
                          output=RGBOut.NORMALIZED)
        changed = RGB_to_RGB(0.5, 0.5, 0.5, source=ColorSpace.ARRI_WIDE_GAMUT_3, target=ColorSpace.REC_709,
                             source_options=options, output=RGBOut.NORMALIZED)
        self.assertNotEqual(base, changed)
        self.assertEqual(options, {"EI": 1600})
        with self.assertRaises(TypeError):
            RGB_to_RGB(0.5, 0.5, 0.5, source=ColorSpace.SRGB, target=ColorSpace.REC_709, target_options={"EI": 800})

    def test_wrong_arguments(self):
        """Test that the color spaces, the gamut and the mapping must be members of their enums"""
        with self.assertRaises(TypeError):
            RGB_to_RGB(0.5, 0.5, 0.5, source="sRGB", target=ColorSpace.REC_709)
        with self.assertRaises(TypeError):
            RGB_to_RGB(0.5, 0.5, 0.5, source=ColorSpace.SRGB, target=ColorSpace.REC_709, gamut="clip")
        with self.assertRaises(TypeError):
            get_conversion_matrix(ColorSpace.SRGB, "Rec. 709")

    def test_same_primaries(self):
        """Test that color spaces with the same primaries and white get the identity matrix, published or not"""
        identity = tuple(tuple(float(i == j) for j in range(3)) for i in range(3))
        self.assertEqual(get_conversion_matrix(ColorSpace.ACESCG, ColorSpace.ACESCCT), identity)
        with settings(matrix_source=MatrixSource.PUBLISHED):
            self.assertEqual(get_conversion_matrix(ColorSpace.SRGB, ColorSpace.REC_709), identity)

    def test_published(self):
        """Test that PUBLISHED uses the printed matrix, the inverse of the one printed for the other direction,
        and the published RGB <-> XYZ matrices when no document prints one for the pair"""
        S = ColorSpace
        printed = COLOR_SPACES[S.REC_709].published_matrices.to_color_spaces[S.REC_2020]
        self.assertNotEqual(get_conversion_matrix(S.REC_709, S.REC_2020), printed)
        with settings(matrix_source=MatrixSource.PUBLISHED):
            self.assertEqual(get_conversion_matrix(S.REC_709, S.REC_2020), printed)
            # ARRI prints only Wide Gamut 3 -> Rec. 709
            inverse = numpy.linalg.inv(COLOR_SPACES[S.ARRI_WIDE_GAMUT_3].published_matrices.to_color_spaces[S.REC_709])
            matrix = get_conversion_matrix(S.REC_709, S.ARRI_WIDE_GAMUT_3)
            self.assertLess(numpy.abs(numpy.array(matrix) - inverse).max(), 1e-12)
            # A printed matrix keeps ARRI's CAT02, whatever adaptation is asked for
            self.assertEqual(get_conversion_matrix(S.ARRI_WIDE_GAMUT_3, S.ACES2065_1, Adaptation.BRADFORD),
                             COLOR_SPACES[S.ARRI_WIDE_GAMUT_3].published_matrices.to_color_spaces[S.ACES2065_1])
            # sRGB -> Display P3 has no printed matrix: the published matrices of both through XYZ
            from_xyz = numpy.array(get_working_space_matrix(S.DISPLAY_P3, to_xyz=False))
            to_xyz = numpy.array(get_working_space_matrix(S.SRGB, illuminant=Illuminant.D65))
            matrix = get_conversion_matrix(S.SRGB, S.DISPLAY_P3)
            self.assertLess(numpy.abs(numpy.array(matrix) - from_xyz @ to_xyz).max(), 1e-15)
            result = RGB_to_RGB(0.8, 0.3, 0.2, source=S.REC_709, target=S.REC_2020, gamut=Gamut.KEEP,
                                output=RGBOut.NORMALIZED)
            linear_709 = Rec709((0.8, 0.3, 0.2), decode=True)
            expected = Rec2020(tuple(numpy.array(printed) @ linear_709), output=RGBOut.NORMALIZED)
            self.assertTrue(all_close(result, expected, 1e-12))

    def test_adobe_rgb(self):
        """Test that an 8-bit color comes back from sRGB -> Adobe RGB -> sRGB"""
        srgb, adobe = ColorSpace.SRGB, ColorSpace.ADOBE_RGB
        in_adobe = RGB_to_RGB('7838d5', source=srgb, target=adobe)
        self.assertEqual(RGB_to_RGB(in_adobe, source=adobe, target=srgb), (120, 56, 213))
