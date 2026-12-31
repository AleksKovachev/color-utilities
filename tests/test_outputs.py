"""Tests for the output forms and their rounding"""
import unittest

import color_utilities as cu
from color_utilities import (HSV_to_RGB, HueOut, LStarOut, RGB_to_CMYK_approx, RGB_to_Hex, RGB_to_HLS, RGB_to_HSL,
                             RGB_to_HSV, RGB_to_Lab, RGB_to_WebSafe, RGBOut, ScaleOut)
from color_utilities._internal.inputs import check_HSW
from color_utilities._internal.outputs import return_LStar, return_RGB, return_RGBA, return_scale
from color_utilities.colorimetry import Lab_to_XYZ, RGB_to_XYZ, RGB_to_Yxy, XYZ_to_RGB, XYZ_to_Yxy
from color_utilities.research_models import RGB_to_IHLS


class TestOutputs(unittest.TestCase):
    """Tests for the output forms: tuples of Python numbers, rounded halves up"""

    def test_python_numbers_and_tuples(self):
        """Test that every result is a tuple of Python ints or floats, never numpy numbers or lists"""
        results = (XYZ_to_RGB(40.0, 50.0, 30.0, output=RGBOut.NORMALIZED), RGB_to_XYZ('7838d5'),
                   RGB_to_IHLS('7838d5', output=HueOut.DIRECT), RGB_to_Lab('7838d5'), RGB_to_Yxy('7838d5'),
                   Lab_to_XYZ(50, 10, 10), RGB_to_CMYK_approx('7838d5'), check_HSW([200, 50, 50]),
                   return_scale([0.1, 0.2, 0.3], ScaleOut.DIRECT))
        for result in results:
            with self.subTest(result=result):
                self.assertIs(type(result), tuple)
                self.assertTrue(all(type(i) in (int, float) for i in result), result)
        self.assertEqual(return_scale([0.01, 0.02, 0.03], ScaleOut.ROUND), (1, 2, 3))

    def test_return_scale(self):
        """Test the scale and the rounding of each value"""
        values = (0.2, 0.31271, 0.32902)
        self.assertEqual(return_scale(values, ScaleOut.ROUND, scales=(100, 1, 1), rounded=(True, False, False)),
                         (20, 0.31271, 0.32902))
        self.assertEqual(return_scale(values, ScaleOut.NORMALIZED), values)
        self.assertEqual(return_scale((0.5,), ScaleOut.DIRECT, scales=360), (180.0,))
        with self.assertRaises(TypeError):
            return_scale(values, RGBOut.ROUND)

    def test_return_lstar(self):
        """Test that DIRECT gives floats, ROUND ints, and that only a hue of 360 rounds to 0"""
        self.assertEqual(repr(return_LStar((50, 1.5, 359.6), LStarOut.DIRECT, has_hue=True)), "(50.0, 1.5, 359.6)")
        self.assertEqual(repr(return_LStar((50.5, -1.5, 359.6), LStarOut.ROUND)), "(51, -1, 360)")
        self.assertEqual(repr(return_LStar((50.5, 1.5, 359.6), LStarOut.ROUND, has_hue=True)), "(51, 2, 0)")
        self.assertEqual(return_LStar((50.5, 1.5, 359.4), LStarOut.ROUND, has_hue=True), (51, 2, 359))
        with self.assertRaises(TypeError):
            return_LStar((50, 1, 2), ScaleOut.ROUND)

    def test_halves_round_up(self):
        """Test that the hue, scale and Lab outputs round halves up, as return_RGB does"""
        # (0, 3, 24) has the hue 232.5 and the lightness 4.70588...
        self.assertEqual(RGB_to_HSL(0, 3, 24), (233, 100, 5))
        self.assertEqual(RGB_to_HSL(0, 3, 24, output=HueOut.HALF_NORMALIZED)[0], 233)
        self.assertEqual(cu.get_hue(0, 3, 24, output=ScaleOut.ROUND), 233)
        self.assertEqual(XYZ_to_Yxy(12.5, 12.5, 12.5, output=ScaleOut.ROUND)[0], 13)
        self.assertEqual(return_scale((0.025, -0.025), ScaleOut.ROUND), (3, -2))

    def test_noisy_halves_round_up(self):
        """Test that the hue models round up exact halves that float noise puts a hair below .5"""
        # The hue of (0, 120, 7) is 123.5, the HSL saturation of (7, 9, 105) and the HSV one of (7, 9, 56) 87.5
        self.assertEqual(RGB_to_HSL(0, 120, 7)[0], 124)
        self.assertEqual(RGB_to_HLS(0, 120, 7, output=HueOut.HALF_NORMALIZED)[0], 124)
        self.assertEqual(cu.get_hue(0, 120, 7, output=ScaleOut.ROUND), 124)
        self.assertEqual(RGB_to_HSL(7, 9, 105)[1], 88)
        self.assertEqual(RGB_to_HSV(7, 9, 56)[1], 88)

    def test_noisy_code_value_halves_round_up(self):
        """Test that code values round up exact halves that float noise puts a hair below .5, at any depth"""
        # G of HSV (20, 100, 50) is 255 / 6 = 42.5. At 24 bits, G of HSV (2, 100, 100) is 1118481 / 2, and
        # the noise there is larger than at 8 bits, so the margin has to grow with the value.
        self.assertEqual(HSV_to_RGB(20, 100, 50), (128, 43, 0))
        self.assertEqual(HSV_to_RGB(2, 100, 100, depth=24)[1], 559241)

    def test_gray_hue(self):
        """Test that a gray's hue is 0, as a float except for ROUND"""
        self.assertEqual(cu.get_hue(5, 5, 5), 0.0)
        self.assertIs(type(cu.get_hue(5, 5, 5)), float)
        self.assertIs(type(cu.get_hue(5, 5, 5, output=ScaleOut.ROUND)), int)

    def test_return_rgb_rounding(self):
        """Test that return_RGB rounds halves towards +infinity, as CSS Color 4 does"""
        self.assertEqual(return_RGB((126.5, 0.5, 2.5), output=RGBOut.ROUND), (127, 1, 3))
        self.assertEqual(return_RGB((126.5, 0.5, 2.5), output=RGBOut.HEX), "7f0103")
        self.assertEqual(return_RGB((0.5, 0.5, 0.5), normalized_input=True, output=RGBOut.ROUND), (128, 128, 128))
        self.assertEqual(return_RGB((-2.5, 126.4, 1.5), clamp=False, output=RGBOut.ROUND), (-2, 126, 2))

    def test_rounding_sites(self):
        """Test that the other functions rounding R, G, B or alpha also round halves towards +infinity"""
        # Each product below is an exact half: 126.5 / 255 * 255 == 126.5 and 0.3 * 255 == 76.5
        self.assertEqual(RGB_to_Hex((126.5 / 255, 0.5 / 255, 2.5 / 255)), "#7f0103")
        self.assertEqual(return_RGBA((0.0, 0.0, 0.0, 0.3), RGBOut.ROUND), (0, 0, 0, 77))
        self.assertEqual(return_RGBA((0.0, 0.0, 0.0, 0.3), RGBOut.HEX), "0000004d")
        result = cu.interpolate_color((0, 0, 0), (253, 253, 253), output=RGBOut.DIRECT)
        self.assertEqual(result, (126.5, 126.5, 126.5))
        self.assertEqual(cu.interpolate_color((0, 0, 0), (253, 253, 253), output=RGBOut.ROUND), (127, 127, 127))
        # 0.1, 0.3 and 0.5 are 0.5, 1.5 and 2.5 steps of 51
        self.assertEqual(RGB_to_WebSafe((0.1, 0.3, 0.5)), (51, 102, 153))
