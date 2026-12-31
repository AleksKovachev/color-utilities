"""Tests for the `cmyk` module"""
import unittest

from color_utilities import CMYK_to_RGB_approx, CMYKFormula, RGB_to_CMYK_approx, RGBOut, ScaleOut

from .helpers import all_close


class TestCMYKConverters(unittest.TestCase):
    """Tests for the RGB<->CMYK conversions"""

    def test_rgb_to_cmyk(self):
        """Test RGB->CMYK conversion"""
        self.assertEqual(RGB_to_CMYK_approx('7838d5'), (44, 74, 0, 16))

        res = RGB_to_CMYK_approx((151/255, 162/255,  90/255), output=ScaleOut.NORMALIZED)
        expected = (0.06790123456790118, 0.0, 0.4444444444444443, 0.3647058823529412)
        self.assertTrue(all_close(res, expected, 1e-9), res)

    def test_cmyk_to_rgb(self):
        """Test CMYK->RGB conversion"""
        self.assertEqual(CMYK_to_RGB_approx(44, 74, 0, 16), (120, 56, 214))

        res = CMYK_to_RGB_approx(7, 0, 44, 36, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(res, (0.5952, 0.64, 0.3584), 1e-9), res)

        self.assertEqual(CMYK_to_RGB_approx(17, 31, 68, 12, output=RGBOut.HEX), "ba9b48")
        self.assertEqual(CMYK_to_RGB_approx(32, 5, 52, 46, output=RGBOut.HEXP), "#5e8342")

        # The depth of the output, which gives the 10-bit values back
        self.assertEqual(CMYK_to_RGB_approx(0, 0, 0, 0, depth=10), (1023, 1023, 1023))
        color = RGB_to_CMYK_approx((1000, 517, 3), depth=10, output=ScaleOut.NORMALIZED)
        self.assertEqual(CMYK_to_RGB_approx(color, depth=10), (1000, 517, 3))

        res = CMYK_to_RGB_approx(0, 10, 20, 30, output=RGBOut.DIRECT)
        self.assertTrue(all_close(res, (178.5, 160.65, 142.8), 1e-9), res)

    def test_postscript_formula(self):
        """Test the POSTSCRIPT formula both ways: C, M and Y are what K leaves, and C + K above 1 gives 0"""
        res = RGB_to_CMYK_approx((0.2, 0.5, 0.4), formula=CMYKFormula.POSTSCRIPT, output=ScaleOut.NORMALIZED)
        self.assertTrue(all_close(res, (0.3, 0.0, 0.1, 0.5), 1e-12), res)

        res = CMYK_to_RGB_approx(0.3, 0.0, 0.1, 0.5, formula=CMYKFormula.POSTSCRIPT, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(res, (0.2, 0.5, 0.4), 1e-12), res)
        self.assertEqual(CMYK_to_RGB_approx(80, 0, 0, 50, formula=CMYKFormula.POSTSCRIPT), (0, 128, 128))

    def test_black_and_white(self):
        """Test that black is all key and white has no ink, in both formulas"""
        for formula in CMYKFormula:
            with self.subTest(formula=formula):
                self.assertEqual(RGB_to_CMYK_approx(0, 0, 0, formula=formula), (0, 0, 0, 100))
                self.assertEqual(RGB_to_CMYK_approx(255, 255, 255, formula=formula), (0, 0, 0, 0))

    def test_formula_errors(self):
        """Test that the formula has to be a CMYKFormula member"""
        for formula in (0, "MULTIPLICATIVE", None):
            with self.subTest(formula=formula), self.assertRaises(TypeError):
                RGB_to_CMYK_approx(120, 56, 213, formula=formula)
            with self.subTest(formula=formula), self.assertRaises(TypeError):
                CMYK_to_RGB_approx(44, 74, 0, 16, formula=formula)
