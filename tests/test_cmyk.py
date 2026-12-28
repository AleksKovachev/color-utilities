"""Tests for the `cmyk` module"""
import unittest

from color_utilities import CMYK_to_RGB, RGB_to_CMYK, RGBOut, ScaleOut

from .helpers import all_close


class TestCMYKConverters(unittest.TestCase):
    """Tests for the RGB<->CMYK conversions"""

    def test_rgb_to_cmyk(self):
        """Test RGB->CMYK conversion"""
        self.assertEqual(RGB_to_CMYK('7838d5'), (44, 74, 0, 16))

        res = RGB_to_CMYK((151/255, 162/255,  90/255), output=ScaleOut.NORMALIZED)
        expected = (0.06790123456790118, 0.0, 0.4444444444444443, 0.3647058823529412)
        self.assertTrue(all_close(res, expected, 1e-9), res)

    def test_cmyk_to_rgb(self):
        """Test CMYK->RGB conversion"""
        self.assertEqual(CMYK_to_RGB(44, 74, 0, 16), (120, 56, 214))

        res = CMYK_to_RGB(7, 0, 44, 36, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(res, (0.5952, 0.64, 0.3584), 1e-9), res)

        self.assertEqual(CMYK_to_RGB(17, 31, 68, 12, output=RGBOut.HEX), "ba9b48")
        self.assertEqual(CMYK_to_RGB(32, 5, 52, 46, output=RGBOut.HEXP), "#5e8342")

        res = CMYK_to_RGB(0, 10, 20, 30, output=RGBOut.DIRECT)
        self.assertTrue(all_close(res, (178.5, 160.65, 142.8), 1e-9), res)
