"""Tests for the `research_models` module"""
# pylint: disable=invalid-name
import unittest

from color_utilities import HueOut, RGBOut
from color_utilities.research_models import IHLS_to_RGB, RGB_to_IHLS


class TestIHLS(unittest.TestCase):
    """Tests for the conversions between RGB and IHLS"""

    def test_rgb_to_ihls_and_back(self):
        """Test RGB<->IHLS against values calculated without the library, with 50 digits. The colors next to the \
            hues 0 and 180 differ from them by less than 1e-7 degrees."""
        for color, IHLS in (((1.0, 0.0, 0.0), (0.0, 0.2126, 1.0)),
                            ((1.0, 1.0, 0.0), (60.0, 0.9278, 1.0)),
                            ((0.0, 1.0, 1.0), (180.0, 0.7874, 1.0)),
                            ((0.0, 0.0, 1.0), (240.0, 0.0722, 1.0)),
                            ((0.8, 0.3, 0.45), (343.0039119428228, 0.41713, 0.5)),
                            ((1.0, 0.200000001, 0.2), (6.202450074106996e-08, 0.37008000071520003, 0.8)),
                            ((1.0, 0.2, 0.200000001), (359.9999999379755, 0.3700800000722, 0.8)),
                            ((0.2, 0.800000001, 0.8), (179.99999991730067, 0.6724400007152, 0.600000001)),
                            ((0.2, 0.8, 0.800000001), (180.00000008269933, 0.6724400000722001, 0.600000001))):
            with self.subTest(color=color):
                H, Y, S = RGB_to_IHLS(color, output=HueOut.DIRECT)
                for value, expected in zip((H, Y / 100, S / 100), IHLS):
                    self.assertAlmostEqual(value, expected, 12)
                H, Y, S = RGB_to_IHLS(color, output=HueOut.NORMALIZED)
                for value, expected in zip(IHLS_to_RGB(H, Y, S, output=RGBOut.NORMALIZED), color):
                    self.assertAlmostEqual(value, expected, 14)

    def test_ihls_gray(self):
        """Test that a gray has the hue 0 and comes back exactly, with the same R, G and B"""
        for value in (0.0, 0.1, 0.5, 0.7, 1.0):
            with self.subTest(value=value):
                self.assertEqual(RGB_to_IHLS(value, value, value, output=HueOut.NORMALIZED)[0], 0.0)
                self.assertEqual(IHLS_to_RGB(0.0, value, 0.0, output=RGBOut.NORMALIZED), (value,) * 3)
