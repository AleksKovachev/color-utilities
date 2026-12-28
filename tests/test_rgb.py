"""Tests for the `rgb` module"""
import unittest

from color_utilities import convert_range, Hex_to_RGB, RGB_to_Hex, RGB_to_WebSafe, RGBOut

from .constants import COLORS
from .helpers import all_close


class TestRGB(unittest.TestCase):
    """Tests for the hex and web-safe conversions and convert_range"""

    def test_rgb_to_web_safe(self):
        """Test RGB->Web Safe"""
        self.assertEqual(RGB_to_WebSafe(COLORS['blue']['hex']), (102, 102, 204))
        self.assertEqual(RGB_to_WebSafe(COLORS['purple']['hexp'], output=RGBOut.HEX), "6633cc")
        self.assertEqual(RGB_to_WebSafe(COLORS['gray']['hex'], output=RGBOut.HEXP), "#333333")
        self.assertEqual(RGB_to_WebSafe(COLORS['yellow']['rgb'], output=RGBOut.NORMALIZED), (0.6, 0.6, 0.4))
        self.assertEqual(RGB_to_WebSafe(COLORS['tan']['normal'], output=RGBOut.ROUND), (255, 204, 153))
        self.assertEqual(RGB_to_WebSafe(*COLORS['cobalt']['rgb'], output=RGBOut.DIRECT), (0, 51, 204))

    def test_hex_to_rgb_and_back(self):
        """Test RGB<->HEX conversion"""
        for color, vals in COLORS.items():
            depth = 10 if color == "red" else 8

            # HEX -> RGB
            self.assertEqual(Hex_to_RGB(vals['hex'], depth=depth), tuple(vals['rgb']))
            res = Hex_to_RGB(vals['hex'], depth=depth, output=RGBOut.NORMALIZED)
            self.assertTrue(all_close(res, [i / (2 ** depth - 1) for i in vals['rgb']], 1e-12), res)

            # RGB -> HEX
            self.assertEqual(RGB_to_Hex(vals['rgb'], depth=depth), vals['hexp'])
            self.assertEqual(RGB_to_Hex(*vals['rgb'], depth=depth, pound=True), vals['hexp'])
            self.assertEqual(RGB_to_Hex(vals['hex'], depth=depth, pound=False), vals['hex'])
            self.assertEqual(RGB_to_Hex(vals['normal'], depth=depth, pound=False), vals['hex'])

    def test_convert_range(self):
        """Test that the ranges are mapped in the order given"""
        self.assertEqual(convert_range(10000, (-16000, 16000), (0, 100)), 81.25)
        self.assertEqual(convert_range(25, (0, 100), (100, 0)), 75.0)
        self.assertEqual(convert_range(25, (100, 0), (0, 1)), 0.75)
        with self.assertRaises(ValueError):
            convert_range(25, (5, 5), (0, 1))
