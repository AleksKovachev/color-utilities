"""Tests for the `video.ycbcr` module"""
# pylint: disable=invalid-name
import itertools
import math
import random
import unittest
from fractions import Fraction

from color_utilities import RGBOut, ScaleOut, YCbCrStandard
from color_utilities.data.constants import YCBCR_WEIGHTS
from color_utilities.video import RGB_to_YCbCr, YCbCr_to_RGB

from .helpers import all_close


def reference_ycbcr_codes(RGB: tuple, standard: YCbCrStandard, depth: int, target_depth: int, legal: bool) -> tuple:
    """Y'CbCr codes of int R, G, B, computed with exact fractions from ITU-T H.273's formulas"""
    Kr, Kg, Kb = (Fraction(repr(k)) for k in YCBCR_WEIGHTS[standard])
    R, G, B = (Fraction(i, (2 ** depth) - 1) for i in RGB)
    Y = Kr * R + Kg * G + Kb * B
    Cb, Cr = (B - Y) / (2 * (1 - Kb)), (R - Y) / (2 * (1 - Kr))
    target_max_value = (2 ** target_depth) - 1
    if legal:
        scale = Fraction(2) ** (target_depth - 8)
        codes = ((219 * Y + 16) * scale, (224 * Cb + 128) * scale, (224 * Cr + 128) * scale)
    else:
        mid = 2 ** (target_depth - 1)
        codes = (target_max_value * Y, target_max_value * Cb + mid, target_max_value * Cr + mid)
    # Round halves up, then clip to the code range
    return tuple(min(max(math.floor(code + Fraction(1, 2)), 0), target_max_value) for code in codes)


class TestYCbCr(unittest.TestCase):
    """Tests for the R'G'B' <-> Y'CbCr conversions"""

    def test_reference_codes(self):
        """Test colour-science's examples: JPEG's codes of (102, 0, 51), 10-bit SDI white and 10-bit gray"""
        self.assertEqual(RGB_to_YCbCr(102, 0, 51, standard=YCbCrStandard.BT_601, legal=False), (36, 136, 175))
        self.assertEqual(RGB_to_YCbCr(1.0, 1.0, 1.0, standard=YCbCrStandard.BT_709, depth=10), (940, 512, 512))
        result = YCbCr_to_RGB(502, 512, 512, standard=YCbCrStandard.BT_709, depth=10, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, (0.5, 0.5, 0.5), 1e-12), result)

    def test_grays(self):
        """Test that a gray gets exactly its own value as luma and no color difference, and comes back exactly"""
        for standard in YCbCrStandard:
            for gray in (i / 255 for i in range(256)):
                with self.subTest(standard=standard, gray=gray):
                    signals = RGB_to_YCbCr(gray, gray, gray, standard=standard, output=ScaleOut.NORMALIZED)
                    self.assertEqual(signals, (gray, 0.0, 0.0))
                    self.assertEqual(YCbCr_to_RGB(signals, standard=standard, output=RGBOut.NORMALIZED), (gray,) * 3)

    def test_ranges(self):
        """Test that rounding errors don't put the signals outside their ranges, with values on and next to the \
            ends of the RGB range"""
        values = (0.0, 5e-324, 1e-17, 1e-16, 0.5, 1 - 2 ** -52, 1 - 2 ** -53, 1.0)
        for standard in YCbCrStandard:
            for RGB in itertools.product(values, repeat=3):
                with self.subTest(standard=standard, RGB=RGB):
                    Y, Cb, Cr = RGB_to_YCbCr(RGB, standard=standard, output=ScaleOut.NORMALIZED)
                    self.assertTrue(0 <= Y <= 1 and -0.5 <= Cb <= 0.5 and -0.5 <= Cr <= 0.5, (Y, Cb, Cr))

    def test_standard_errors(self):
        """Test that the standard has to be a YCbCrStandard member, for int and for float values"""
        for standard in ("ITU-R BT.601", 1, None):
            for function, color in ((RGB_to_YCbCr, (120, 56, 213)), (RGB_to_YCbCr, (0.5, 0.2, 0.8)),
                                    (YCbCr_to_RGB, (60, 180, 140)), (YCbCr_to_RGB, (0.5, 0.2, -0.1))):
                with self.subTest(standard=standard, function=function.__name__, color=color):
                    with self.assertRaises(TypeError):
                        function(color, standard=standard)

    def test_target_depth(self):
        """Test white, black and gray from one bit depth to another, both ways"""
        self.assertEqual(RGB_to_YCbCr(255, 255, 255, target_depth=10), (940, 512, 512))
        self.assertEqual(RGB_to_YCbCr(0, 0, 0, target_depth=10), (64, 512, 512))
        self.assertEqual(RGB_to_YCbCr(255, 255, 255, target_depth=10, legal=False), (1023, 512, 512))
        self.assertEqual(RGB_to_YCbCr(1023, 1023, 1023, depth=10, target_depth=8), (235, 128, 128))
        self.assertEqual(RGB_to_YCbCr("ffffff", target_depth=12), (3760, 2048, 2048))
        self.assertEqual(YCbCr_to_RGB(940, 512, 512, depth=10, target_depth=8), (255, 255, 255))
        self.assertEqual(YCbCr_to_RGB(64, 512, 512, depth=10, target_depth=8), (0, 0, 0))
        self.assertEqual(YCbCr_to_RGB(502, 512, 512, depth=10, target_depth=8), (128, 128, 128))
        self.assertEqual(YCbCr_to_RGB(502, 512, 512, depth=10, target_depth=8, output=RGBOut.HEX), "808080")
        # None uses depth
        self.assertEqual(RGB_to_YCbCr(120, 56, 213, target_depth=None), RGB_to_YCbCr(120, 56, 213))
        self.assertEqual(YCbCr_to_RGB(60, 180, 140, target_depth=None), YCbCr_to_RGB(60, 180, 140))

    def test_target_depth_exact(self):
        """Test the integer codes of int R, G, B against exact fractions, for input and output depths that
        differ, and the float path against the same codes"""
        rng = random.Random(38)
        for depth, target_depth in ((8, 10), (10, 8), (8, 12), (12, 8), (8, 6), (10, 10)):
            max_value = (2 ** depth) - 1
            for standard in (YCbCrStandard.BT_601, YCbCrStandard.BT_709, YCbCrStandard.BT_2020):
                for legal in (True, False):
                    with self.subTest(depth=depth, target_depth=target_depth, standard=standard, legal=legal):
                        for _ in range(200):
                            RGB = tuple(rng.randint(0, max_value) for _ in range(3))
                            expected = reference_ycbcr_codes(RGB, standard, depth, target_depth, legal)
                            result = RGB_to_YCbCr(RGB, standard=standard, depth=depth, target_depth=target_depth,
                                                  legal=legal)
                            self.assertEqual(result, expected, RGB)
                            # Floats can land on the other side of an x.5 tie, so they may differ by 1
                            floats = RGB_to_YCbCr(tuple(i / max_value for i in RGB), standard=standard,
                                                  depth=depth, target_depth=target_depth, legal=legal)
                            self.assertTrue(all(abs(i - j) <= 1 for i, j in zip(floats, expected)), RGB)

    def test_target_depth_round_trip(self):
        """Test that 8-bit R'G'B' comes back from 10-bit legal range codes unchanged"""
        rng = random.Random(10)
        for standard in (YCbCrStandard.BT_601, YCbCrStandard.BT_709, YCbCrStandard.BT_2020):
            with self.subTest(standard=standard):
                for _ in range(500):
                    RGB = tuple(rng.randint(0, 255) for _ in range(3))
                    codes = RGB_to_YCbCr(RGB, standard=standard, target_depth=10)
                    self.assertEqual(YCbCr_to_RGB(codes, standard=standard, depth=10, target_depth=8), RGB)

    def test_target_depth_errors(self):
        """Test that target_depth takes only a whole number of 1 or more, or None"""
        for target_depth, error in ((0, ValueError), (2.5, ValueError), (True, TypeError), ("10", TypeError)):
            with self.subTest(target_depth=target_depth), self.assertRaises(error):
                RGB_to_YCbCr(120, 56, 213, target_depth=target_depth)
            with self.subTest(target_depth=target_depth), self.assertRaises(error):
                YCbCr_to_RGB(60, 180, 140, target_depth=target_depth)
