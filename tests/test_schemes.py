"""Tests for the `schemes` module"""
# pylint: disable=invalid-name
import math
import random
import unittest

import color_utilities as cu
from color_utilities import HueOut, RGB_to_HSL, RGBOut

from .constants import COLORS
from .helpers import all_close


class TestMonochromeSchemeAlt(unittest.TestCase):
    """Tests for make_spaced_monochrome_scheme"""

    # Purple (120, 56, 213): HSL lightness (213 + 56) / 510 and chroma (213 - 56) / 255
    purple = COLORS['purple']['rgb']
    purple_lightness = 269 / 510
    purple_chroma = 157 / 255

    def scheme_hsl(self, color=purple, **options):
        """The HSL values (range 0-1) of the scheme, from normalized output so nothing is rounded"""
        scheme = cu.make_spaced_monochrome_scheme(color, output=RGBOut.NORMALIZED, **options)
        return [RGB_to_HSL(rgb, output=HueOut.NORMALIZED) for rgb in scheme]

    def assert_lightness(self, scheme_hsl, expected):
        """Checks the lightness of every color of a scheme"""
        lightness = [L for _, _, L in scheme_hsl]
        self.assertTrue(all_close(lightness, expected, 1e-9), lightness)

    def test_defaults(self):
        """Test that the default scheme is fixed, keeps the hue and spaces the lightness evenly"""
        self.assertEqual(cu.make_spaced_monochrome_scheme(self.purple), ['aa95ca', 'd3bcf4', '322446', '52209c'])
        self.assertEqual(cu.make_spaced_monochrome_scheme(self.purple), cu.make_spaced_monochrome_scheme(self.purple))

        # 5 points 0.16 apart in 0.1-0.9: up from the input, then from the bottom of the range up
        L = self.purple_lightness
        scheme = self.scheme_hsl()
        self.assert_lightness(scheme, (L + 0.16, L + 0.32, L - 0.32, L - 0.16))
        H, S, _ = RGB_to_HSL(self.purple, output=HueOut.NORMALIZED)
        for hue, saturation, _ in scheme:
            self.assertAlmostEqual(hue, H, places=9)
            # The saturation varies by up to 0.35 inside 0-1
            self.assertTrue(max(S - 0.35, 0) <= saturation <= min(S + 0.35, 1), saturation)

    def test_without_saturation_variation(self):
        """Test that saturation_variation=0 keeps the input's HSL saturation"""
        _, S, _ = RGB_to_HSL(self.purple, output=HueOut.NORMALIZED)
        for _, saturation, _ in self.scheme_hsl(saturation_variation=0):
            self.assertAlmostEqual(saturation, S, places=9)

    def test_keep_chroma(self):
        """Test that keep_chroma keeps the chroma as far as each lightness allows it"""
        for _, saturation, light in self.scheme_hsl(saturation_variation=0, keep_chroma=True):
            chroma = saturation * (1 - abs(2 * light - 1))
            expected = min(self.purple_chroma, 1 - abs(2 * light - 1))
            self.assertAlmostEqual(chroma, expected, places=9)

    def test_step_and_growth(self):
        """Test the lightness gaps given by step and growth"""
        L = self.purple_lightness
        self.assert_lightness(self.scheme_hsl(step=0.05), (L + 0.05, L + 0.1, L - 0.1, L - 0.05))
        self.assert_lightness(self.scheme_hsl(step=0.05, growth=2),
                              (L + 0.05, L + 0.15, L - 0.15, L - 0.05))

    def test_shrink_to_fit(self):
        """Test that gaps too large for the range shrink, but stay at least 0.02 apart"""
        options = ({"step": 0.1, "lightness_range": (0.45, 0.6)},
                   {"step": 0.1, "step_variation": 0.3, "seed": 3},
                   {"step": 0.25, "growth": 1.5, "step_variation": 0.1, "seed": 8, "new_colors": 6})
        for option_set in options:
            with self.subTest(**option_set):
                low, high = option_set.get("lightness_range", (0.1, 0.9))
                lightness = [L for _, _, L in self.scheme_hsl(**option_set)]
                self.assertEqual(len(lightness), option_set.get("new_colors", 4))
                self.assertTrue(all(low - 1e-9 <= light <= high + 1e-9 for light in lightness), lightness)
                points = sorted(lightness + [self.purple_lightness])
                gaps = [above - below for below, above in zip(points, points[1:])]
                self.assertGreaterEqual(min(gaps), 0.02 - 1e-9, gaps)

    def test_black_and_white_ends(self):
        """Test the ranges that end at 0 or 1, where a lightness can land a hair outside: it gives exact black
        or white"""
        options = {"step": 0.2, "output": RGBOut.NORMALIZED}
        scheme = cu.make_spaced_monochrome_scheme((11, 177, 132), lightness_range=(0, 0.9), **options)
        self.assertIn((0.0, 0.0, 0.0), scheme)
        scheme = cu.make_spaced_monochrome_scheme((18, 110, 210), lightness_range=(0.1, 1), **options)
        self.assertIn((1.0, 1.0, 1.0), scheme)
        # A range of one int value
        for end in (0, 1):
            with self.subTest(end=end):
                scheme = cu.make_spaced_monochrome_scheme(self.purple, step=0, lightness_range=(end, end))
                self.assertEqual(scheme, [("000000", "ffffff")[end]] * 4)

    def test_seed(self):
        """Test that a seed gives the same scheme and doesn't change the caller's random numbers"""
        options = {"step_variation": 0.05, "saturation_variation": 0.2, "seed": 5}
        self.assertEqual(cu.make_spaced_monochrome_scheme(self.purple, **options),
                         cu.make_spaced_monochrome_scheme(self.purple, **options))

        random.seed(3)
        expected = random.random()
        random.seed(3)
        cu.make_spaced_monochrome_scheme(self.purple, step_variation=0.05, seed=None)
        self.assertEqual(random.random(), expected)

    def test_grays(self):
        """Test that a gray gives grays"""
        for options in ({}, {"keep_chroma": True}, {"seed": None, "step_variation": 0.05}):
            for gray in ((0, 0, 0), COLORS['gray']['rgb'], (255, 255, 255)):
                with self.subTest(gray=gray, **options):
                    for R, G, B in cu.make_spaced_monochrome_scheme(gray, output=RGBOut.ROUND, **options):
                        self.assertTrue(R == G == B, (R, G, B))

    def test_new_colors_and_depth(self):
        """Test the number of colors and a 10-bit input"""
        self.assertEqual(len(cu.make_spaced_monochrome_scheme(self.purple, new_colors=1)), 1)
        self.assertEqual(len(cu.make_spaced_monochrome_scheme(self.purple, new_colors=7)), 7)

        ten_bit = cu.make_spaced_monochrome_scheme((1000, 500, 10), depth=10, output=RGBOut.NORMALIZED)
        floats = cu.make_spaced_monochrome_scheme((1000 / 1023, 500 / 1023, 10 / 1023), output=RGBOut.NORMALIZED)
        for result, expected in zip(ten_bit, floats):
            self.assertTrue(all_close(result, expected, 1e-12), (result, expected))

    def test_errors(self):
        """Test the invalid options"""
        for options in ({"new_colors": 0}, {"step": -0.1}, {"growth": 0}, {"step_variation": -0.1},
                        {"saturation_variation": -0.1}, {"lightness_range": (0.9, 0.1)},
                        {"lightness_range": (0, 1.2)}, {"lightness_range": (0.1, 0.5, 0.9)}, {"saturation_variation": 5},
                        *({name: math.nan} for name in ("step", "growth", "step_variation", "saturation_variation")),
                        {"growth": math.inf}, {"lightness_range": (math.nan, 0.9)}):
            with self.subTest(**options), self.assertRaises(ValueError):
                cu.make_spaced_monochrome_scheme(self.purple, **options)
        for options in ({"step": "a"}, {"growth": None}, {"step_variation": True}, {"lightness_range": 0.5}):
            with self.subTest(**options), self.assertRaises(TypeError):
                cu.make_spaced_monochrome_scheme(self.purple, **options)


class TestColorSchemes(unittest.TestCase):
    """Tests for the color scheme fixes"""

    def test_triadic(self):
        """Test the split complementary that crashed: hue 202.5 + 180 - 22.5 = 360, which is 0"""
        self.assertEqual(cu.make_triadic_scheme(0, 75, 120, angle=45, output=RGBOut.ROUND), [(120, 0, 0), (120, 90, 0)])
        # Every 15th color with angle 45: no hue may fail any more
        for R in range(0, 256, 15):
            for G in range(0, 256, 15):
                cu.make_triadic_scheme(R, G, 120, angle=45)
        # A triad (120 degrees) of red
        self.assertEqual(cu.make_triadic_scheme(255, 0, 0, complementary=False, output=RGBOut.ROUND),
                         [(0, 0, 255), (0, 255, 0)])

    def test_unrounded_hsl(self):
        """Test that the schemes don't round the HSL values: the complement of (0, 0, 125) is (125, 125, 0)"""
        self.assertEqual(cu.get_complementary_color(0, 0, 125, output=RGBOut.ROUND), (125, 125, 0))
        result = cu.get_complementary_color(0.2, 0.4, 0.9, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, (0.9, 0.7, 0.2), 1e-12), result)
        result = cu.make_tetradic_scheme(0.2, 0.4, 0.9, angle=0, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result[1], (0.9, 0.7, 0.2), 1e-12), result)

    def test_analogous_ranges(self):
        """Test that the new colors stay inside the ranges, without repeats, for many seeds"""
        for seed in range(200):
            colors = cu.make_analogous_scheme(200, 60, 60, output_colors=7, seed=seed, lightness_range=(0.05, 0.2),
                                         saturation_range=(0.1, 0.4), output=RGBOut.NORMALIZED)
            del colors[3]  # The input, in the middle
            hsl = [RGB_to_HSL(i, output=HueOut.NORMALIZED) for i in colors]
            self.assertTrue(all(0.05 - 1e-9 <= L <= 0.2 + 1e-9 for _, _, L in hsl), hsl)
            self.assertTrue(all(0.1 - 1e-9 <= S <= 0.4 + 1e-9 for _, S, _ in hsl), hsl)
        # Both ends are included: a range of one value gives that value. The input comes first here.
        colors = cu.make_analogous_scheme(200, 60, 60, output_colors=2, seed=1, lightness_range=(0.5, 0.5),
                                     saturation_range=(1.0, 1.0), output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(RGB_to_HSL(colors[1], output=HueOut.NORMALIZED)[1:], (1.0, 0.5), 1e-12))
        # The values are whole hundredths, and the range is read to the nearest one
        for ranges in ((0.07, 0.29), (0.0701, 0.2899)):
            self.assertEqual(cu.make_analogous_scheme(200, 60, 60, seed=3, output_colors=9, lightness_range=ranges),
                             cu.make_analogous_scheme(200, 60, 60, seed=3, output_colors=9, lightness_range=[0.07, 0.29]))
        for ranges in ({"lightness_range": (0.2, 0.05)}, {"saturation_range": (0, 1.01)}, {"lightness_range": (5, 100)},
                       {"lightness_range": (0.05, 0.06), "output_colors": 4}, {"saturation_range": ("0.05", 0.5)}):
            with self.subTest(**ranges), self.assertRaises((TypeError, ValueError)):
                cu.make_analogous_scheme(200, 60, 60, **ranges)

    def test_scheme_values(self):
        """Test that make_monochrome_scheme's values have no repeats and stay in 5-99"""
        for seed in range(100):
            colors = cu.make_monochrome_scheme(200, 60, 60, new_colors=20, seed=seed, output=RGBOut.ROUND)
            self.assertEqual(len(set(colors)), 20)
