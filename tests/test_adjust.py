"""Tests for the `adjust` module"""
# pylint: disable=invalid-name
import math
import unittest

import color_utilities as cu
from color_utilities import BrightnessChange, ColorModel, HueOut, RGB_to_HSV, RGBOut

from .constants import COLORS
from .helpers import all_close

# The color models that saturate, the color schemes, ... work in
MODES = (ColorModel.RGB, ColorModel.HSL, ColorModel.HSV, ColorModel.HSP, ColorModel.HSI)

class TestColorChanges(unittest.TestCase):
    """Tests for halve_color, change_color_brightness, saturate and desaturate"""

    R, N = RGBOut.ROUND, RGBOut.NORMALIZED
    color = (200, 100, 50)  # HSV (20, 75%, 78.4%)

    def test_half_color(self):
        """Test that darken halves R, G and B and brighten multiplies them by 1.5, up to the max"""
        self.assertEqual(cu.halve_color(*self.color, output=self.R), (100, 50, 25))
        self.assertEqual(cu.halve_color(*self.color), "643219")
        self.assertEqual(cu.halve_color(*self.color, operation=BrightnessChange.BRIGHTEN, output=self.R),
                         (255, 150, 75))
        self.assertEqual(cu.halve_color(1000, 500, 0, depth=10, output=self.R), (500, 250, 0))
        with self.assertRaises(TypeError):
            cu.halve_color(*self.color, operation="darken")

    def test_color_change_rgb(self):
        """Test that RGB mode adds or subtracts `value` code values, stopping at 0 and the max"""
        self.assertEqual(cu.change_color_brightness(100, 100, 100, output=self.R), (95, 95, 95))
        self.assertEqual(cu.change_color_brightness(3, 200, 100, value=10, output=self.R), (0, 190, 90))
        self.assertEqual(cu.change_color_brightness(253, 10, 0, operation=BrightnessChange.BRIGHTEN, output=self.R),
                         (255, 15, 5))
        self.assertEqual(cu.change_color_brightness(1000, 0, 0, depth=10, operation=BrightnessChange.BRIGHTEN,
                                         output=self.R), (1005, 5, 5))

    def test_color_change_hsl(self):
        """Test that HSL mode changes the lightness: red at L 60% is (255, 51, 51), at 40% (204, 0, 0)"""
        brighter = cu.change_color_brightness(255, 0, 0, value=10, operation=BrightnessChange.BRIGHTEN, mode=ColorModel.HSL,
                                   output=self.R)
        self.assertEqual(brighter, (255, 51, 51))
        self.assertEqual(cu.change_color_brightness(255, 0, 0, value=10, mode=ColorModel.HSL, output=self.R), (204, 0, 0))

    def test_color_change_brightness_models(self):
        """Test that HSV, HSP and HSI lower V, P or I by 10 percent and keep the hue and the saturation,
        and that brightening stops when the largest of R, G and B reaches the max"""
        H, S, _ = RGB_to_HSV(*self.color, output=HueOut.NORMALIZED)
        brightness = {
            ColorModel.HSV: max,
            ColorModel.HSP: lambda c: math.sqrt(0.299 * c[0] ** 2 + 0.587 * c[1] ** 2 + 0.114 * c[2] ** 2),
            ColorModel.HSI: lambda c: sum(c) / 3,
        }
        before = tuple(i / 255 for i in self.color)
        for mode, get_brightness in brightness.items():
            with self.subTest(mode=mode):
                result = cu.change_color_brightness(*self.color, value=10, mode=mode, output=self.N)
                self.assertAlmostEqual(get_brightness(result), get_brightness(before) - 0.1, places=12)
                self.assertTrue(all_close(RGB_to_HSV(result, output=HueOut.NORMALIZED)[:2], (H, S), 1e-12))
                result = cu.change_color_brightness(*self.color, value=50, operation=BrightnessChange.BRIGHTEN, mode=mode,
                                         output=self.N)
                self.assertTrue(all_close(result, (1.0, 0.5, 0.25), 1e-12), result)

    def test_color_change_errors(self):
        """Test the operation and mode that aren't members of their enums, and the values that aren't
        numbers of 0 or more"""
        with self.assertRaises(TypeError):
            cu.change_color_brightness(*self.color, operation="darken")
        with self.assertRaises(TypeError):
            cu.change_color_brightness(*self.color, mode="hsl")
        for value, error in ((-1, ValueError), (float("nan"), ValueError), ("5", TypeError), (True, TypeError)):
            with self.subTest(value=value), self.assertRaises(error):
                cu.change_color_brightness(*self.color, value=value)
        result = cu.change_color_brightness(*self.color, value=2.5, output=RGBOut.DIRECT)
        self.assertTrue(all_close(result, tuple(i - 2.5 for i in self.color), 1e-9), result)

    def test_saturate(self):
        """Test that the hue models add `value` percent to the saturation and keep the brightness, up to the
        most saturation the color can have, and that a gray stays gray"""
        self.assertEqual(cu.saturate(200, 100, 100, value=10, output=self.R), (200, 80, 80))  # HSV S 50% -> 60%
        self.assertEqual(cu.saturate(200, 100, 100, value=100, output=self.R), (200, 0, 0))
        # HSL S 47.6% -> 57.6% at L 58.8%: 0.588 +- 0.576 * (1 - |2L - 1|) / 2 is 210.5 and 89.5
        self.assertEqual(cu.saturate(200, 100, 100, value=10, mode=ColorModel.HSL, output=self.R), (211, 90, 90))
        self.assertEqual(cu.saturate(128, 128, 128, value=50, output=self.R), (128, 128, 128))
        self.assertEqual(cu.saturate(200, 100, 100, value=0, output=self.R), (200, 100, 100))
        # Both return hex by default
        self.assertEqual(cu.saturate(200, 100, 100, value=10), "c85050")
        with self.assertRaises(TypeError):
            cu.saturate(*self.color, mode="hsv")

    def test_unsupported_modes(self):
        """Test that the functions that work in a color model refuse the ones that only convert takes"""
        for function in (cu.change_color_brightness, cu.saturate, cu.desaturate, cu.make_monochrome_scheme,
                         cu.make_analogous_scheme):
            for mode in set(ColorModel) - set(MODES):
                with self.subTest(function=function.__name__, mode=mode), self.assertRaisesRegex(ValueError, mode.name):
                    function(*self.color, mode=mode)

    def test_saturate_negative(self):
        """Test that a negative value does the opposite, and the limits of `value`"""
        for mode in MODES:
            with self.subTest(mode=mode):
                self.assertEqual(cu.saturate(*self.color, value=-30, mode=mode),
                                 cu.desaturate(*self.color, value=30, mode=mode))
                self.assertEqual(cu.desaturate(*self.color, value=-30, mode=mode),
                                 cu.saturate(*self.color, value=30, mode=mode))
        self.assertEqual(cu.saturate(200, 100, 100, value=-100, output=self.R), (200, 200, 200))
        for function, value, error in ((cu.saturate, -100.5, ValueError), (cu.desaturate, 101, ValueError),
                                       (cu.saturate, "5", TypeError), (cu.desaturate, True, TypeError)):
            with self.subTest(function=function.__name__, value=value), self.assertRaises(error):
                function(*self.color, value=value)

    def test_saturate_rgb(self):
        """Test the RGB mode against the saturate() matrix of Filter Effects, 13.1.1, for an amount of 1.2:
        R' = (0.213 + 0.787 s) R + (0.715 - 0.715 s) G + (0.072 - 0.072 s) B, and the same for G and B"""
        result = cu.saturate(0.6, 0.4, 0.3, value=20, mode=ColorModel.RGB, output=self.N)
        self.assertTrue(all_close(result, (0.63292, 0.39292, 0.27292), 1e-12), result)
        # Desaturating fully gives the gray of the filter's luminance, 0.213 R + 0.715 G + 0.072 B
        result = cu.desaturate(0.6, 0.4, 0.3, value=100, mode=ColorModel.RGB, output=self.N)
        self.assertTrue(all_close(result, (0.4354,) * 3, 1e-12), result)

    def test_desaturate(self):
        """Test desaturating a color with every input type"""
        for i in ("hex", "hexp", "rgb", "normal"):
            with self.subTest(input_type=i):
                self.assertEqual(cu.desaturate(COLORS['yellow'][i]), "98a262")
