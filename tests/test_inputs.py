"""Tests for the checks of the input values"""
# pylint: disable=invalid-name
import unittest

import numpy

import color_utilities as cu
from color_utilities import (CMYK_to_RGB_approx, Color, Hex_to_RGB, HSL_to_RGB, HSV_to_RGB, HueOut, IndependentSpace,
                             RGB_to_CMYK_approx, RGB_to_Hex, RGBOut, settings)
from color_utilities._internal.inputs import (check_color, check_depth, check_HSW, check_independent,
                                              check_Lab, check_RGBA, check_white, check_XYZ)
from color_utilities.colorimetry import Lab_to_XYZ
from color_utilities.research_models import HCL_to_RGB, RGB_to_HCL
from color_utilities.video import YCbCr_to_RGB

from .helpers import all_close


# TODO: Change "check_..." to "validate..." function names. Check how to use Pydantic for the checks


class TestInputChecks(unittest.TestCase):
    """Tests for the checks of the input values"""

    def test_ints_and_floats(self):
        """Test that ints (Python or numpy) are code values and floats (Python or numpy) are in range 0-1"""
        self.assertEqual(RGB_to_Hex(1, 1, 1), "#010101")
        self.assertEqual(RGB_to_Hex(1.0, 1.0, 1.0), "#ffffff")
        self.assertEqual(RGB_to_Hex(*numpy.array([10, 200, 30], dtype=numpy.uint8)), "#0ac81e")
        self.assertEqual(RGB_to_Hex(numpy.array([10, 200, 30])), "#0ac81e")
        self.assertEqual(RGB_to_Hex(numpy.float32(0.5), numpy.float32(0.25), numpy.float32(1.0)), "#8040ff")
        self.assertEqual(check_color(numpy.array([0.5, 0.25, 1.0]), normalized=True), (0.5, 0.25, 1.0))
        # The results are Python numbers
        self.assertTrue(all(type(i) is int for i in check_color(tuple(numpy.array([1, 2, 3], dtype=numpy.int64)))))

    def test_check_color_errors(self):
        """Test the colors check_color rejects"""
        for color in ((255, 0, 128.0), (True, False, True), (1, 2), (1, 2, 3, 4), (0.5, float("nan"), 0.5),
                      (0.5, float("inf"), 0.5), (256, 0, 0), (1.5, 0.0, 0.0), ("ff", 0, 0), 12, None,
                      numpy.zeros((3, 3))):
            with self.subTest(color=color), self.assertRaises((TypeError, ValueError)):
                check_color(color)

    def test_hex_digits(self):
        """Test that only the 22 characters of hex numbers pass, not everything that int() takes: signs, underscores, \
            spaces and the digits of other scripts"""
        self.assertEqual(check_color("#dEcAdE"), (222, 202, 222))
        for color in ("+1+2+3", "-1-2-3", "1_1_1_", "f f f ", "\u0661\u0662\u0663\u0661\u0662\u0663", "0x1122", "zzzzzz"):
            with self.subTest(color=color):
                for call in (check_color, check_RGBA, Color):
                    with self.assertRaises(ValueError):
                        call(color)
        # The digits of the alpha too
        for color in ("ff8040+1", "ff80401_"):
            for call in (check_RGBA, Color):
                with self.subTest(color=color, call=call.__name__), self.assertRaises(ValueError):
                    call(color)

    def test_limits(self):
        """Test that limits sets the allowed range, and None turns the check off. Nothing is rounded."""
        self.assertEqual(check_color((1.5, -0.2, 0.5), limits=None, normalized=True), (1.5, -0.2, 0.5))
        self.assertEqual(check_color((300, 0, 0), limits=None, normalized=None), (300, 0, 0))
        self.assertEqual(check_color((0.5, 0.25, 1.0)), (127.5, 63.75, 255.0))
        self.assertEqual(check_color((-0.5, 0.0, 7.5), limits=(-0.5, 7.5), normalized=True), (-0.5, 0.0, 7.5))
        with self.assertRaises(ValueError):
            check_color((-0.6, 0.0, 0.0), limits=(-0.5, 7.5))

    def test_check_depth(self):
        """Test the bit depth check"""
        self.assertEqual(check_depth(10.0), 10)
        self.assertIs(type(check_depth(numpy.int64(12))), int)
        self.assertEqual(check_depth(32), 32)
        self.assertEqual(check_depth(12, allowed=(10, 12)), 12)
        for depth in (True, 0, -1, 8.5, float("inf"), "8"):
            with self.subTest(depth=depth), self.assertRaises((TypeError, ValueError)):
                check_depth(depth)
        with self.assertRaises(ValueError):
            check_depth(8, allowed=(10, 12))
        for function in (Hex_to_RGB, RGB_to_Hex):
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function("ffffff", depth=8.5)

    def test_check_lab(self):
        """Test the L*a*b* check: L* 0 or more (above 100 for colors brighter than the white, below 0 for
        imaginary colors unless they're off), a* and b* any finite number, ints and floats mixed"""
        self.assertEqual(check_Lab((50, 10.5, -3)), (50.0, 10.5, -3.0))
        self.assertEqual(check_Lab((101, 0, 0)), (101.0, 0.0, 0.0))
        self.assertEqual(check_Lab((-1, 0, 0)), (-1.0, 0.0, 0.0))
        self.assertEqual(Lab_to_XYZ((50, 10.5, -3)), Lab_to_XYZ(50.0, 10.5, -3.0))
        for lab in ((50, 10), (50, 10, 10, 99), (50, float("nan"), 0), (True, 0, 0)):
            with self.subTest(lab=lab), self.assertRaises((TypeError, ValueError)):
                Lab_to_XYZ(lab)
        with settings(allow_imaginary_colors=False), self.assertRaises(ValueError):
            Lab_to_XYZ(-1, 0, 0)

    def test_check_independent(self):
        """Test the check of every IndependentSpace: the scales, the chroma and the imaginary colors"""
        self.assertEqual(check_independent((20, 30, 40), IndependentSpace.XYZ), (0.2, 0.3, 0.4))
        self.assertEqual(check_independent((0.2, 0.3, 0.4), IndependentSpace.XYZ, big_float=False), (0.2, 0.3, 0.4))
        self.assertEqual(check_independent((50.0, 0.3, 0.4), IndependentSpace.YXY), (0.5, 0.3, 0.4))
        for space in IndependentSpace:
            with self.subTest(space=space):
                for values in ((1, 2), (0.5, float("nan"), 0.5), ("a", 1, 1)):
                    with self.assertRaises((TypeError, ValueError)):
                        check_independent(values, space)
                # The first value of all of them is below 0 only for imaginary colors
                self.assertLess(check_independent((-0.5, 0.3, 0.3), space)[0], 0)
                with settings(allow_imaginary_colors=False), self.assertRaises(ValueError):
                    check_independent((-0.5, 0.3, 0.3), space)
        for space in (IndependentSpace.LCHAB, IndependentSpace.LCHUV, IndependentSpace.OKLCH):
            with self.subTest(space=space), self.assertRaises(ValueError):
                check_independent((0.5, -0.1, 30), space)

    def test_check_white(self):
        """Test that a white is scaled to Y = 1 or keeps its scale, and that it's 3 finite numbers above 0"""
        for white in ((96, 100, 108), [0.96, 1.0, 1.08], numpy.array([1.92, 2.0, 2.16])):
            with self.subTest(white=white):
                self.assertTrue(all_close(check_white(white), (0.96, 1.0, 1.08), 1e-12))
                self.assertEqual(check_white(white, normalize=False), tuple(white))
        for white in ((1, 2), (1, 0, 1), (-1, 1, 1), (1, float("nan"), 1), (1, True, 1), "white"):
            with self.subTest(white=white), self.assertRaises((TypeError, ValueError)):
                check_white(white)
        # Scaled to Y = 1, these whites have an X of infinity and of 0
        for white in ((1e308, 1e-308, 1.0), (1e-308, 1e308, 1.0)):
            self.assertEqual(check_white(white, normalize=False), white)
            with self.subTest(white=white), self.assertRaises(ValueError):
                check_white(white, normalize=True)

    def test_other_checks(self):
        """Test that the other checks reject bools, NaN and wrong counts too"""
        for call in (lambda: check_XYZ((True, 50, 50)), lambda: check_XYZ((50.0, float("nan"), 50.0)),
                     lambda: HSL_to_RGB(0, True, 50), lambda: CMYK_to_RGB_approx(0, 0, 0),
                     lambda: CMYK_to_RGB_approx(0, 0, 0, True),
                     lambda: RGB_to_CMYK_approx(0.5, 0.5, float("nan")), lambda: YCbCr_to_RGB(16, 128, True),
                     lambda: cu.composite_colors((0, 0, 0, True), (1, 1, 1))):
            with self.subTest(), self.assertRaises((TypeError, ValueError)):
                call()

    def test_counts_and_angles(self):
        """Test the gradient steps, the scheme angles and the HCL options, at their limits and outside them"""
        black, white = (0, 0, 0), (255, 255, 255)
        self.assertEqual(cu.get_gradient(black, white, steps=1), ["000000", "808080", "ffffff"])
        for steps, error in ((0, ValueError), (-1, ValueError), (2.0, TypeError), (True, TypeError), ("4", TypeError)):
            with self.subTest(steps=steps), self.assertRaises(error):
                cu.get_gradient(black, white, steps=steps)
        # The functions with their count's name and the highest count below their limit
        for function, keyword, too_few in ((cu.make_monochrome_scheme, "new_colors", -1),
                                           (cu.make_spaced_monochrome_scheme, "new_colors", 0),
                                           (cu.make_analogous_scheme, "output_colors", 0)):
            for count, error in ((2.5, TypeError), ("3", TypeError), (too_few, ValueError)):
                with self.subTest(function=function.__name__, count=count), self.assertRaises(error):
                    function(255, 0, 0, **{keyword: count})
        self.assertEqual(len(cu.make_monochrome_scheme(255, 0, 0, new_colors=numpy.int64(3))), 3)
        self.assertEqual(len(cu.make_triadic_scheme(255, 0, 0, angle=0)), 2)
        self.assertEqual(len(cu.make_tetradic_scheme(255, 0, 0, angle=-90.0)), 3)
        for function, angle in ((cu.make_triadic_scheme, 121), (cu.make_triadic_scheme, -1), (cu.make_triadic_scheme, float("nan")),
                                (cu.make_tetradic_scheme, 90.5), (cu.make_tetradic_scheme, -91), (cu.make_tetradic_scheme, "30")):
            with self.subTest(function=function.__name__, angle=angle), self.assertRaises((TypeError, ValueError)):
                function(255, 0, 0, angle=angle)
        # gamma 0 gives Q = 1: C is (|R - G| + |G - B| + |B - R|) / 3 and L is Max / 2
        H = RGB_to_HCL(200, 100, 50, output=HueOut.DIRECT)[0]
        self.assertEqual(RGB_to_HCL(200, 100, 50, gamma=0, output=HueOut.DIRECT), (H, 100.0, 100.0))
        self.assertTrue(all_close(HCL_to_RGB(H, 100.0, 100.0, gamma=0, output=RGBOut.DIRECT), (200, 100, 50), 1e-9))
        for function, color in ((RGB_to_HCL, (200, 100, 50)), (HCL_to_RGB, (20, 100, 100))):
            for kwargs in ({"gamma": -1}, {"Y0": 0}, {"Y0": -100}, {"gamma": True}, {"Y0": float("inf")}):
                with self.subTest(function=function.__name__, **kwargs), self.assertRaises((TypeError, ValueError)):
                    function(*color, **kwargs)
        # Only floats limit gamma / Y0: a white's L overflows from about 703 with 8 bits. Min 0 gives Q = 1.
        self.assertEqual(RGB_to_HCL(255, 128, 0, gamma=1e6, output=HueOut.DIRECT)[1:], (170.0, 127.5))
        self.assertEqual(HCL_to_RGB(0, 0, 100, gamma=70000), (0, 0, 0))
        for function, color, gamma in ((RGB_to_HCL, (255, 255, 255), 70500), (RGB_to_HCL, (255, 255, 255), 1e6),
                                       (HCL_to_RGB, (0, 0, 100), 70900), (HCL_to_RGB, (0, 0, 100), 71000)):
            with self.subTest(function=function.__name__, gamma=gamma), self.assertRaises(ValueError):
                function(*color, gamma=gamma)

    def test_hue_wrap(self):
        """Test that a hue of any angle wraps to 0-360 (0-1 as a float), as CSS Color 4, 4.3 does"""
        self.assertEqual(check_HSW((360, 50, 50)), (0, 50, 50))
        self.assertEqual(check_HSW((400, 50, 50)), (40, 50, 50))
        self.assertEqual(check_HSW((-30, 50, 50)), (330, 50, 50))
        self.assertEqual(check_HSW((720, 0.5, 0.5), output=HueOut.HALF_NORMALIZED), (0, 0.5, 0.5))
        self.assertEqual(check_HSW((1.25, 0.5, 0.5), output=HueOut.NORMALIZED), (0.25, 0.5, 0.5))
        self.assertEqual(HSL_to_RGB(360, 100, 50), HSL_to_RGB(0, 100, 50))
        self.assertEqual(HSV_to_RGB(-120, 100, 100), (0, 0, 255))
        self.assertEqual(HCL_to_RGB(480, 50, 128), HCL_to_RGB(120, 50, 128))
        with self.assertRaises(ValueError):
            check_HSW((0, 101, 50))
