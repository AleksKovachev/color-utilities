"""Tests for the `cmyk` module"""
# pylint: disable=invalid-name
import unittest
from pathlib import Path

from color_utilities import (CMYK_to_RGB, CMYK_to_RGB_approx, CMYKFormula, Color, ColorModel, ColorSpace, convert,
                             Gamut, GamutMapping, get_DeltaE2000, ICCRenderingIntent, IndependentSpace, Lab_to_RGB, RGB_to_CMYK,
                             RGB_to_CMYK_approx, RGB_to_Lab, RGBOut, ScaleOut)
from color_utilities._internal.icc_profiles import get_ICC_profile
from color_utilities.colorimetry import CMYK_to_Lab, Lab_to_CMYK, map_into_gamut, RGB_to_RGB, simulate_print
from color_utilities.data.constants import DEFAULT_CMYK_PROFILE

from .helpers import all_close
from .icc_profiles import make_link_profile, make_lut, make_press_profile, make_profile, make_spot_profile, print_inks

PRESS = make_press_profile()


class TestCMYKProfiles(unittest.TestCase):
    """Tests for the conversions between RGB and CMYK with an ICC profile"""

    def test_colors(self):
        """Test the colors of known inks, and that the way back gives the inks"""
        for CMYK in ((0.0, 0.0, 0.0, 0.0), (0.3, 0.4, 0.35, 0.0), (0.2, 0.5, 0.4, 0.0), (0.1, 0.2, 0.3, 0.5)):
            with self.subTest(CMYK=CMYK):
                RGB = CMYK_to_RGB(CMYK, profile=PRESS, black_point_compensation=False, output=RGBOut.NORMALIZED)
                expected = Lab_to_RGB(print_inks(*CMYK), output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(RGB, expected, 1e-4), (RGB, expected))
                if CMYK[3] == 0:    # The press uses black ink only for colors darker than L* = 20
                    result = RGB_to_CMYK(RGB, profile=PRESS, black_point_compensation=False, output=ScaleOut.NORMALIZED)
                    # The white is between two grid points
                    self.assertTrue(all_close(result, CMYK, 1e-3 if any(CMYK) else 1e-2), (result, CMYK))

    def test_black_point_compensation(self):
        """Test that black becomes the black of the press and back, and that it's on by default"""
        self.assertEqual(RGB_to_CMYK(0, 0, 0, profile=PRESS), (100, 100, 100, 50))
        self.assertEqual(RGB_to_CMYK(0, 0, 0, profile=PRESS, black_point_compensation=False), (100, 100, 100, 100))
        inks = (1.0, 1.0, 1.0, 1.0)
        self.assertEqual(CMYK_to_RGB(inks, profile=PRESS), (0, 0, 0))
        self.assertGreater(min(CMYK_to_RGB(inks, profile=PRESS, black_point_compensation=False)), 20)

    def test_options(self):
        """Test the other RGB color spaces, the intents, the depths and the output formats"""
        color = (150, 130, 120)
        for color_space in (ColorSpace.DISPLAY_P3, ColorSpace.ADOBE_RGB, ColorSpace.PROPHOTO):
            with self.subTest(color_space=color_space):
                result = RGB_to_CMYK(color, profile=PRESS, color_space=color_space, output=ScaleOut.NORMALIZED)
                in_sRGB = Lab_to_RGB(RGB_to_Lab(color, color_space=color_space), output=RGBOut.NORMALIZED)
                expected = RGB_to_CMYK(in_sRGB, profile=PRESS, output=ScaleOut.NORMALIZED)
                self.assertTrue(all_close(result, expected, 1e-6), (result, expected))
                back = CMYK_to_RGB(result, profile=PRESS, color_space=color_space)
                self.assertTrue(all_close(back, color, 1), back)
        # The absolute intent shows the color of the paper, and the others make it white
        for intent in ICCRenderingIntent:
            paper = CMYK_to_RGB(0, 0, 0, 0, profile=PRESS, intent=intent)
            self.assertEqual(paper == (255, 255, 255), intent is not ICCRenderingIntent.ABSOLUTE_COLORIMETRIC)
        self.assertEqual(RGB_to_CMYK("968278", profile=PRESS), RGB_to_CMYK(color, profile=PRESS))
        codes = tuple(round(i / 255 * 1023) for i in color)
        self.assertEqual(RGB_to_CMYK(codes, depth=10, profile=PRESS), RGB_to_CMYK(color, profile=PRESS))
        self.assertEqual(CMYK_to_RGB(0, 0, 0, 0, profile=PRESS, depth=10), (1023,) * 3)
        self.assertEqual(CMYK_to_RGB(0, 0, 0, 0, profile=PRESS, output=RGBOut.HEXP), "#ffffff")

    def test_transfer_functions(self):
        """Test the options and the bit depth of the transfer functions, and colors outside the gamut"""
        LogC3, S_GAMUT = {"color_space": ColorSpace.ARRI_WIDE_GAMUT_3}, {"color_space": ColorSpace.S_GAMUT}
        color, options = (0.4, 0.5, 0.3), {"EI": 1600}
        for arguments, in_depth in (({**LogC3, "options": options}, 10), ({**S_GAMUT, "depth": 12}, 12), (S_GAMUT, None)):
            with self.subTest(arguments=arguments):
                inks = RGB_to_CMYK(color, profile=PRESS, output=ScaleOut.NORMALIZED, **arguments)
                expected = Lab_to_CMYK(RGB_to_Lab(color, **arguments), profile=PRESS, output=ScaleOut.NORMALIZED)
                self.assertTrue(all_close(inks, expected, 1e-9), (inks, expected))
                RGB = CMYK_to_RGB(0.1, 0.4, 0.3, 0.0, profile=PRESS, output=RGBOut.NORMALIZED, **arguments)
                Lab = CMYK_to_Lab(0.1, 0.4, 0.3, 0.0, profile=PRESS)
                expected = Lab_to_RGB(Lab, output=RGBOut.NORMALIZED, **arguments)
                self.assertTrue(all_close(RGB, expected, 1e-9), (RGB, expected))
                codes = CMYK_to_RGB(0, 0, 0, 0, profile=PRESS, **{**arguments, "depth": in_depth})
                self.assertEqual(max(codes) > 255, in_depth is not None)
        self.assertEqual(options, {"EI": 1600})
        self.assertNotEqual(RGB_to_CMYK(color, profile=PRESS, options=options, output=ScaleOut.DIRECT, **LogC3),
                            RGB_to_CMYK(color, profile=PRESS, output=ScaleOut.DIRECT, **LogC3))
        # A color outside sRGB has the inks of the same color in a larger color space
        green = RGB_to_RGB(0.1, 0.6, 0.2, source=ColorSpace.REC_2020, target=ColorSpace.SRGB, gamut=Gamut.KEEP,
                           output=RGBOut.NORMALIZED)
        self.assertLess(min(green), 0)
        result = RGB_to_CMYK(green, profile=PRESS, output=ScaleOut.NORMALIZED)
        expected = RGB_to_CMYK(0.1, 0.6, 0.2, profile=PRESS, color_space=ColorSpace.REC_2020, output=ScaleOut.NORMALIZED)
        self.assertTrue(all_close(result, expected, 1e-9), (result, expected))
        for wrong in ({"options": {"EI": 1600}}, {"options": {"EI": [1]}}, {"options": {"negatives": 1}}):
            for function, values in ((RGB_to_CMYK, color), (CMYK_to_RGB, (0, 0, 0, 0))):
                with self.subTest(wrong=wrong, function=function.__name__), self.assertRaises(TypeError):
                    function(values, profile=PRESS, **wrong)

    def test_gamut(self):
        """Test what printed colors outside the RGB color space get: the same as in the other conversions to RGB"""
        cyan, N = (100, 0, 0, 0), {"output": RGBOut.NORMALIZED}
        kept = CMYK_to_RGB(cyan, gamut=Gamut.KEEP, **N)
        self.assertLess(kept[0], -0.1)
        self.assertEqual(CMYK_to_RGB(cyan, **N), (0, *kept[1:]))
        self.assertEqual(CMYK_to_RGB(cyan, gamut=Gamut.CLIP, **N), (0, *kept[1:]))
        self.assertTrue(all_close(CMYK_to_Lab(cyan), RGB_to_Lab(kept), 1e-9))
        for mapping in GamutMapping:
            with self.subTest(mapping=mapping):
                mapped = CMYK_to_RGB(cyan, gamut=Gamut.MAP, mapping=mapping, **N)
                self.assertTrue(all_close(mapped, map_into_gamut(kept, mapping=mapping, **N), 1e-9), mapped)
        self.assertEqual(CMYK_to_RGB(0, 0, 0, 0, gamut=Gamut.KEEP), (255, 255, 255))
        with self.assertRaises(ValueError):
            CMYK_to_RGB(cyan, gamut=Gamut.KEEP)
        for wrong in ({"gamut": "keep"}, {"mapping": None}):
            with self.subTest(wrong=wrong), self.assertRaises(TypeError):
                CMYK_to_RGB(cyan, **wrong)

    def test_wrong_arguments(self):
        """Test the errors for profiles of other kinds and for the other arguments"""
        for function, color in ((RGB_to_CMYK, (10, 20, 30)), (CMYK_to_RGB, (10, 20, 30, 40))):
            with self.subTest(function=function.__name__):
                with self.assertRaisesRegex(TypeError, "profile"):
                    function(color, profile=5)
                for profile in (make_link_profile(), make_spot_profile(), b"abcd"):
                    with self.assertRaises(ValueError):
                        function(color, profile=profile)
                for options in ({"intent": 1}, {"color_space": "sRGB"}, {"output": "hex"}):
                    with self.assertRaises(TypeError):
                        function(color, profile=PRESS, **options)
                with self.assertRaises(ValueError):
                    function(1, 2, profile=PRESS)
        # A profile without the tables of one direction
        tag = make_lut(2, 2, [(0, 65535)] * 4, [0] * 48, [(0, 65535)] * 3)
        with self.assertRaisesRegex(ValueError, "to its color space, CMYK"):
            RGB_to_CMYK(10, 20, 30, profile=make_profile({"A2B0": tag}))


class TestDefaultProfile(unittest.TestCase):
    """Tests for the ICC profile that the functions use when none is given"""

    def test_functions(self):
        """Test that every function without a profile gives what it gives with the default one"""
        given, CMYK, LAB = {"profile": DEFAULT_CMYK_PROFILE}, ColorModel.CMYK, IndependentSpace.LAB
        color, lab = Color("c86432"), Color(50, 20, -30, space=LAB)
        for function, values in ((RGB_to_CMYK, "c86432"), (CMYK_to_RGB, (10, 40, 30, 0)), (Lab_to_CMYK, (50, 20, -30)),
                                 (CMYK_to_Lab, (10, 40, 30, 0)), (simulate_print, "0000ff"),
                                 (Color.from_CMYK, (10, 40, 30, 0))):
            with self.subTest(function=function.__name__):
                self.assertEqual(function(values), function(values, **given))
                with self.assertRaises(TypeError):
                    function(values, profile=None)
                self.assertNotEqual(function(values), function(values, profile=PRESS))
        with self.assertRaises(TypeError):
            convert("c86432", source=ColorSpace.SRGB, target=CMYK, target_options={"profile": None})
        for source in (color, lab):
            for method in (source.get_CMYK, source.simulate_print):
                with self.subTest(method=method), self.assertRaises(TypeError):
                    method(None)
            self.assertEqual(source.get_CMYK(), source.get_CMYK(**given))
            self.assertEqual(source.simulate_print(), source.simulate_print(**given))
        self.assertEqual(convert("c86432", source=ColorSpace.SRGB, target=CMYK), RGB_to_CMYK("c86432"))
        self.assertEqual(convert(10, 40, 30, 0, source=CMYK, target=LAB), CMYK_to_Lab(10, 40, 30, 0))
        # One side with a profile, and the other one without
        self.assertEqual(convert(10, 40, 30, 0, source=CMYK, target=CMYK), (10, 40, 30, 0))
        self.assertEqual(convert(10, 40, 30, 0, source=CMYK, target=CMYK, target_options={"profile": PRESS}),
                         convert(10, 40, 30, 0, source=CMYK, target=CMYK, source_options=given,
                                 target_options={"profile": PRESS}))

    def test_measurements(self):
        """Test the profile against measured colors of the characterisation data FOGRA39 (source: Fogra, www.fogra.org)"""
        measured = {(0, 0, 0, 0): (95, 0, -2), (100, 0, 0, 0): (55, -37, -50), (0, 100, 0, 0): (48, 74, -3),
                    (0, 0, 100, 0): (89, -5, 93), (0, 0, 0, 100): (16, 0, 0), (0, 100, 100, 0): (47, 68, 48),
                    (100, 0, 100, 0): (50, -65, 27), (100, 100, 0, 0): (24, 22, -46),
                    (40, 40, 40, 0): (61.53, 5.42, 3.75), (0, 0, 0, 40): (69.28, 0, -1.35)}
        for inks, lab in measured.items():
            with self.subTest(inks=inks):
                result = CMYK_to_Lab(inks, intent=ICCRenderingIntent.ABSOLUTE_COLORIMETRIC)
                self.assertLess(get_DeltaE2000(result, lab), 0.5)

    def test_inks(self):
        """Test that white has no ink, and that a printable color prints almost unchanged"""
        self.assertEqual(RGB_to_CMYK("ffffff"), (0, 0, 0, 0))
        color = Color("c86432")
        self.assertLess(color.get_DeltaE2000(color.simulate_print()), 2)

    def test_files(self):
        """Test that the profile is the one its license is for"""
        self.assertEqual(get_ICC_profile(DEFAULT_CMYK_PROFILE).copyright,
                         "This profile is free of known copyright restrictions")
        text = (Path(DEFAULT_CMYK_PROFILE).parent / "LICENSE-FOGRA39L_coated").read_text(encoding="utf-8")
        self.assertIn("The zlib/libpng License", text)
        self.assertIn("Fogra, www.fogra.org", text)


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
