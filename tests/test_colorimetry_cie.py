"""Tests for the `colorimetry.cie` module"""
# pylint: disable=invalid-name
import math
import unittest

from color_utilities import (ColorSpace, Illuminant, Lab_to_RGB, LStarOut, Observer, RGB_to_Lab,
                             RGBOut, ScaleOut, settings)
from color_utilities.colorimetry import (get_Luv_saturation, Lab_to_XYZ, LChab_to_RGB, LChuv_to_Luv,
                                         LChuv_to_RGB, Luv_to_LChuv, Luv_to_RGB, Luv_to_XYZ,
                                         RGB_to_LChab, RGB_to_LChuv,
                                         RGB_to_Luv, RGB_to_XYZ, RGB_to_Yxy, XYZ_to_Lab, XYZ_to_Luv,
                                         Yxy_to_RGB)
from color_utilities.data.illuminants import ILLUMINANTS

from .helpers import all_close


class TestLabAndYxy(unittest.TestCase):
    """Tests for CIE L*a*b* and Yxy"""

    def test_xyz_to_lab(self):
        """Test XYZ->L*ab conversion"""
        xyz_ = (71.57919445658126, 74.30465989427253, 37.35442174882148)
        res = XYZ_to_Lab(*xyz_, xyz_illuminant=Illuminant.D65, lab_illuminant=Illuminant.D65)
        expected = (89.06627604445214, 2.031819905858656, 41.13931492256056)
        self.assertTrue(all_close(res, expected, 1e-9), res)
        res = XYZ_to_Lab(*xyz_, xyz_illuminant=Illuminant.D65, lab_illuminant=Illuminant.D65, output=LStarOut.ROUND)
        self.assertEqual(res, (89, 2, 41))
        with self.assertRaises(TypeError):
            XYZ_to_Lab(*xyz_, output=ScaleOut.ROUND)

    def test_color_space_argument(self):
        """Test the color_space argument of the Lab and Yxy shortcuts against RGB_to_XYZ"""
        adobe = ColorSpace.ADOBE_RGB
        XYZ = RGB_to_XYZ('7838d5', illuminant=Illuminant.ICC_D50, color_space=adobe)
        lab = XYZ_to_Lab(XYZ, xyz_illuminant=Illuminant.ICC_D50, lab_illuminant=Illuminant.ICC_D50)
        self.assertTrue(all_close(RGB_to_Lab('7838d5', color_space=adobe), lab, 1e-12))
        self.assertEqual(Lab_to_RGB(lab, color_space=adobe), (120, 56, 213))
        self.assertEqual(Yxy_to_RGB(RGB_to_Yxy('7838d5', color_space=adobe), color_space=adobe), (120, 56, 213))


class TestCIELUV(unittest.TestCase):
    """Tests for CIE L*u*v* (CIELUV) and LCh(uv)"""

    def test_colour_science_example(self):
        """Test the XYZ_to_Luv and Luv_to_XYZ examples of colour-science's documentation, to their printed digits:
        https://colour.readthedocs.io/en/latest/generated/colour.XYZ_to_Luv.html (D65 at xy 0.3127, 0.3290,
        here CSS_D65)"""
        css_d65 = {"xyz_illuminant": Illuminant.CSS_D65, "luv_illuminant": Illuminant.CSS_D65}
        luv = XYZ_to_Luv(0.20654008, 0.12197225, 0.05136952, big_float=False, **css_d65)
        self.assertTrue(all_close(luv, (41.5278752, 96.8362605, 17.7521014), 1e-7), luv)
        xyz = Luv_to_XYZ(41.52787529, 96.83626054, 17.75210149, output=ScaleOut.NORMALIZED, **css_d65)
        self.assertTrue(all_close(xyz, (0.2065400, 0.1219722, 0.0513695), 1e-7), xyz)

    def test_white_and_black(self):
        """Test that the white is (100, 0, 0) and black (0, 0, 0) both ways, and grays have no chroma"""
        for illuminant in (Illuminant.D65, Illuminant.ICC_D50, Illuminant.A):
            with self.subTest(illuminant=illuminant):
                white = ILLUMINANTS[Observer.DEG_2][illuminant]
                luv = XYZ_to_Luv(white, big_float=False, xyz_illuminant=illuminant, luv_illuminant=illuminant)
                self.assertTrue(all_close(luv, (100.0, 0.0, 0.0), 1e-12), luv)
        self.assertEqual(XYZ_to_Luv(0, 0, 0), (0.0, 0.0, 0.0))
        self.assertEqual(Luv_to_XYZ(0, 10, -10), (0.0, 0.0, 0.0))
        for gray in ((0, 0, 0), (128, 128, 128), (255, 255, 255)):
            with self.subTest(gray=gray):
                _, C, h = RGB_to_LChuv(gray, illuminant=Illuminant.CSS_D65)
                self.assertLess(C, 1e-12)
                self.assertEqual(h, 0.0)

    def test_lch(self):
        """Test the CIE 015:2018, 8.2.2.2 polar form: the hue in each quadrant, the powerless hue and rounding"""
        for luv, hue in (((50, 3, 4), 53.13010235415598), ((50, -3, 4), 126.86989764584402),
                         ((50, -3, -4), 233.13010235415598), ((50, 3, -4), 306.86989764584405)):
            with self.subTest(luv=luv):
                self.assertTrue(all_close(Luv_to_LChuv(luv), (50.0, 5.0, hue), 1e-12), Luv_to_LChuv(luv))
                self.assertTrue(all_close(LChuv_to_Luv(Luv_to_LChuv(luv)), luv, 1e-12))
        self.assertTrue(all_close(LChuv_to_Luv(50, 5, 53.13010235415598 - 360), (50, 3, 4), 1e-12))
        self.assertEqual(Luv_to_LChuv(50, 0.001, 0.001)[2], 0.0)
        self.assertEqual(Luv_to_LChuv(50, 3, -0.02, output=LStarOut.ROUND), (50, 3, 0))

    def test_saturation(self):
        """Test s_uv against CIE 015:2018, 8.2.2.2: 13 times the distance from the white's u', v'. The same
        chromaticity at another luminance has the same saturation, and white, grays and black have none."""
        def u_v(X, Y, Z):
            return 4 * X / (X + 15 * Y + 3 * Z), 9 * Y / (X + 15 * Y + 3 * Z)

        u_white, v_white = u_v(*ILLUMINANTS[Observer.DEG_2][Illuminant.D65])
        for xyz in ((20.5, 10.25, 60.0), (41.0, 20.5, 120.0), (0.5, 0.4, 0.3), (60.0, 70.0, 5.0)):
            with self.subTest(xyz=xyz):
                u_prime, v_prime = u_v(*xyz)
                expected = 13 * math.hypot(u_prime - u_white, v_prime - v_white)
                result = get_Luv_saturation(XYZ_to_Luv(xyz))
                self.assertTrue(math.isclose(result, expected, rel_tol=1e-12), result)
        for luv in ((100, 0, 0), (50, 0, 0), (0, 0, 0)):
            with self.subTest(luv=luv):
                self.assertEqual(get_Luv_saturation(luv), 0.0)
        self.assertEqual(get_Luv_saturation(50, 30, 40), 1.0)

    def test_round_trips(self):
        """Test RGB -> L*u*v* and LCh(uv) -> RGB, and XYZ -> L*u*v* -> XYZ across illuminants"""
        cases = (('7838d5', {}, RGBOut.HEX),
                 ((0.2, 0.7, 0.4), {"color_space": ColorSpace.DISPLAY_P3, "illuminant": Illuminant.ICC_D50},
                  RGBOut.NORMALIZED),
                 ((100, 600, 900), {"color_space": ColorSpace.REC_2020, "depth": 10}, RGBOut.ROUND))
        for color, options, output in cases:
            for to_space, from_space in ((RGB_to_Luv, Luv_to_RGB), (RGB_to_LChuv, LChuv_to_RGB)):
                with self.subTest(color=color, function=to_space.__name__):
                    result = from_space(to_space(color, **options), output=output, **options)
                    if output == RGBOut.NORMALIZED:
                        self.assertTrue(all_close(result, color, 1e-9), result)
                    else:
                        self.assertEqual(result, color)
        # L* below 8 uses the linear part of the lightness
        for xyz in ((20.5, 10.25, 60.0), (0.5, 0.4, 0.3), (95.0, 120.0, 90.0)):
            with self.subTest(xyz=xyz):
                luv = XYZ_to_Luv(xyz, xyz_illuminant=Illuminant.D65, luv_illuminant=Illuminant.ICC_D50)
                back = Luv_to_XYZ(luv, luv_illuminant=Illuminant.ICC_D50, xyz_illuminant=Illuminant.D65)
                self.assertTrue(all_close(back, xyz, 1e-9), back)

    def test_errors(self):
        """Test the checks of the CIELUV functions"""
        X_white, Y_white, Z_white = ILLUMINANTS[Observer.DEG_2][Illuminant.D65]
        v_white = 9 * Y_white / (X_white + 15 * Y_white + 3 * Z_white)  # v'n, so v' is 0 below
        for call, error in ((lambda: XYZ_to_Luv(50, 50, 50, output=ScaleOut.DIRECT), TypeError),
                            (lambda: Luv_to_XYZ(50, 0, -13 * 50 * v_white), ValueError),
                            (lambda: Luv_to_LChuv(50, 3, 4, output="round"), TypeError),
                            (lambda: LChuv_to_Luv(50, -1, 0), ValueError)):
            with self.subTest(call=call), self.assertRaises(error):
                call()
        # L* below 0 is an imaginary color, refused only with allow_imaginary_colors off. s_uv stays 0 or more.
        self.assertEqual(get_Luv_saturation(-2, 3, 4), 2.5)
        with settings(allow_imaginary_colors=False):
            for call in (lambda: Luv_to_XYZ(-1, 0, 0), lambda: Luv_to_LChuv(-1, 0, 0), lambda: LChuv_to_Luv(-1, 1, 0),
                         lambda: get_Luv_saturation(-1, 1, 0)):
                with self.subTest(call=call), self.assertRaises(ValueError):
                    call()


class TestRGBShortcuts(unittest.TestCase):
    """Tests for the conversions between RGB and the CIE color spaces, which go through XYZ"""

    PAIRS = ((RGB_to_Lab, XYZ_to_Lab, Lab_to_RGB, Lab_to_XYZ), (RGB_to_Luv, XYZ_to_Luv, Luv_to_RGB, Luv_to_XYZ))

    def test_same_as_through_xyz(self):
        """Test that the shortcuts give what the separate conversions through XYZ give, for an illuminant and an
        observer that aren't the ones of the color space"""
        white = {"illuminant": Illuminant.A, "observer": Observer.DEG_10}
        RGB, space = (0.2, 0.5, 0.8), {"color_space": ColorSpace.DISPLAY_P3}
        XYZ = RGB_to_XYZ(RGB, **white, **space)
        for from_RGB, from_XYZ, to_RGB, to_XYZ in self.PAIRS:
            with self.subTest(function=from_RGB.__name__):
                name = from_RGB.__name__[-3:].lower() + "_illuminant"
                illuminants = {"xyz_illuminant": Illuminant.A, name: Illuminant.A, "observer": Observer.DEG_10}
                values = from_RGB(RGB, **white, **space)
                self.assertTrue(all_close(values, from_XYZ(XYZ, **illuminants), 1e-12), values)
                self.assertTrue(all_close(to_XYZ(values, **illuminants), XYZ, 1e-12), values)
                back = to_RGB(values, output=RGBOut.NORMALIZED, **white, **space)
                self.assertTrue(all_close(back, RGB, 1e-12), back)

    def test_adaptation_is_checked(self):
        """Test that a wrong adaptation raises, also when the two illuminants are the same"""
        for _, from_XYZ, _, to_XYZ in self.PAIRS:
            for function in (from_XYZ, to_XYZ):
                with self.subTest(function=function.__name__), self.assertRaises(TypeError):
                    function(50, 3, 4, adaptation="bradford")

    def test_imaginary_colors(self):
        """Test that the shortcuts refuse negative XYZ values in between, only with imaginary colors off"""
        # ACES2065-1 blue has Y < 0. These L*a*b* and L*u*v* values have Z < 0.
        blue, space = (0.0, 0.0, 1.0), {"color_space": ColorSpace.ACES2065_1}
        self.assertLess(Lab_to_XYZ(5, 0, 80)[2], 0)
        self.assertLess(Luv_to_XYZ(50, 0, 200)[2], 0)
        calls = [lambda function=function: function(blue, **space)
                 for function in (RGB_to_Lab, RGB_to_LChab, RGB_to_Luv, RGB_to_LChuv, RGB_to_Yxy)]
        calls += [lambda: Lab_to_RGB(5, 0, 80), lambda: LChab_to_RGB(5, 80, 90),
                  lambda: Luv_to_RGB(50, 0, 200), lambda: LChuv_to_RGB(50, 200, 90)]
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                call()
                with settings(allow_imaginary_colors=False), self.assertRaises(ValueError):
                    call()
