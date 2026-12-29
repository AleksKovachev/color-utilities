"""Tests for the `colorimetry.oklab` module, with CIE LCh(ab), which shares its polar form"""
# pylint: disable=invalid-name
import unittest

from color_utilities import (ColorSpace, Illuminant, LStarOut, Observer, Oklab_to_RGB, OkLCh_to_RGB,
                             RGB_to_Oklab, RGB_to_OkLCh, RGBOut, ScaleOut, settings)
from color_utilities.colorimetry import (Lab_to_LChab, LChab_to_Lab, LChab_to_RGB, Oklab_to_OkLCh,
                                         Oklab_to_XYZ, OkLCh_to_Oklab, RGB_to_LChab, RGB_to_XYZ,
                                         XYZ_to_Oklab)
from color_utilities.data.illuminants import ILLUMINANTS

from .helpers import all_close


class TestOklabAndLCh(unittest.TestCase):
    """Tests for Oklab, OkLCh and CIE LCh(ab)"""

    def test_ottosson_pairs(self):
        """Test the XYZ and Oklab pairs Ottosson provides to test implementations, to his 3 decimals:
        https://bottosson.github.io/posts/oklab/ (XYZ relative to D65, here CSS_D65)"""
        pairs = (((0.950, 1.000, 1.089), (1.000, 0.000, 0.000)), ((1.000, 0.000, 0.000), (0.450, 1.236, -0.019)),
                 ((0.000, 1.000, 0.000), (0.922, -0.671, 0.263)), ((0.000, 0.000, 1.000), (0.153, -1.415, -0.449)))
        for xyz, expected in pairs:
            with self.subTest(xyz=xyz):
                oklab = XYZ_to_Oklab(xyz, big_float=False, xyz_illuminant=Illuminant.CSS_D65)
                self.assertTrue(all_close(oklab, expected, 5e-4), oklab)
                back = Oklab_to_XYZ(oklab, xyz_illuminant=Illuminant.CSS_D65, output=ScaleOut.NORMALIZED)
                self.assertTrue(all_close(back, xyz, 1e-12), back)

    def test_css_primaries(self):
        """Test the sRGB primaries against CSS Color 4's sample code (its exact sRGB matrix, computed with
        mpmath). The library's sRGB matrix is IEC 61966-2-1's, rounded to 4 decimals, so they differ by up to
        about 4e-5."""
        expected = {(255, 0, 0): (0.6279553639, 0.2248630684, 0.1258462773),
                    (0, 255, 0): (0.8664396175, -0.2338875809, 0.1794984452),
                    (0, 0, 255): (0.4520137182, -0.03245697517, -0.3115281657)}
        for color, oklab in expected.items():
            with self.subTest(color=color):
                self.assertTrue(all_close(RGB_to_Oklab(color), oklab, 1e-4), RGB_to_Oklab(color))

    def test_neutral_colors(self):
        """Test that white and grays have no chroma and the hue 0: Oklab's white is CSS_D65"""
        self.assertTrue(all_close(RGB_to_Oklab(255, 255, 255), (1.0, 0.0, 0.0), 1e-12), RGB_to_Oklab(255, 255, 255))
        self.assertTrue(all_close(XYZ_to_Oklab(95.047, 100.0, 108.883), (1.0, 0.0, 0.0), 1e-12))
        for gray in ((0, 0, 0), (128, 128, 128), (255, 255, 255)):
            with self.subTest(gray=gray):
                _, C, h = RGB_to_OkLCh(gray)
                self.assertLess(C, 1e-12)
                self.assertEqual(h, 0.0)
                self.assertEqual(RGB_to_LChab(gray)[2], 0.0)
        css_d65 = ILLUMINANTS[Observer.DEG_2][Illuminant.CSS_D65]
        self.assertTrue(all_close(css_d65, (0.3127 / 0.3290, 1.0, (1 - 0.3127 - 0.3290) / 0.3290), 1e-15))
        self.assertNotIn(Illuminant.CSS_D65, ILLUMINANTS[Observer.DEG_10])

    def test_lch(self):
        """Test the CIE 015:2018, 8.2.1.2 polar form: the hue in each quadrant, the powerless hue and rounding"""
        for lab, hue in (((50, 3, 4), 53.13010235415598), ((50, -3, 4), 126.86989764584402),
                         ((50, -3, -4), 233.13010235415598), ((50, 3, -4), 306.86989764584405)):
            with self.subTest(lab=lab):
                self.assertTrue(all_close(Lab_to_LChab(lab), (50.0, 5.0, hue), 1e-12), Lab_to_LChab(lab))
                self.assertTrue(all_close(LChab_to_Lab(Lab_to_LChab(lab)), lab, 1e-12))
                self.assertTrue(all_close(OkLCh_to_Oklab(Oklab_to_OkLCh(0.5, lab[1] / 100, lab[2] / 100)),
                                          (0.5, lab[1] / 100, lab[2] / 100), 1e-15))
        # Any angle is a hue
        self.assertTrue(all_close(LChab_to_Lab(50, 5, 53.13010235415598 - 360), (50, 3, 4), 1e-12))
        # A chroma of 0.0015 or less has no hue (CSS's limit), and 359.6 rounds to 0
        self.assertEqual(Lab_to_LChab(50, 0.001, 0.001)[2], 0.0)
        self.assertEqual(Lab_to_LChab(50, 3, -0.02, output=LStarOut.ROUND), (50, 3, 0))
        for call, error in ((lambda: Lab_to_LChab(50, 3, 4, output="round"), TypeError),
                            (lambda: LChab_to_Lab(50, -1, 0), ValueError),
                            (lambda: OkLCh_to_Oklab(0.5, -0.1, 0), ValueError),
                            (lambda: XYZ_to_Oklab(50, 50, 50, xyz_illuminant="D65"), TypeError)):
            with self.subTest(call=call), self.assertRaises(error):
                call()
        # Lightness below 0 is an imaginary color, refused only with allow_imaginary_colors off
        self.assertTrue(all_close(LChab_to_Lab(-1, 5, 0), (-1, 5, 0), 1e-12))
        self.assertTrue(all_close(Oklab_to_OkLCh(-0.1, 0.03, 0.04), (-0.1, 0.05, 53.13010235415598), 1e-12))
        with settings(allow_imaginary_colors=False):
            for call in (lambda: LChab_to_Lab(-1, 1, 0), lambda: Oklab_to_OkLCh(-0.1, 0, 0),
                         lambda: OkLCh_to_Oklab(-0.1, 0, 0)):
                with self.subTest(call=call), self.assertRaises(ValueError):
                    call()

    def test_same_as_through_xyz(self):
        """Test that the RGB shortcuts give what the separate conversions through XYZ give, for a color space with
        another white"""
        RGB, space, white = (0.2, 0.5, 0.8), {"color_space": ColorSpace.PROPHOTO}, Illuminant.CSS_D65
        XYZ = RGB_to_XYZ(RGB, illuminant=white, **space)
        oklab = RGB_to_Oklab(RGB, **space)
        self.assertTrue(all_close(oklab, XYZ_to_Oklab(XYZ, xyz_illuminant=white), 1e-12), oklab)
        self.assertTrue(all_close(Oklab_to_XYZ(oklab, xyz_illuminant=white), XYZ, 1e-12), oklab)
        self.assertEqual(RGB_to_OkLCh(RGB, **space), Oklab_to_OkLCh(oklab))
        for back in (Oklab_to_RGB(oklab, output=RGBOut.NORMALIZED, **space),
                     OkLCh_to_RGB(Oklab_to_OkLCh(oklab), output=RGBOut.NORMALIZED, **space)):
            self.assertTrue(all_close(back, RGB, 1e-12), back)

    def test_imaginary_colors(self):
        """Test that the RGB shortcuts refuse negative XYZ values in between, only with imaginary colors off"""
        # ACES2065-1 blue has Y < 0, and Oklab (0.1, 0, 0.3) has X < 0
        blue, space = (0.0, 0.0, 1.0), {"color_space": ColorSpace.ACES2065_1}
        self.assertLess(Oklab_to_XYZ(0.1, 0, 0.3)[0], 0)
        calls = (lambda: RGB_to_Oklab(blue, **space), lambda: RGB_to_OkLCh(blue, **space),
                 lambda: Oklab_to_RGB(0.1, 0, 0.3), lambda: OkLCh_to_RGB(0.1, 0.3, 90))
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                call()
                with settings(allow_imaginary_colors=False), self.assertRaises(ValueError):
                    call()

    def test_round_trips(self):
        """Test RGB -> Oklab, OkLCh and LCh -> RGB in sRGB, Display P3 (another white path) and 10-bit Rec. 2020"""
        cases = (('7838d5', {}, RGBOut.HEX),
                 ((0.2, 0.7, 0.4), {"color_space": ColorSpace.DISPLAY_P3}, RGBOut.NORMALIZED),
                 ((100, 600, 900), {"color_space": ColorSpace.REC_2020, "depth": 10}, RGBOut.ROUND))
        for color, options, output in cases:
            for to_space, from_space in ((RGB_to_Oklab, Oklab_to_RGB), (RGB_to_OkLCh, OkLCh_to_RGB),
                                         (RGB_to_LChab, LChab_to_RGB)):
                with self.subTest(color=color, function=to_space.__name__):
                    result = from_space(to_space(color, **options), output=output, **options)
                    if output == RGBOut.NORMALIZED:
                        self.assertTrue(all_close(result, color, 1e-9), result)
                    else:
                        self.assertEqual(result, color)
