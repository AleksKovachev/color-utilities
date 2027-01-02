"""Tests for the `color_class` module"""
# pylint: disable=invalid-name
import copy
import pickle
import unittest
from itertools import product
from pathlib import Path

import numpy

from color_utilities import (change_color_brightness, CMCWeights, CMYK_to_RGB, CMYK_to_RGB_approx, Color, colorimetry,
                             ColorSpace, composite_colors, desaturate, Gamut, GamutMapping, get_color_brightness,
                             get_complementary_color, get_DeltaE2000, get_DeltaE_OK, get_gradient,
                             get_hue, get_mean_color, halve_color, HLS_to_RGB, HSI_to_RGB,
                             HSL_to_RGB, HSP_to_RGB, HSV_to_RGB, HueInterpolation, ICCRenderingIntent, Illuminant,
                             IndependentSpace, interpolate_color, interpolate_color_with_alpha, Lab_to_RGB,
                             make_analogous_scheme, make_monochrome_scheme, make_spaced_monochrome_scheme,
                             make_tetradic_scheme, make_triadic_scheme, MatrixSource, MixSpace,
                             Observer, Oklab_to_RGB, RGB_to_CMYK, RGB_to_CMYK_approx, RGB_to_Hex,
                             RGB_to_HLS, RGB_to_HSI, RGB_to_HSL, RGB_to_HSP, RGB_to_HSV, RGB_to_Lab,
                             RGB_to_Oklab, RGB_to_OkLCh, RGB_to_WebSafe, RGBOut, saturate, ScaleOut, settings)
from color_utilities.colorimetry import (CMYK_to_Lab, get_Luv_saturation, get_max_chroma, is_printable, Lab_to_CMYK,
                                         Lab_to_LChab, map_into_gamut, RGB_to_Luv, RGB_to_RGB, RGB_to_XYZ,
                                         RGB_to_Yxy, simulate_print)
from color_utilities.research_models import HCL_to_RGB, IHLS_to_RGB, RGB_to_HCL, RGB_to_IHLS
from color_utilities.video import DCDM_to_XYZ, RGB_to_YCbCr, XYZ_to_DCDM, YCbCr_to_RGB

from .helpers import all_close
from .icc_profiles import make_link_profile, make_press_profile


class TestColor(unittest.TestCase):
    """Tests for the Color class: it gives the same results as the functions it calls"""

    def test_construction(self):
        """Test the forms an RGB color takes, the defaults of the other spaces and the stored values"""
        color = Color("ff8040")
        self.assertEqual(color, Color(255, 128, 64))
        self.assertEqual(color, Color((255, 128, 64)))
        self.assertEqual(color.values, (1.0, 128 / 255, 64 / 255))
        self.assertEqual((color.space, color.white, color.observer), (ColorSpace.SRGB, Illuminant.D65,
                                                                            Observer.DEG_2))
        self.assertEqual(Color(1023, 0, 0, depth=10).values, (1.0, 0.0, 0.0))
        self.assertEqual(Color(50, 10, 20, space=IndependentSpace.LAB).white, Illuminant.ICC_D50)
        self.assertEqual(Color(0.5, 0.5, 0.5, space=IndependentSpace.XYZ).white, Illuminant.D65)
        self.assertEqual(Color(50, 50, 50, space=IndependentSpace.XYZ).values, (0.5, 0.5, 0.5))
        self.assertEqual(Color(0.5, 0.1, 30, space=IndependentSpace.OKLCH).white, Illuminant.CSS_D65)

    def test_wrong_arguments(self):
        """Test the arguments each kind of color refuses"""
        I = IndependentSpace
        cases = (
            (TypeError, (0.5, 0.5, 0.5), {"space": "sRGB"}),
            (TypeError, (0.5, 0.5, 0.5), {"white": Illuminant.D50}),
            (ValueError, (0.5, 0.5, 0.5), {"observer": Observer.DEG_10}),
            (TypeError, (0.5, 0.5, 0.5), {"options": {"EI": 800}}),
            (TypeError, (50, 0, 0), {"space": I.LAB, "depth": 10}),
            (ValueError, (0.5, 0.1, 30), {"space": I.OKLCH, "white": Illuminant.D50}),
            (ValueError, (0.5, 0.1, 30), {"space": I.OKLCH, "observer": Observer.DEG_10}),
            (TypeError, (0.5, 0.5, 0.5), {"settings": {"matrix": MatrixSource.PUBLISHED}}),
            (ValueError, (-5, 0, 0), {"space": I.LAB, "settings": {"allow_imaginary_colors": False}}),
        )
        for error, values, arguments in cases:
            with self.subTest(arguments=arguments), self.assertRaises(error):
                Color(*values, **arguments)
        lab = Color(50, 10, 20, space=I.LAB)
        for method in (lab.get_hex, lab.get_HSL, lab.saturate, lab.get_hue, lab.make_triadic_scheme):
            with self.subTest(method=method.__name__), self.assertRaises(TypeError):
                method()
        with self.assertRaises(ValueError):
            lab.convert_to(I.XYZ, observer=Observer.DEG_10)
        with self.assertRaises(TypeError):
            Color("ff8040").convert_to(ColorSpace.REC_709, white=Illuminant.D50)
        # Wrong members are refused even when there's nothing to convert
        for name in ("adaptation", "gamut", "mapping"):
            for space in (I.LAB, I.XYZ, ColorSpace.SRGB):
                with self.subTest(name=name, space=space), self.assertRaises(TypeError):
                    lab.convert_to(space, **{name: "wrong"})
        with self.assertRaises(TypeError):
            lab.is_in_gamut(adaptation="wrong")
        for depth in (0, 8.5, "8"):
            with self.subTest(depth=depth), self.assertRaises((TypeError, ValueError)):
                lab.convert_to(ColorSpace.SRGB, depth=depth)

    def test_imaginary_colors(self):
        """Test that the conversions refuse imaginary colors while they're off, also for a color made before that"""
        I = IndependentSpace
        # The blue of ACES2065-1 has a negative Y, and this L*a*b* color a negative Z
        blue, lab = Color(0, 0, 255, space=ColorSpace.ACES2065_1), Color(5, 0, 100, space=I.LAB)
        for color in (blue, lab):
            for space in (I.XYZ, I.LUV, I.OKLCH):
                with self.subTest(color=color, space=space):
                    self.assertIs(color.convert_to(space).space, space)
                    with settings(allow_imaginary_colors=False), self.assertRaises(ValueError):
                        color.convert_to(space)
        real = Color("ff8040")
        with settings(allow_imaginary_colors=False):
            results = [real.convert_to(space) for space in (*I, ColorSpace.DISPLAY_P3)]
        self.assertEqual(results, [real.convert_to(space) for space in (*I, ColorSpace.DISPLAY_P3)])

    def test_calculated_colors(self):
        """Test that the colors the methods return, which aren't checked, are the ones the constructor makes"""
        color, other = Color("ff8040", alpha=0.5), Color("0000ff")
        log = Color(0.5, 0.4, 0.3, space=ColorSpace.ACESPROXY, depth=12)
        results = [
            *(color.convert_to(space) for space in (*IndependentSpace, ColorSpace.DISPLAY_P3)),
            log.convert_to(IndependentSpace.LCHUV, white=Illuminant.A, observer=Observer.DEG_10),
            log.convert_to(ColorSpace.SRGB, depth=10), log.convert_to(ColorSpace.ACESPROXY),
            color.saturate(20), color.get_complementary_color(), color.get_WebSafe_color(),
            color.interpolate_color(other), color.get_mean_color(other), color.composite_colors(other),
            color.interpolate_color_with_alpha(other), *color.get_gradient(other), *color.make_triadic_scheme()]
        for result in results:
            with self.subTest(result=result):
                arguments = {"space": result.space, "alpha": result.alpha, "settings": result.settings}
                if isinstance(result.space, ColorSpace):
                    arguments.update(depth=result.depth, options=result.options)
                else:
                    arguments.update(white=result.white, observer=result.observer)
                checked = Color(*result.values, **arguments)
                for name in Color.__slots__:
                    self.assertEqual(getattr(result, name), getattr(checked, name), name)
                for value in (*result.values, result.alpha):
                    self.assertIs(type(value), float)  # Not a numpy float

    def test_immutable(self):
        """Test that a color can't be changed, and equal colors hash the same"""
        color = Color("ff8040")
        with self.assertRaises(AttributeError):
            color.values = (0.0, 0.0, 0.0)
        with self.assertRaises(AttributeError):
            del color.space
        published = color.change_settings(matrix_source=MatrixSource.PUBLISHED)
        self.assertEqual(len({color, Color(255, 128, 64), published}), 1)
        self.assertNotEqual(color, Color("ff8041"))

    def test_copies(self):
        """Test that a color can be copied and pickled, alone or inside a list, with everything it stores"""
        colors = (Color("ff8040"), Color(0.2, 0.5, 0.9, space=ColorSpace.ARRI_WIDE_GAMUT_3, depth=10, options={"EI": 1600},
                                         alpha=0.5, settings={"matrix_source": MatrixSource.PUBLISHED}),
                  Color(50, 10, 20, space=IndependentSpace.LAB, white=(0.95, 1.0, 0.9), observer=Observer.DEG_10))
        for name, make_copy in (("copy", copy.copy), ("deepcopy", copy.deepcopy),
                                ("pickle", lambda value: pickle.loads(pickle.dumps(value)))):
            for color in colors:
                with self.subTest(way=name, color=color):
                    result = make_copy([color])[0]
                    self.assertEqual(result, color)
                    self.assertEqual(repr(result), repr(color))
                    self.assertEqual(result.convert_to(IndependentSpace.XYZ), color.convert_to(IndependentSpace.XYZ))
                    with self.assertRaises(AttributeError):
                        result.values = (0.0, 0.0, 0.0)

    def test_conversions(self):
        """Test convert_to against the converters"""
        S, I = ColorSpace, IndependentSpace
        color = Color("ff8040")
        expected = RGB_to_RGB("ff8040", source=S.SRGB, target=S.DISPLAY_P3, output=RGBOut.NORMALIZED)
        self.assertEqual(color.convert_to(S.DISPLAY_P3).values, expected)
        # L*a*b* keeps sRGB's D65 white unless asked otherwise
        self.assertTrue(all_close(color.convert_to(I.LAB).values, RGB_to_Lab("ff8040", white=Illuminant.D65),
                                  1e-12))
        self.assertTrue(all_close(color.convert_to(I.LAB, white=Illuminant.ICC_D50).values,
                                  RGB_to_Lab("ff8040"), 1e-12))
        self.assertTrue(all_close(color.convert_to(I.OKLCH).values, RGB_to_OkLCh("ff8040"), 1e-12))
        self.assertTrue(all_close(color.convert_to(I.YXY).values, RGB_to_Yxy("ff8040", output=ScaleOut.NORMALIZED),
                                  1e-12))
        # A polar form converts directly
        lab = Color(50, 10, 20, space=I.LAB)
        self.assertEqual(lab.convert_to(I.LCHAB).values, Lab_to_LChab(50, 10, 20))
        self.assertIs(lab.convert_to(I.LAB), lab)
        # Every space and back to the same hex
        for space in (*I, S.DISPLAY_P3, S.REC_2020, S.ACESCCT):
            with self.subTest(space=space):
                self.assertEqual(color.convert_to(space).convert_to(S.SRGB).get_hex(), "#ff8040")

    def test_conversions_between_whites(self):
        """Test that a color comes back to RGB from another white as the converters give it, with white exact"""
        S, I = ColorSpace, IndependentSpace
        lab = Color(50, 10, 20, space=I.LAB)
        self.assertEqual(lab.convert_to(S.SRGB).values, Lab_to_RGB(50, 10, 20, output=RGBOut.NORMALIZED))
        oklab = Color(0.5, 0.1, 0.05, space=I.OKLAB)
        self.assertEqual(oklab.convert_to(S.SRGB).values, Oklab_to_RGB(0.5, 0.1, 0.05, output=RGBOut.NORMALIZED))
        # D55 is the illuminant of none of these spaces. At its own, a space has its xy white, a little off
        # the illuminant's.
        D55 = Illuminant.D55
        for space in (S.SRGB, S.PROPHOTO, S.ACESCG, S.NTSC_1953):
            for observer in Observer:
                with self.subTest(space=space, observer=observer):
                    white = Color(100, 0, 0, space=I.LAB, white=D55, observer=observer)
                    values = white.convert_to(space, gamut=Gamut.KEEP).values
                    self.assertTrue(all_close(values, (1, 1, 1), 1e-12))
                    self.assertTrue(white.is_in_gamut(space))
                    color = Color("ff8040", space=space)
                    back = color.convert_to(I.LAB, white=D55, observer=observer).convert_to(space)
                    self.assertTrue(all_close(back.values, color.values, 1e-12))
                    # The white of an RGB color space is in the gamut of the others too
                    self.assertTrue(Color("ffffff", space=space).is_in_gamut(S.DISPLAY_P3))

    def test_outputs(self):
        """Test the output methods against the converters"""
        color = Color("ff8040")
        self.assertEqual(color.get_hex(), "#ff8040")
        self.assertEqual(color.get_hex(depth=10, pound=False), RGB_to_Hex(color.values, depth=10, pound=False))
        self.assertEqual(color.get_RGB(output=RGBOut.HEX), "ff8040")
        cases = ((color.get_HSL, RGB_to_HSL), (color.get_HLS, RGB_to_HLS), (color.get_HSV, RGB_to_HSV),
                 (color.get_HSI, RGB_to_HSI), (color.get_HSP, RGB_to_HSP), (color.get_HCL, RGB_to_HCL),
                 (color.get_IHLS, RGB_to_IHLS), (color.get_CMYK_approx, RGB_to_CMYK_approx),
                 (color.get_YCbCr, RGB_to_YCbCr))
        for method, function in cases:
            with self.subTest(method=method.__name__):
                self.assertEqual(method(), function("ff8040"))
        outside = Color(1.2, 0.5, 0.0)
        with self.assertRaises(ValueError):
            outside.get_hex()
        # A white that is outside the range only by float noise rounds to a code, but the hue models refuse it
        white = Color(0.95047, 1.0, 1.08883, space=IndependentSpace.XYZ).convert_to(ColorSpace.SRGB, gamut=Gamut.KEEP)
        self.assertGreater(white.values[0], 1)
        self.assertEqual((white.get_hex(), white.get_hex(pound=False, alpha=True)), ("#ffffff", "ffffffff"))
        self.assertEqual(white.get_hex(pound=False), white.get_RGB(output=RGBOut.HEX))
        with self.assertRaises(ValueError):
            white.get_hex(depth=16)
        with self.assertRaises(ValueError):
            white.get_HSL()
        for inside in (white.map_into_gamut(), white.convert_to(ColorSpace.SRGB)):
            self.assertEqual(inside.get_HSL()[2], 100)

    def test_color_functions(self):
        """Test the methods of the measure, adjust, mixing and schemes functions against the functions"""
        color, blue = Color("ff8040"), Color("0000ff")
        self.assertEqual(color.get_hue(), get_hue("ff8040"))
        self.assertEqual(color.get_color_brightness(), get_color_brightness("ff8040"))
        self.assertEqual(color.saturate(20).get_hex(pound=False), saturate("ff8040", value=20))
        self.assertEqual(color.desaturate(20).get_hex(pound=False), desaturate("ff8040", value=20))
        self.assertEqual(color.change_color_brightness(20).get_hex(pound=False),
                         change_color_brightness("ff8040", value=20))
        self.assertEqual(color.halve_color().get_hex(pound=False), halve_color("ff8040"))
        self.assertEqual(color.get_complementary_color().get_hex(pound=False), get_complementary_color("ff8040"))
        for method, function in ((color.make_triadic_scheme, make_triadic_scheme),
                                 (color.make_tetradic_scheme, make_tetradic_scheme)):
            with self.subTest(method=method.__name__):
                self.assertEqual([i.get_hex(pound=False) for i in method()], function("ff8040"))
        self.assertEqual([i.get_hex(pound=False) for i in color.make_monochrome_scheme(seed=3)],
                         make_monochrome_scheme("ff8040", seed=3))
        self.assertEqual([i.get_hex(pound=False) for i in color.make_analogous_scheme(seed=3)],
                         make_analogous_scheme("ff8040", seed=3))
        self.assertEqual(color.interpolate_color(blue, 0.25).get_hex(pound=False),
                         interpolate_color("ff8040", "0000ff", factor=0.25))
        # The other color is converted to this color's space first
        p3_blue = blue.convert_to(ColorSpace.DISPLAY_P3)
        self.assertEqual(color.interpolate_color(p3_blue, 0.25).get_hex(), color.interpolate_color(blue, 0.25).get_hex())
        self.assertEqual([i.get_hex(pound=False) for i in color.make_spaced_monochrome_scheme()],
                         make_spaced_monochrome_scheme("ff8040"))
        self.assertEqual(color.get_WebSafe_color().get_hex(pound=False), RGB_to_WebSafe("ff8040", output=RGBOut.HEX))

    def test_other_colors(self):
        """Test the methods that take other colors, in every form they take them"""
        color = Color("ff8040")
        # A Color, a hex string and R, G, B values give the same color
        for other in (Color("0000ff"), Color("0000ff").convert_to(ColorSpace.DISPLAY_P3), "#0000ff", (0, 0, 255),
                      [0.0, 0.0, 1.0], numpy.array((0.0, 0.0, 1.0)), numpy.array((0, 0, 255))):
            with self.subTest(other=other):
                self.assertEqual(color.interpolate_color(other, 0.25).get_hex(pound=False),
                                 interpolate_color("ff8040", "0000ff", factor=0.25))
        self.assertEqual([i.get_hex(pound=False) for i in color.get_gradient("00ff00", (0, 0, 255), steps=3)],
                         get_gradient("ff8040", "00ff00", "0000ff", steps=3))
        self.assertEqual(color.get_gradient("0000ff")[0], color)
        self.assertEqual(color.get_mean_color("00ff00", Color("0000ff"), space=MixSpace.LAB).get_hex(pound=False),
                         get_mean_color("ff8040", "00ff00", "0000ff", space=MixSpace.LAB))
        options = {"space": MixSpace.OKLCH, "gamut": Gamut.MAP, "mapping": GamutMapping.RAY_TRACE}
        self.assertEqual(color.get_mean_color("00ff00", **options).get_hex(pound=False),
                         get_mean_color("ff8040", "00ff00", **options))
        options["hue_method"] = HueInterpolation.LONGER
        self.assertEqual(color.interpolate_color("0000ff", 0.25, **options).get_hex(pound=False),
                         interpolate_color("ff8040", "0000ff", 0.25, **options))
        self.assertEqual([i.get_hex(pound=False) for i in color.get_gradient("0000ff", **options)],
                         get_gradient("ff8040", "0000ff", **options))
        # Values are read in this color's color space and bit depth
        p3 = Color(1023, 0, 0, space=ColorSpace.DISPLAY_P3, depth=10)
        self.assertEqual(p3.interpolate_color((0, 0, 1023)).values,
                         interpolate_color((1023, 0, 0), (0, 0, 1023), depth=10, output=RGBOut.NORMALIZED))
        lab = Color(50, 10, 20, space=IndependentSpace.LAB)
        self.assertEqual(lab.get_DeltaE2000((50, 10, 25)), get_DeltaE2000((50, 10, 20), (50, 10, 25)))
        with self.assertRaises(TypeError):
            color.interpolate_color(255)
        with self.assertRaises(ValueError):
            color.get_gradient()

    def test_alpha(self):
        """Test the forms of the alpha, and the methods that keep it, mix it or composite with it"""
        color = Color("ff804080")
        self.assertEqual(color.alpha, 128 / 255)
        for same in (Color(255, 128, 64, 128), Color((255, 128, 64, 128)), Color("ff8040", alpha=128 / 255)):
            with self.subTest(same=same):
                self.assertEqual(same, color)
        self.assertEqual(Color(1.0, 0.5, 0.25, 0.5).alpha, 0.5)
        self.assertEqual(Color("3ff2001000ff", depth=10).alpha, 255 / 1023)
        self.assertNotEqual(color, Color("ff8040"))
        self.assertEqual(Color("ff8040").alpha, 1.0)
        for error, values, arguments in ((TypeError, ("ff804080",), {"alpha": 0.5}),
                                         (TypeError, ((255, 128, 64, 0.5),), {}),
                                         (ValueError, ((255, 128, 64, 256),), {}),
                                         (ValueError, ("ff8040",), {"alpha": 1.5})):
            with self.subTest(values=values, arguments=arguments), self.assertRaises(error):
                Color(*values, **arguments)
        # The outputs, and the methods that keep it
        self.assertEqual(color.get_hex(alpha=True), "#ff804080")
        self.assertEqual(color.get_hex(), "#ff8040")
        self.assertEqual(color.get_RGB(alpha=True), (255, 128, 64, 128))
        self.assertEqual(color.get_RGB(output=RGBOut.NORMALIZED, alpha=True), (*color.values, color.alpha))
        self.assertEqual(color.convert_to(IndependentSpace.LAB).alpha, color.alpha)
        self.assertEqual(color.saturate(10).alpha, color.alpha)
        # The methods that mix or composite it
        self.assertEqual(color.composite_colors("ffffff").get_hex(pound=False, alpha=True),
                         composite_colors("ff804080", "ffffff"))
        self.assertEqual(color.interpolate_color_with_alpha((0, 0, 255, 0), 0.25).get_hex(pound=False, alpha=True),
                         interpolate_color_with_alpha("ff804080", "0000ff00", factor=0.25))
        self.assertAlmostEqual(color.interpolate_color("0000ff", 0.25).alpha, 0.75 * color.alpha + 0.25, places=15)
        self.assertEqual([i.alpha for i in Color("ff804000").get_gradient("0000ffff", steps=3)],
                         [0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertEqual(Color("ff804000").get_mean_color("0000ffff").alpha, 0.5)

    def test_from_models(self):
        """Test the constructors from other color models against the converters"""
        cases = ((Color.from_HSL, HSL_to_RGB, RGB_to_HSL), (Color.from_HLS, HLS_to_RGB, RGB_to_HLS),
                 (Color.from_HSV, HSV_to_RGB, RGB_to_HSV), (Color.from_HSI, HSI_to_RGB, RGB_to_HSI),
                 (Color.from_HSP, HSP_to_RGB, RGB_to_HSP), (Color.from_HCL, HCL_to_RGB, RGB_to_HCL),
                 (Color.from_IHLS, IHLS_to_RGB, RGB_to_IHLS),
                 (Color.from_CMYK_approx, CMYK_to_RGB_approx, RGB_to_CMYK_approx),
                 (Color.from_YCbCr, YCbCr_to_RGB, RGB_to_YCbCr))
        for constructor, to_RGB, from_RGB in cases:
            values = from_RGB("ff8040")
            with self.subTest(constructor=constructor.__name__):
                self.assertEqual(constructor(*values).values, to_RGB(*values, output=RGBOut.NORMALIZED))
        p3 = Color.from_HSL(20, 100, 50, space=ColorSpace.DISPLAY_P3, alpha=0.5)
        self.assertEqual((p3.space, p3.alpha), (ColorSpace.DISPLAY_P3, 0.5))
        ten_bit = Color.from_YCbCr(500, 400, 600, depth=10)
        self.assertEqual(ten_bit.values, YCbCr_to_RGB(500, 400, 600, depth=10, output=RGBOut.NORMALIZED))
        self.assertEqual(ten_bit.depth, 10)
        # C and L of HCL are on the scale of the depth too
        ten_bit = Color.from_HCL(28, 400, 500, depth=10)
        self.assertEqual(ten_bit.values, HCL_to_RGB(28, 400, 500, depth=10, output=RGBOut.NORMALIZED))
        self.assertEqual(ten_bit.get_HCL(), RGB_to_HCL(ten_bit.values, depth=10))
        self.assertEqual(ten_bit.get_HCL(), (28, 400, 500))
        # DCDM
        color = Color("ff8040")
        XYZ = RGB_to_XYZ("ff8040", white=Illuminant.D65, output=ScaleOut.NORMALIZED)
        self.assertEqual(color.get_DCDM(), XYZ_to_DCDM(XYZ, big_float=False))
        self.assertEqual(Color.from_DCDM(3031, 2704, 1594).values,
                         DCDM_to_XYZ(3031, 2704, 1594, output=ScaleOut.NORMALIZED))
        self.assertEqual(Color.from_DCDM(color.get_DCDM()).convert_to(ColorSpace.SRGB).get_hex(), "#ff8040")

    def test_default_alpha(self):
        """Test that the colors from the values of other color models are opaque when no alpha is given"""
        converters = [name for name in vars(Color) if name.startswith("from_")]
        self.assertIn("from_HSL", converters)
        for name in converters:
            values = (20, 30, 40, 10) if "CMYK" in name else (20, 30, 40)
            with self.subTest(method=name):
                self.assertEqual(getattr(Color, name)(values).alpha, 1)
                self.assertEqual(getattr(Color, name)(values, alpha=0.5).alpha, 0.5)

    def test_profiles(self):
        """Test the inks of a press from a color, and a color from the inks"""
        press, P3 = make_press_profile(), ColorSpace.DISPLAY_P3
        options = {"intent": ICCRenderingIntent.ABSOLUTE_COLORIMETRIC}
        for arguments in ({}, options, {"black_point_compensation": False}):
            with self.subTest(arguments=arguments):
                self.assertEqual(Color("c8785a", space=P3).get_CMYK(press, **arguments),
                                 RGB_to_CMYK("c8785a", profile=press, color_space=P3, **arguments))
                color = Color.from_CMYK(30, 40, 35, 0, profile=press, space=P3, alpha=0.5, **arguments)
                self.assertEqual(color.values, CMYK_to_RGB(30, 40, 35, 0, profile=press, color_space=P3,
                                                           output=RGBOut.NORMALIZED, **arguments))
                self.assertEqual((color.space, color.alpha), (P3, 0.5))
        # The options and the depth of the color
        arguments = {"depth": 10, "options": {"EI": 1600}}
        LogC3 = Color(600, 500, 400, space=ColorSpace.ARRI_WIDE_GAMUT_3, **arguments)
        inks = LogC3.get_CMYK(press, output=ScaleOut.NORMALIZED)
        self.assertEqual(inks, RGB_to_CMYK(600, 500, 400, profile=press, color_space=LogC3.space,
                                           output=ScaleOut.NORMALIZED, **arguments))
        color = Color.from_CMYK(inks, profile=press, space=LogC3.space, **arguments)
        self.assertEqual((color.depth, color.options), (10, {"EI": 1600}))
        self.assertEqual(color.values, CMYK_to_RGB(inks, profile=press, color_space=LogC3.space,
                                                   output=RGBOut.NORMALIZED, **arguments))
        # S-Log changes with the depth
        arguments = {"depth": 12, "output": ScaleOut.DIRECT}
        color = Color(2000, 1900, 1800, space=ColorSpace.S_GAMUT, depth=12)
        self.assertEqual(color.get_CMYK(press, output=ScaleOut.DIRECT),
                         RGB_to_CMYK(2000, 1900, 1800, profile=press, color_space=ColorSpace.S_GAMUT, **arguments))
        color = Color.from_CMYK(30, 40, 35, 0, profile=press, space=ColorSpace.S_GAMUT, depth=12)
        self.assertEqual(color.values, CMYK_to_RGB(30, 40, 35, 0, profile=press, color_space=ColorSpace.S_GAMUT,
                                                   depth=12, output=RGBOut.NORMALIZED))
        # Colors that aren't RGB, and RGB colors outside the gamut
        lab = Color(60, 10, 5, space=IndependentSpace.LAB)
        self.assertEqual(lab.get_CMYK(press), Lab_to_CMYK(60, 10, 5, profile=press))
        for space, white in ((IndependentSpace.XYZ, Illuminant.D65), (IndependentSpace.LUV, Illuminant.A)):
            self.assertEqual(lab.convert_to(space, white=white).get_CMYK(press), lab.get_CMYK(press))
        self.assertEqual(Color(1.2, 0.5, 0.0).get_CMYK(press), RGB_to_CMYK(1.2, 0.5, 0.0, profile=press))
        with self.assertRaises(ValueError):
            Color(60, 10, 5, space=IndependentSpace.LAB, observer=Observer.DEG_10).get_CMYK(press)
        with self.assertRaises(TypeError):
            Color.from_CMYK(30, 40, 35, 0, profile=press, space=IndependentSpace.LAB)

    def test_simulate_print(self):
        """Test a simulated print of RGB colors against the function, and of other colors against the conversions to \
            the inks and back"""
        press, LAB = make_press_profile(), IndependentSpace.LAB
        absolute = {"intent": ICCRenderingIntent.ABSOLUTE_COLORIMETRIC}
        views = (({}, {"black_point_compensation": False}), ({"simulate_black_ink": False}, {}),
                 ({"simulate_paper_color": True}, absolute))
        for (view, back), to_inks in product(views, ({}, absolute, {"black_point_compensation": False})):
            with self.subTest(view=view, to_inks=to_inks):
                for values, options in (((0.1, 0.4, 0.9), {"space": ColorSpace.DISPLAY_P3, "alpha": 0.5}),
                                        ((600, 500, 400), {"space": ColorSpace.ARRI_WIDE_GAMUT_3, "depth": 10,
                                                           "options": {"EI": 1600}}),
                                        ((2000, 1900, 1800), {"space": ColorSpace.S_GAMUT, "depth": 12}),
                                        ((1.2, 0.5, 0.0), {})):
                    color = Color(values, **options)
                    printed = color.simulate_print(press, **view, **to_inks)
                    self.assertEqual(printed.values, simulate_print(
                        color.values, profile=press, color_space=color.space, depth=color.depth, options=color.options,
                        output=RGBOut.NORMALIZED, **view, **to_inks))
                    self.assertEqual((printed.space, printed.depth, printed.options, printed.alpha),
                                     (color.space, color.depth, color.options, color.alpha))
                lab = Color(40, 50, -60, space=LAB, alpha=0.5)
                printed = lab.simulate_print(press, **view, **to_inks)
                inks = Lab_to_CMYK(lab.values, profile=press, output=ScaleOut.NORMALIZED, **to_inks)
                self.assertTrue(all_close(printed.values, CMYK_to_Lab(inks, profile=press, **back), 1e-9))
                self.assertEqual((printed.space, printed.white, printed.alpha), (LAB, lab.white, 0.5))
                # The same color in another color space and white
                for space, white in ((IndependentSpace.XYZ, Illuminant.D65), (IndependentSpace.LUV, Illuminant.A),
                                     (IndependentSpace.OKLCH, None)):
                    other = lab.convert_to(space, white=white).simulate_print(press, **view, **to_inks)
                    self.assertEqual((other.space, other.alpha), (space, 0.5))
                    self.assertEqual(other.white, white or Illuminant.CSS_D65)
                    self.assertTrue(all_close(other.convert_to(LAB, white=lab.white).values, printed.values, 1e-6))
        # The color's own settings
        settings_ = {"matrix_source": MatrixSource.PUBLISHED}
        printed = Color("c86432", settings=settings_).simulate_print(press)
        with settings(**settings_):
            self.assertEqual(printed.values, simulate_print("c86432", profile=press, output=RGBOut.NORMALIZED))
        self.assertEqual(printed.settings, settings_)
        for color in (Color("c86432"), Color(60, 10, 5, space=LAB)):
            with self.assertRaises(TypeError):
                color.simulate_print(press, intent="perceptual")
            with self.assertRaises(ValueError):
                color.simulate_print(make_link_profile())
            with self.assertRaises(OSError):
                color.simulate_print(Path("missing.icc"))
        with self.assertRaises(ValueError):
            Color(60, 10, 5, space=LAB, observer=Observer.DEG_10).simulate_print(press)

    def test_is_printable(self):
        """Test the check for printable colors, in any color space and with imaginary colors off"""
        press, LAB = make_press_profile(), IndependentSpace.LAB
        for color in (Color("c86432"), Color("0000ff"), Color(600, 500, 400, space=ColorSpace.ARRI_WIDE_GAMUT_3, depth=10,
                                                             options={"EI": 1600})):
            for arguments in ({}, {"profile": press}, {"tolerance": 30}):
                with self.subTest(color=color, arguments=bool(arguments)):
                    expected = is_printable(color.values, color_space=color.space, depth=color.depth,
                                            options=color.options, **arguments)
                    self.assertIs(color.is_printable(**arguments), expected)
                    self.assertIs(color.convert_to(LAB).is_printable(**arguments), expected)
                    self.assertIs(color.convert_to(IndependentSpace.OKLCH).is_printable(**arguments), expected)
        imaginary = Color(50, -120, 120, space=LAB)
        for method in ("is_printable", "simulate_print", "get_CMYK"):
            with self.subTest(method=method):
                getattr(imaginary, method)()
                with self.assertRaises(ValueError):
                    getattr(imaginary.change_settings(allow_imaginary_colors=False), method)()
                getattr(Color("c86432", settings={"allow_imaginary_colors": False}).convert_to(LAB), method)()
        for error, color, wrong in ((ValueError, Color(50, 0, 0, space=LAB), {"tolerance": -1}),
                                    (TypeError, Color(50, 0, 0, space=LAB), {"profile": None}),
                                    (ValueError, Color(50, 0, 0, space=LAB, observer=Observer.DEG_10), {})):
            with self.subTest(wrong=wrong), self.assertRaises(error):
                color.is_printable(**wrong)

    def test_gamut_of_prints(self):
        """Test that the printed colors outside the color space can be kept and mapped"""
        outside = Color.from_CMYK(100, 0, 0, 0, gamut=Gamut.KEEP)
        self.assertLess(outside.values[0], 0)
        for arguments in ({"gamut": Gamut.CLIP}, {"gamut": Gamut.KEEP},
                          *({"gamut": Gamut.MAP, "mapping": mapping} for mapping in GamutMapping)):
            with self.subTest(**arguments):
                color = Color.from_CMYK(100, 0, 0, 0, **arguments)
                self.assertEqual(color.values, CMYK_to_RGB(100, 0, 0, 0, **arguments, output=RGBOut.NORMALIZED))
                self.assertEqual(outside.simulate_print(**arguments).values,
                                 simulate_print(outside.values, **arguments, output=RGBOut.NORMALIZED))

    def test_differences_and_gamut(self):
        """Test the color differences and the gamut methods"""
        color, other = Color("ff8040"), Color("ff8a40")
        lab1, lab2 = RGB_to_Lab("ff8040", white=Illuminant.D65), RGB_to_Lab("ff8a40", white=Illuminant.D65)
        self.assertAlmostEqual(color.get_DeltaE2000(other), get_DeltaE2000(lab1, lab2), places=12)
        self.assertAlmostEqual(color.get_DeltaE_OK(other), get_DeltaE_OK(RGB_to_Oklab("ff8040"),
                                                                          RGB_to_Oklab("ff8a40")), places=12)
        self.assertLess(color.get_DeltaE2000(color.convert_to(IndependentSpace.LUV)), 1e-9)
        # The color itself is the reference
        for name, options in (("get_DeltaE1994", {"kL": 2, "kC": 1.5, "kH": 3}), ("get_DeltaE1976", {}),
                              ("get_DeltaE_CMC", {"weights": CMCWeights.PERCEPTIBILITY})):
            with self.subTest(method=name):
                method, function = getattr(color, name), getattr(colorimetry, name)
                self.assertAlmostEqual(method(other), function(lab1, lab2), places=12)
                self.assertAlmostEqual(method("ff8a40", **options), function(lab1, lab2, **options), places=12)
        green = Color(0.0, 1.0, 0.0, space=ColorSpace.REC_2020)
        self.assertFalse(green.is_in_gamut(ColorSpace.SRGB))
        self.assertTrue(green.is_in_gamut(ColorSpace.REC_2020))
        kept = green.convert_to(ColorSpace.SRGB, gamut=Gamut.KEEP)
        self.assertEqual(kept.map_into_gamut().values, map_into_gamut(kept.values, output=RGBOut.NORMALIZED))
        L, _, h = color.convert_to(IndependentSpace.OKLCH).values
        self.assertEqual(color.get_max_chroma(ColorSpace.DISPLAY_P3),
                         get_max_chroma(L, h, color_space=ColorSpace.DISPLAY_P3))
        luv = RGB_to_Luv("ff8040", white=Illuminant.D65)
        self.assertAlmostEqual(color.get_Luv_saturation(), get_Luv_saturation(luv), places=12)

    def test_settings(self):
        """Test that a color's own settings hold only inside its methods and pass to the colors they return"""
        color = Color("ff8040", settings={"matrix_source": MatrixSource.PUBLISHED})
        with settings(matrix_source=MatrixSource.PUBLISHED):
            expected = Color("ff8040").convert_to(IndependentSpace.LAB).values
        self.assertEqual(color.convert_to(IndependentSpace.LAB).values, expected)
        self.assertNotEqual(Color("ff8040").convert_to(IndependentSpace.LAB).values, expected)
        self.assertIs(settings.matrix_source, MatrixSource.CALCULATED_XY_WHITE)
        self.assertEqual(color.saturate(10).settings, {"matrix_source": MatrixSource.PUBLISHED})
        self.assertEqual(color.change_settings(matrix_source=None).settings, {})
