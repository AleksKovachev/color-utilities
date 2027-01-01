"""Tests for the conversions of `colorimetry` with ICC profiles, and for the kernels that prepare and keep them"""
# pylint: disable=invalid-name, no-value-for-parameter
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from color_utilities import (CMYK_to_RGB, Color, ColorModel, ColorSpace, convert, Gamut, GamutMapping,
                             ICCRenderingIntent, IndependentSpace, LStarOut, MatrixSource, RGB_to_CMYK,
                             RGB_to_Lab, RGBOut, ScaleOut, settings)
from color_utilities._kernels import icc_conversions
from color_utilities.colorimetry import (CMYK_to_Lab, Lab_to_CMYK, RGB_to_RGB, convert_with_device_link,
                                         convert_with_profiles, get_named_colors, get_named_device_colors, get_profile_info,
                                         is_printable, simulate_print)
from color_utilities.data.constants import DEFAULT_CMYK_PROFILE

from .helpers import all_close
from .icc_profiles import (make_curve, make_link_profile, make_lut, make_named_colors, make_press_profile, make_profile,
                           make_spot_profile, make_xyz, print_inks)

PRESS, LINK, SPOT = make_press_profile(), make_link_profile(), make_spot_profile()
LAB, SRGB = IndependentSpace.LAB, ColorSpace.SRGB
LINE = (0, 65535)
ABSOLUTE = ICCRenderingIntent.ABSOLUTE_COLORIMETRIC
PERCEPTUAL = ICCRenderingIntent.PERCEPTUAL


def make_abstract_profile(top: int) -> bytes:
    """Builds an Abstract profile that multiplies L* by top / 65535"""
    corners = [i * 65535 for corner in product((0, 1), repeat=3) for i in corner]
    return make_profile({"A2B0": make_lut(2, 2, [LINE] * 3, corners, [(0, top), LINE, LINE])}, "abst", "Lab")


class TestICCConversions(unittest.TestCase):
    """Tests for the conversions between profiles and color spaces, DeviceLink and NamedColor profiles"""

    def assert_color(self, color, expected, delta: float) -> None:
        """Checks that a color has the expected values"""
        self.assertTrue(all_close(color, expected, delta), (color, expected))

    def test_Lab(self):
        """Test L*a*b* values of known inks, the way back, and the options"""
        for CMYK in ((0.0, 0.0, 0.0, 0.0), (0.3, 0.4, 0.35, 0.0), (0.1, 0.2, 0.3, 0.5), (1.0, 1.0, 1.0, 1.0)):
            with self.subTest(CMYK=CMYK):
                Lab = CMYK_to_Lab(CMYK, profile=PRESS, black_point_compensation=False)
                self.assert_color(Lab, print_inks(*CMYK), 0.01)
        inks = 0.3, 0.4, 0.35, 0.0
        result = Lab_to_CMYK(print_inks(*inks), profile=PRESS, black_point_compensation=False, output=ScaleOut.NORMALIZED)
        self.assert_color(result, inks, 1e-3)
        # With the compensation, the black of the press, L* = 10, is L* = 0
        self.assert_color(CMYK_to_Lab(100, 100, 100, 100, profile=PRESS), (0, 0, 0), 0.01)
        self.assertEqual(Lab_to_CMYK(0, 0, 0, profile=PRESS), (100, 100, 100, 50))
        self.assertEqual(Lab_to_CMYK(100, 0, 0, profile=PRESS), (0, 0, 0, 0))
        # The values of the profile don't change, not even those that no color has
        green = make_profile({"A2B0": make_lut(2, 2, [LINE] * 4, (0, 0x6000, 0x8000) * 16, [LINE] * 3)}, version=(2, 0))
        self.assert_color(CMYK_to_Lab(0, 0, 0, 0, profile=green, black_point_compensation=False), (0, -32, 0), 1e-9)
        # The absolute intent gives the color of the paper
        Lab = CMYK_to_Lab(0, 0, 0, 0, profile=PRESS, intent=ABSOLUTE)
        self.assertAlmostEqual(Lab[0], 116 * 0.85 ** (1 / 3) - 16, delta=0.01)
        self.assertEqual(CMYK_to_Lab(30, 40, 35, 0, profile=PRESS, output=LStarOut.ROUND),
                         tuple(round(i) for i in CMYK_to_Lab(30, 40, 35, 0, profile=PRESS)))

    def test_same_results(self):
        """Test that the general function gives the results of the ones for CMYK"""
        for options in ({}, {"black_point_compensation": False}, {"intent": ABSOLUTE}):
            with self.subTest(options=options):
                self.assertEqual(convert_with_profiles("c8785a", source=SRGB, target=PRESS, **options),
                                 RGB_to_CMYK("c8785a", profile=PRESS, **options))
                self.assertEqual(convert_with_profiles(30, 40, 35, 0, source=PRESS, target=SRGB, **options),
                                 CMYK_to_RGB(30, 40, 35, 0, profile=PRESS, **options))
                self.assertEqual(convert_with_profiles(60, 10, 5, source=LAB, target=PRESS, **options),
                                 Lab_to_CMYK(60, 10, 5, profile=PRESS, **options))
                self.assertEqual(convert_with_profiles(30, 40, 35, 0, source=PRESS, target=LAB, **options),
                                 CMYK_to_Lab(30, 40, 35, 0, profile=PRESS, **options))

    def test_other_profiles(self):
        """Test profiles of other color spaces, and the formats of their colors"""
        gray = make_profile({"kTRC": make_curve(512)}, "mntr", "GRAY", "XYZ")
        self.assertEqual(convert_with_profiles("ffffff", source=SRGB, target=gray), (100,))
        half = convert_with_profiles(0.5, source=gray, target=LAB)
        self.assert_color(half, (116 * 0.25 ** (1 / 3) - 16, 0, 0), 1e-9)
        self.assertEqual(convert_with_profiles([50], source=gray, target=gray), (50,))
        inks = make_profile({"A2B0": make_lut(2, 2, [LINE] * 6, [0xFF00, 0x8000, 0x8000] * 64, [LINE] * 3)},
                            color_space="6CLR", version=(2, 0))
        self.assert_color(convert_with_profiles((0, 20, 40, 60, 80, 100), source=inks, target=LAB), (100, 0, 0), 1e-9)
        with self.assertRaisesRegex(ValueError, "6CLR colors must be 6 values, got 3"):
            convert_with_profiles(1, 2, 3, source=inks, target=LAB)
        # A profile whose colors are L*a*b* or X, Y, Z
        for space, color in (("Lab", (50.0, 20.0, -30.0)), ("XYZ", (20.25, 30.5, 40.75))):
            with self.subTest(space=space):
                corners = [i * 65535 for corner in product((0, 1), repeat=3) for i in corner]
                link = make_profile({"A2B0": make_lut(2, 2, [LINE] * 3, corners, [LINE] * 3)}, "link", space, space,
                                    version=(2, 0))
                self.assert_color(convert_with_device_link(color, profile=link), color, 1e-9)

    def test_monitor(self):
        """Test that a profile with the matrix and the curve of a color space gives what the color space gives"""
        columns = zip(*((0.6097559, 0.2052401, 0.1492240), (0.3111242, 0.6256560, 0.0632197),
                        (0.0194811, 0.0608902, 0.7448387)))
        tags = {f"{channel}XYZ": make_xyz(*column) for channel, column in zip("rgb", columns)}
        tags |= {f"{channel}TRC": make_curve(563) for channel in "rgb"}
        Adobe_RGB = make_profile(tags, "mntr", "RGB", "XYZ", version=(2, 1))
        for color in ((200, 100, 50), (0, 0, 0), (128, 128, 128)):
            with self.subTest(color=color):
                expected = RGB_to_RGB(color, source=SRGB, target=ColorSpace.ADOBE_RGB, output=RGBOut.DIRECT)
                result = convert_with_profiles(color, source=SRGB, target=Adobe_RGB, output=RGBOut.DIRECT)
                self.assert_color(result, expected, 0.05)
        codes = convert_with_profiles("c86432", source=SRGB, target=Adobe_RGB, target_depth=10, output=RGBOut.DIRECT)
        self.assertGreater(codes[0], 255)
        with self.assertRaises(ValueError):     # A device has no values outside 0-1
            convert_with_profiles(1.2, 0.5, 0.1, source=Adobe_RGB, target=SRGB)
        self.assertEqual(convert_with_profiles(1023, 1023, 1023, source=Adobe_RGB, target=SRGB, depth=10, target_depth=8,
                                               output=RGBOut.HEX), "ffffff")

    def test_abstract_profile(self):
        """Test an Abstract profile between two others, with and without the compensation"""
        darker = make_abstract_profile(32768)
        options = {"source": LAB, "target": LAB, "black_point_compensation": False}
        self.assert_color(convert_with_profiles(60, 20, -10, abstract_profile=darker, **options), (30, 20, -10), 1e-3)
        # The change is between the two blacks: the one of the press becomes 0 first
        Lab = convert_with_profiles(30, 40, 35, 0, source=PRESS, target=LAB, abstract_profile=darker)
        expected = CMYK_to_Lab(30, 40, 35, 0, profile=PRESS)
        self.assert_color(Lab, (expected[0] / 2, *expected[1:]), 1e-3)
        unchanged = make_abstract_profile(65535)
        for source, target, color in ((PRESS, SRGB, (30, 40, 35, 0)), (SRGB, PRESS, (0, 0, 0)), (SRGB, PRESS, (90, 80, 70))):
            for compensation in (True, False):
                with self.subTest(color=color, compensation=compensation):
                    options = {"source": source, "target": target, "black_point_compensation": compensation}
                    self.assertEqual(convert_with_profiles(color, abstract_profile=unchanged, **options),
                                     convert_with_profiles(color, **options))

    def test_simulate_print(self):
        """Test a simulated print against the conversions to the inks and back, and the white and the black"""
        views = (({}, {"black_point_compensation": False}), ({"simulate_black_ink": False}, {}),
                 ({"simulate_paper_color": True}, {"intent": ABSOLUTE}),
                 ({"simulate_paper_color": True, "simulate_black_ink": False}, {"intent": ABSOLUTE}))
        colors = ((0.0, 0.0, 1.0), (0.8, 0.4, 0.2), (0.0, 0.0, 0.0))
        for (view, back), color, space in product(views, colors, (SRGB, ColorSpace.DISPLAY_P3)):
            for to_inks in ({}, {"black_point_compensation": False}, {"intent": ABSOLUTE}):
                with self.subTest(view=view, color=color, space=space, to_inks=to_inks):
                    inks = RGB_to_CMYK(color, profile=PRESS, color_space=space, output=ScaleOut.NORMALIZED, **to_inks)
                    self.assert_color(
                        simulate_print(color, profile=PRESS, color_space=space, output=RGBOut.NORMALIZED, **view, **to_inks),
                        CMYK_to_RGB(inks, profile=PRESS, color_space=space, output=RGBOut.NORMALIZED, **back), 1e-9)
        # The tables of the press have no grid point at the white
        self.assertGreaterEqual(min(simulate_print("ffffff", profile=PRESS)), 254)
        self.assertRegex(simulate_print("ffffff", profile=PRESS, output=RGBOut.HEX), "^[0-9a-f]{6}$")
        self.assertLess(max(simulate_print("ffffff", profile=PRESS, simulate_paper_color=True)), 250)
        # The inks that the profile gives for black, C, M and Y with 50% of K, print the L* 15
        self.assert_color(RGB_to_Lab(simulate_print("000000", profile=PRESS)), (15, 0, 0), 0.5)
        self.assertLess(max(simulate_print(0, 0, 0, profile=PRESS, simulate_black_ink=False)), 25)
        self.assertGreaterEqual(min(simulate_print(1023, 1023, 1023, profile=PRESS, depth=10)), 1016)
        # A printer for RGB colors, whose perceptual table to L*a*b* isn't for the simulation
        tags = {f"A2B{i}": make_lut(2, 2, [LINE] * 3, (round(L * 652.8), 0x8000, 0x8000) * 8, [LINE] * 3)
                for i, L in enumerate((30, 60))}
        tags["B2A0"] = make_lut(2, 2, [LINE] * 3, (0, 0, 0) * 8, [LINE] * 3)
        printer = make_profile(tags, color_space="RGB", version=(2, 4))
        for intent in (PERCEPTUAL, ICCRenderingIntent.RELATIVE_COLORIMETRIC):
            with self.subTest(intent=intent):
                result = simulate_print("c86432", profile=printer, intent=intent, output=RGBOut.NORMALIZED)
                self.assert_color(RGB_to_Lab(result), (60, 0, 0), 0.01)

    def test_gamut(self):
        """Test what printed colors outside the RGB color space get"""
        N, cyan = {"output": RGBOut.NORMALIZED}, (100, 0, 0, 0)
        outside = CMYK_to_RGB(cyan, gamut=Gamut.KEEP, **N)
        inks = RGB_to_CMYK(outside, output=ScaleOut.NORMALIZED)
        for arguments in ({"gamut": Gamut.CLIP}, {"gamut": Gamut.KEEP},
                          *({"gamut": Gamut.MAP, "mapping": mapping} for mapping in GamutMapping)):
            with self.subTest(**arguments):
                result = convert_with_profiles(cyan, source=DEFAULT_CMYK_PROFILE, target=SRGB, **arguments, **N)
                self.assertEqual(result, CMYK_to_RGB(cyan, **arguments, **N))
                expected = CMYK_to_RGB(inks, black_point_compensation=False, **arguments, **N)
                self.assert_color(simulate_print(outside, **arguments, **N), expected, 1e-9)
        for call in (lambda **wrong: convert_with_profiles(cyan, source=PRESS, target=SRGB, **wrong),
                     lambda **wrong: convert_with_profiles(cyan, source=PRESS, target=LAB, **wrong),
                     lambda **wrong: simulate_print("c86432", **wrong)):
            for wrong in ({"gamut": "clip"}, {"mapping": 1}):
                with self.subTest(wrong=wrong), self.assertRaises(TypeError):
                    call(**wrong)
        with self.assertRaises(ValueError):
            convert_with_profiles(cyan, source=DEFAULT_CMYK_PROFILE, target=SRGB, gamut=Gamut.KEEP)

    def test_imaginary_colors(self):
        """Test that the setting for imaginary colors holds for the conversions to inks as for the other ones"""
        imaginary, RGB = (50, -120, 120), (-0.9, 0.2, 0.1)
        calls = (lambda: Lab_to_CMYK(imaginary), lambda: convert_with_profiles(imaginary, source=LAB, target=PRESS),
                 lambda: convert(imaginary, source=LAB, target=ColorModel.CMYK), lambda: RGB_to_CMYK(RGB),
                 lambda: convert(RGB, source=SRGB, target=ColorModel.CMYK), lambda: simulate_print(RGB),
                 lambda: convert_with_profiles(RGB, source=SRGB, target=PRESS), lambda: is_printable(RGB),
                 lambda: convert(50, -150, 90, source=IndependentSpace.LUV, target=ColorModel.CMYK))
        for index, call in enumerate(calls):
            with self.subTest(index=index):
                call()
                with settings(allow_imaginary_colors=False), self.assertRaises(ValueError):
                    call()
        with settings(allow_imaginary_colors=False):
            # Real colors, and the printed ones, which aren't the user's
            self.assertEqual(Lab_to_CMYK(50, 20, -30), convert(50, 20, -30, source=LAB, target=ColorModel.CMYK))
            for space in ColorSpace:
                for color in ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
                    with self.subTest(space=space, color=color):
                        try:
                            RGB_to_Lab(color, color_space=space)
                        except ValueError:
                            with self.assertRaises(ValueError):
                                RGB_to_CMYK(color, color_space=space)
                        else:
                            RGB_to_CMYK(color, color_space=space)
            self.assertEqual(CMYK_to_RGB(100, 0, 100, 0), convert(100, 0, 100, 0, source=ColorModel.CMYK, target=SRGB))

    def test_is_printable(self):
        """Test the check with colors that are known to be printable or not"""
        printable = {"c86432": True, "808080": True, "ffffff": True, "0000ff": False, "00ff00": False, "000000": False}
        for color, expected in printable.items():
            with self.subTest(color=color):
                self.assertIs(is_printable(color), expected)
        # The colors of inks are printable, and the darkest print is the darkest printable color
        options = {"black_point_compensation": False, "gamut": Gamut.KEEP, "output": RGBOut.NORMALIZED}
        for inks, profile in product(((20, 5, 0, 0), (60, 40, 30, 20), (0, 90, 80, 0), (0, 0, 0, 60)),
                                     (DEFAULT_CMYK_PROFILE, PRESS)):
            with self.subTest(inks=inks, default=profile is DEFAULT_CMYK_PROFILE):
                printed = CMYK_to_RGB(inks, profile=profile, **options)
                self.assertTrue(is_printable(printed, profile=profile, tolerance=1))
                self.assertFalse(is_printable(tuple(1.3 - 1.6 * value for value in printed), profile=profile, tolerance=0))
        # The table of the default profile gives this pale blue inks that are more than 2 away
        pale_blue = Color(89, -9, -9, space=LAB)
        self.assertGreater(pale_blue.get_DeltaE2000(pale_blue.simulate_print()), 2.5)
        self.assertTrue(pale_blue.is_printable(tolerance=0.5))
        self.assertTrue(is_printable("0000ff", tolerance=20))
        # Another press, color space and depth
        self.assertNotEqual(is_printable("c86432", profile=PRESS, tolerance=0), is_printable("c86432"))
        self.assertFalse(is_printable(0.0, 1.0, 0.0, color_space=ColorSpace.REC_2020))
        self.assertTrue(is_printable(512, 512, 512, depth=10))
        LogC3 = {"color_space": ColorSpace.ARRI_WIDE_GAMUT_3, "depth": 10}
        self.assertNotEqual(*(is_printable(600, 600, 600, options={"EI": EI}, **LogC3) for EI in (160, 1600)))
        for error, wrong in ((ValueError, {"tolerance": -1}), (TypeError, {"tolerance": "2"}), (ValueError, {"profile": LINK}),
                             (TypeError, {"profile": None}), (TypeError, {"color_space": LAB})):
            with self.subTest(wrong=wrong), self.assertRaises(error):
                is_printable("c86432", **wrong)

    def test_profile_info(self):
        """Test what the function tells about profiles of several classes"""
        info = get_profile_info(DEFAULT_CMYK_PROFILE)
        self.assertEqual(info, {
            "description": "FOGRA39L Coated", "profile_class": "Output", "color_space": "CMYK",
            "connection_space": "Lab", "version": (2, 2), "intent": ICCRenderingIntent.RELATIVE_COLORIMETRIC,
            "inks": ("Cyan", "Magenta", "Yellow", "Black"),
            "copyright": "This profile is free of known copyright restrictions"})
        self.assertEqual(get_profile_info(Path(DEFAULT_CMYK_PROFILE)), info)
        link, spot = get_profile_info(LINK), get_profile_info(SPOT)
        self.assertEqual((link["profile_class"], link["color_space"], link["connection_space"]), ("DeviceLink", "RGB", "CMYK"))
        self.assertEqual((spot["profile_class"], spot["inks"]), ("NamedColor", ()))
        for error, wrong in ((TypeError, None), (ValueError, b"abcd"), (OSError, "missing.icc")):
            with self.subTest(wrong=wrong), self.assertRaises(error):
                get_profile_info(wrong)

    def test_transfer_options(self):
        """Test the options and the bit depths of the transfer functions of the color spaces"""
        LogC3, options = ColorSpace.ARRI_WIDE_GAMUT_3, {"EI": 1600}
        arguments = {"color_space": LogC3, "options": options, "depth": 10}
        inks = RGB_to_CMYK(600, 500, 400, profile=PRESS, **arguments)
        self.assertEqual(convert_with_profiles(600, 500, 400, source=LogC3, target=PRESS, depth=10, source_options=options),
                         inks)
        self.assertEqual(convert_with_profiles(inks, source=PRESS, target=LogC3, target_depth=10, target_options=options),
                         CMYK_to_RGB(inks, profile=PRESS, **arguments))
        inks = RGB_to_CMYK(600, 500, 400, profile=PRESS, output=ScaleOut.NORMALIZED, **arguments)
        self.assertEqual(simulate_print(600, 500, 400, profile=PRESS, **arguments),
                         CMYK_to_RGB(inks, profile=PRESS, black_point_compensation=False, **arguments))
        # S-Log changes with the depth, and each side has its own
        S_GAMUT, back = ColorSpace.S_GAMUT, {"output": RGBOut.NORMALIZED}
        self.assertEqual(convert_with_profiles(30, 40, 35, 0, source=PRESS, target=S_GAMUT, depth=10, target_depth=12, **back),
                         CMYK_to_RGB(30, 40, 35, 0, profile=PRESS, color_space=S_GAMUT, depth=12, **back))
        # Values outside 0-1 are colors outside the gamut of a color space
        color = (1.2, 0.5, -0.1)
        self.assertEqual(convert_with_profiles(color, source=SRGB, target=PRESS), RGB_to_CMYK(color, profile=PRESS))
        for wrong in ({"source_options": {"EI": 1600}}, {"target_options": {"EI": 1600}}):
            with self.subTest(wrong=wrong), self.assertRaises(TypeError):
                convert_with_profiles("c86432", source=SRGB, target=PRESS, **wrong)

    def test_device_link(self):
        """Test a DeviceLink profile from RGB to CMYK"""
        self.assertEqual(convert_with_device_link("ff8000", profile=LINK), (0, 50, 100, 0))
        self.assertEqual(convert_with_device_link(1023, 0, 0, profile=LINK, depth=10), (0, 100, 100, 0))
        result = convert_with_device_link(1.0, 0.25, 0.0, profile=LINK, output=ScaleOut.NORMALIZED)
        self.assert_color(result, (0, 0.75, 1, 0), 1e-4)
        corners = [i * 65535 for corner in product((0, 1), repeat=3) for i in corner]
        unchanged = make_profile({"A2B0": make_lut(2, 2, [LINE] * 3, corners, [LINE] * 3)}, "link", "RGB", "RGB")
        self.assertEqual(convert_with_device_link("ff0033", profile=unchanged), (255, 0, 51))
        self.assertEqual(convert_with_device_link("ff0000", profile=unchanged, target_depth=10), (1023, 0, 0))
        with self.assertRaisesRegex(TypeError, "output must be a member of ScaleOut for CMYK"):
            convert_with_device_link("ff8000", profile=LINK, output=RGBOut.HEX)

    def test_named_colors(self):
        """Test the L*a*b* values and the inks of a NamedColor profile"""
        colors = get_named_colors(SPOT)
        self.assertEqual(list(colors), ["Test Red C", "Test Blue C"])
        self.assert_color(colors["Test Red C"], (50, 60, 40), 1e-9)
        self.assert_color(colors["Test Blue C"], (25, 20, -60), 1e-9)
        self.assertEqual(get_named_colors(SPOT, output=LStarOut.ROUND)["Test Red C"], (50, 60, 40))
        self.assertLess(get_named_colors(SPOT, intent=ABSOLUTE)["Test Red C"][0], 48)
        self.assertEqual(get_named_device_colors(SPOT), {"Test Red C": (0, 100, 80, 0), "Test Blue C": (100, 80, 0, 20)})
        inks = get_named_device_colors(SPOT, output=ScaleOut.NORMALIZED)["Test Blue C"]
        self.assert_color(inks, (1, 0.8, 0, 0.2), 1e-9)
        without_inks = make_profile({"ncl2": make_named_colors("", "", ("Red", (32640, 48128, 43008), ()))}, "nmcl")
        self.assertEqual(list(get_named_colors(without_inks)), ["Red"])
        with self.assertRaisesRegex(ValueError, "no values for a device"):
            get_named_device_colors(without_inks)

    def test_wrong_arguments(self):
        """Test the errors for profiles of the wrong class, wrong sides and other wrong arguments"""
        for call in (lambda: convert_with_profiles(1, 2, 3, source=LINK, target=LAB),
                     lambda: convert_with_profiles(1, 2, 3, source=LAB, target=SPOT),
                     lambda: convert_with_profiles(1, 2, 3, source=LAB, target=LAB, abstract_profile=PRESS),
                     lambda: simulate_print(1, 2, 3, profile=LINK), lambda: simulate_print(1, 2, 3, profile=SPOT),
                     lambda: convert_with_device_link(1, 2, 3, profile=PRESS), lambda: get_named_colors(PRESS),
                     lambda: get_named_device_colors(LINK), lambda: Lab_to_CMYK(50, 0, 0, profile=LINK),
                     lambda: CMYK_to_Lab(0, 0, 0, profile=PRESS), lambda: CMYK_to_Lab(0, 0, 0, 120, profile=PRESS)):
            self.assertRaises(ValueError, call)
        for call in (lambda: convert_with_profiles(1, 2, 3, source=IndependentSpace.XYZ, target=PRESS),
                     lambda: convert_with_profiles(1, 2, 3, source=LAB, target=None),
                     lambda: convert_with_profiles(1, 2, 3, source=LAB, target=PRESS, intent="perceptual"),
                     lambda: convert_with_profiles(1, 2, 3, source=LAB, target=PRESS, output=LStarOut.ROUND),
                     lambda: simulate_print(1, 2, 3, profile=PRESS, intent="perceptual"),
                     lambda: simulate_print(1, 2, 3, profile=PRESS, color_space=LAB),
                     lambda: Lab_to_CMYK(50, 0, 0, profile=PRESS, intent=None),
                     lambda: CMYK_to_Lab(0, 0, 0, 0, profile=PRESS, intent=1),
                     lambda: get_named_colors(SPOT, intent=1), lambda: convert_with_device_link(1, 2, 3, profile=5)):
            self.assertRaises(TypeError, call)

    def test_kept_conversions(self):
        """Test that a conversion is prepared once, however the profile is given, and again for other options"""
        get_ICC_conversion = icc_conversions.get_ICC_conversion
        get_ICC_conversion.cache_clear()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "press.icc"
            path.write_bytes(PRESS)
            expected = RGB_to_CMYK("c8785a", profile=PRESS)
            for profile in (path, str(path), Path(folder) / "." / "press.icc"):
                self.assertEqual(RGB_to_CMYK("c8785a", profile=profile), expected)
        self.assertEqual(get_ICC_conversion.cache_info().misses, 2)
        RGB_to_CMYK("c8785a", profile=PRESS, black_point_compensation=False)
        self.assertEqual(get_ICC_conversion.cache_info().misses, 3)
        # The setting for the matrix of the color space counts too
        with settings(matrix_source=MatrixSource.PUBLISHED):
            result = convert_with_profiles("0000ff", source=SRGB, target=LAB)
            self.assert_color(result, RGB_to_Lab("0000ff"), 1e-9)
        self.assertNotEqual(result, convert_with_profiles("0000ff", source=SRGB, target=LAB))


if __name__ == "__main__":
    unittest.main()
