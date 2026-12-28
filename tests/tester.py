"""A tester module for all functions"""
import ast
import math
import random
import threading
import unittest
from collections.abc import Sequence
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import numpy

import color_utilities as cu
from color_utilities import *
from color_utilities._internal.inputs import check_color, check_depth, check_HSW, check_Lab, check_RGBA, check_XYZ
from color_utilities._internal.outputs import return_RGB, return_RGBA, return_scale
from color_utilities._kernels.gamut import map_gamut, get_RGB_gamut
from color_utilities.colorimetry import *
from color_utilities.data.adaptation_matrices import ADAPTATION_MATRICES, MAT_D65_10_TO_D50_2
from color_utilities.data.color_spaces import COLOR_SPACES
from color_utilities.data.constants import YCBCR_WEIGHTS
from color_utilities.data.illuminants import ILLUMINANTS
from color_utilities.research_models import *
from color_utilities.settings import Settings, SettingsBlock
from color_utilities.transfer_functions import *
from color_utilities.video import *
# Imported so the usual test command runs the comparison with the record
from .characterization import TestCharacterization  # pylint: disable=unused-import
from .constants import *


def logg(*args, level=0):
    """Logging based on level of priority"""
    if level <= LOG_LEVEL:
        print(*args)


def to_direct(color: Sequence, is_rgb: bool = False, depth: int = 8):
    """Converts normalized color to direct output type"""
    if is_rgb:
        return tuple(i * (2**depth - 1) for i in color)
    return color[0] * 360, color[1] * 100, color[2] * 100


def all_close(result: Sequence, expected: Sequence, abs_tol: float) -> bool:
    """Checks if result has the same length as expected and every value is within abs_tol of it"""
    return len(result) == len(expected) and all(
        math.isclose(i, j, abs_tol=abs_tol) for i, j in zip(result, expected))


class TestColorBrightness(unittest.TestCase):
    """Tests for the color brightness calculation methods"""

    def test_brightness_methods(self):
        """Test all brightness methods on the same color"""
        brights = [(BRIGHTNESS_VALUES[method.value - 1][0],
                    get_color_brightness(COLORS['purple']['hex'], method=method))
                    for method in BrightnessMethod]

        logg('\n'*2 + '#'*80 + '\n', level=2)
        for n, (i, k) in enumerate(brights):
            logg(f"{i}{' ' * ((len(brights[3][0]) - len(brights[n][0])) + 4)}{round(k, 3)} %", level=2)
            logg(f"{' ' * ((len(brights[3][0])) + 4)}{k/100}", level=2)
            logg("-"*80, level=2)
            with self.subTest(method=i):
                self.assertEqual(round(k, 3), BRIGHTNESS_VALUES[n][1])
                self.assertAlmostEqual(k / 100, BRIGHTNESS_VALUES[n][2], places=12)


class TestRGBConverters(unittest.TestCase):
    """Tests for the RGB <-> hex and hue model conversions

    The hue models are checked against values at full precision (FULL_PRECISION in tests/constants.py), \
    calculated without the library, to within 1e-12. Rounded values (whole degrees and percents) \
    can't give back the exact RGB color, so they're only checked where their result is known exactly."""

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

    def assert_model(self, to_model, from_model, model: str, swap: bool = False):
        """Checks an RGB <-> hue model pair against the full-precision values in every output form

        `swap` is for HLS, which has the order of HSL with S and L swapped."""
        def order(values):
            return (values[0], values[2], values[1]) if swap else tuple(values)

        for color, vals in COLORS.items():
            depth = 10 if color == "red" else 8
            full = FULL_PRECISION[color][model]
            degrees_ = vals['hsv'][0]  # The same rounded hue in every model
            with self.subTest(color=color):
                # RGB -> model: the rounded table, and the full precision in the other forms
                if model in ('hsl', 'hsv', 'hsi'):
                    self.assertEqual(to_model(vals['hex'], depth=depth), order(vals[model]))
                result = to_model(vals['rgb'], depth=depth, output=HueOut.NORMALIZED)
                self.assertTrue(all_close(result, order(full), 1e-12), result)
                result = to_model(*vals['normal'], depth=depth, output=HueOut.DIRECT)
                self.assertTrue(all_close(result, order(to_direct(full)), 1e-10), result)
                result = to_model(vals['hexp'], depth=depth, output=HueOut.HALF_NORMALIZED)
                self.assertEqual(result[0], degrees_)
                self.assertTrue(all_close(result[1:], order(full)[1:], 1e-12), result)

                # model -> RGB, from the full-precision values
                result = from_model(order(full), depth=depth, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(result, vals['normal'], 1e-12), result)
                self.assertEqual(from_model(*order(full), depth=depth), vals['rgb'])
                self.assertEqual(from_model(order(full), depth=depth, output=RGBOut.HEXP), vals['hexp'])
                result = from_model(order(full), depth=depth, output=RGBOut.DIRECT)
                self.assertTrue(all_close(result, vals['rgb'], 1e-9), result)

                # HSL -> RGB from the rounded table: whole degrees and percents give these colors
                if model == 'hsl':
                    result = from_model(*order(vals['hsl']), depth=depth, output=RGBOut.HEX)
                    self.assertEqual(result, vals['hex_expected'])

    def test_rgb_to_hsl_and_back(self):
        """Test RGB<->HSL conversion"""
        self.assert_model(RGB_to_HSL, HSL_to_RGB, 'hsl')

    def test_rgb_to_hls_and_back(self):
        """Test RGB<->HLS conversion"""
        self.assert_model(RGB_to_HLS, HLS_to_RGB, 'hsl', swap=True)

    def test_rgb_to_hsv_and_back(self):
        """Test RGB<->HSV/HSB conversion"""
        self.assert_model(RGB_to_HSV, HSV_to_RGB, 'hsv')

    def test_rgb_to_hsi_and_back(self):
        """Test RGB<->HSI conversion"""
        self.assert_model(RGB_to_HSI, HSI_to_RGB, 'hsi')

    def test_rgb_to_hsp_and_back(self):
        """Test RGB<->HSP conversion"""
        self.assert_model(RGB_to_HSP, HSP_to_RGB, 'hsp')

    def test_hsv_to_hsl_and_back(self):
        """Test HSV<->HSL conversion"""
        for color, values in COLORS.items():
            hsv, hsl = FULL_PRECISION[color]['hsv'], FULL_PRECISION[color]['hsl']
            with self.subTest(color=color):
                result = HSV_to_HSL(hsv, output=HueOut.NORMALIZED)
                self.assertTrue(all_close(result, hsl, 1e-12), result)
                result = HSL_to_HSV(*hsl, output=HueOut.NORMALIZED)
                self.assertTrue(all_close(result, hsv, 1e-12), result)
                result = HSV_to_HSL(hsv, output=HueOut.DIRECT)
                self.assertTrue(all_close(result, to_direct(hsl), 1e-10), result)
                self.assertEqual(HSL_to_HSV(hsl), values['hsv'])





# TODO: Change "check_..." to "validate..." function names. Check how to use Pydantic for the checks



class TestCMYKConverters(unittest.TestCase):
    """Tests for the RGB<->CMYK conversions"""

    def test_rgb_to_cmyk(self):
        """Test RGB->CMYK conversion"""
        self.assertEqual(RGB_to_CMYK('7838d5'), (44, 74, 0, 16))

        res = RGB_to_CMYK((151/255, 162/255,  90/255), output=ScaleOut.NORMALIZED)
        expected = (0.06790123456790118, 0.0, 0.4444444444444443, 0.3647058823529412)
        self.assertTrue(all_close(res, expected, 1e-9), res)

    def test_cmyk_to_rgb(self):
        """Test CMYK->RGB conversion"""
        self.assertEqual(CMYK_to_RGB(44, 74, 0, 16), (120, 56, 214))

        res = CMYK_to_RGB(7, 0, 44, 36, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(res, (0.5952, 0.64, 0.3584), 1e-9), res)

        self.assertEqual(CMYK_to_RGB(17, 31, 68, 12, output=RGBOut.HEX), "ba9b48")
        self.assertEqual(CMYK_to_RGB(32, 5, 52, 46, output=RGBOut.HEXP), "#5e8342")

        res = CMYK_to_RGB(0, 10, 20, 30, output=RGBOut.DIRECT)
        self.assertTrue(all_close(res, (178.5, 160.65, 142.8), 1e-9), res)


class TestXYZConverters(unittest.TestCase):
    """Tests for the RGB<->XYZ and XYZ->L*ab conversions

    The expected values are calculated independently of the library: sRGB decoding/encoding of
    IEC 61966-2-1, the RGB<->XYZ matrix calculated from its primaries and the xy white (0.3127, 0.3290),
    and Bradford adaptation to D50 (from ILLUMINANTS) starting from the white of that matrix
    (its row sums: 0.9504559, 1, 1.0890578)"""

    def test_rgb_to_xyz(self):
        """Test RGB->XYZ conversion for sRGB"""
        res = RGB_to_XYZ('7838d5', illuminant=Illuminant.D50, color_space=ColorSpace.SRGB)
        expected = (19.233534358618137, 11.047520279601853, 48.16692125219864)
        self.assertTrue(all_close(res, expected, 1e-9), res)

        res = RGB_to_XYZ(254/255, 220/255, 145/255, output=ScaleOut.DIRECT)
        expected = (71.57450814706772, 74.30297029704606, 37.36077258089662)
        self.assertTrue(all_close(res, expected, 1e-9), res)

    def test_xyz_to_rgb(self):
        """Test XYZ->RGB conversion for sRGB"""
        self.assertEqual(XYZ_to_RGB(21, 12, 64, color_space=ColorSpace.SRGB), (117, 62, 213))

        res = XYZ_to_RGB(71.57450814706772, 74.30297029704606, 37.36077258089662)
        self.assertEqual(res, (254, 220, 145))

    def test_custom_white(self):
        """Test the custom white functions against the illuminant ones and their round trip"""
        d50 = ILLUMINANTS[Observer.DEG_2][Illuminant.D50]
        res = RGB_to_XYZ_custom('7838d5', white=d50)
        self.assertEqual(res, RGB_to_XYZ('7838d5', illuminant=Illuminant.D50))
        # Any scale of the white is the same white
        self.assertTrue(all_close(RGB_to_XYZ_custom('7838d5', white=[i * 100 for i in d50]), res, 1e-12))
        self.assertEqual(XYZ_to_RGB_custom(res, white=d50), (120, 56, 213))

        d65_10 = ILLUMINANTS[Observer.DEG_10][Illuminant.D65]
        res = RGB_to_XYZ_custom('7838d5', white=d65_10, observer=Observer.DEG_10, color_space=ColorSpace.ADOBE_RGB)
        expected = RGB_to_XYZ(
            '7838d5', illuminant=Illuminant.D65, observer=Observer.DEG_10, color_space=ColorSpace.ADOBE_RGB)
        self.assertEqual(res, expected)

        # RGB white gives exactly the custom white
        res = RGB_to_XYZ_custom(255, 255, 255, white=(0.9, 1.0, 0.8), output=ScaleOut.NORMALIZED)
        self.assertTrue(all_close(res, (0.9, 1.0, 0.8), 1e-12), res)

        for white in ((0.9, 1.0), (0.9, 0, 0.8), (0.9, float("nan"), 0.8), Illuminant.D50, "D50"):
            with self.subTest(white=white), self.assertRaises((TypeError, ValueError)):
                RGB_to_XYZ_custom('7838d5', white=white)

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

    def test_enum_arguments(self):
        """Test that illuminants, observers and color spaces take only their enum members, and the aliases"""
        self.assertIs(Illuminant.F2, Illuminant.FL2)
        self.assertIs(ColorSpace.BT_709, ColorSpace.REC_709)
        self.assertIs(COLOR_SPACES[ColorSpace.ROMM_RGB], COLOR_SPACES[ColorSpace.PROPHOTO])
        with self.assertRaises(TypeError):
            RGB_to_XYZ('7838d5', illuminant="D50")
        with self.assertRaises(TypeError):
            RGB_to_XYZ('7838d5', observer=2)
        with self.assertRaises(TypeError):
            RGB_to_XYZ('7838d5', color_space="SRGB")
        with self.assertRaises(TypeError):
            RGB_to_YCbCr('7838d5', standard="ITU-R BT.601")
        # BT.470-6 has the weights of BT.601, but it's a member of its own, not an alias
        self.assertIsNot(YCbCrStandard.BT_470_6, YCbCrStandard.BT_601)
        self.assertEqual(RGB_to_YCbCr('7838d5', standard=YCbCrStandard.BT_470_6),
                         RGB_to_YCbCr('7838d5', standard=YCbCrStandard.BT_601))

    def test_10_degree_whites(self):
        """Test the 10° observer: ICC D50 and CSS D50 use the 10° D50, CSS D65 the 10° D65, the 2°-only
        whites raise"""
        res = RGB_to_XYZ('7838d5', illuminant=Illuminant.D50, observer=Observer.DEG_10)
        for white in (Illuminant.ICC_D50, Illuminant.CSS_D50):
            with self.subTest(illuminant=white):
                self.assertEqual(RGB_to_XYZ('7838d5', illuminant=white, observer=Observer.DEG_10), res)
        res = RGB_to_XYZ('7838d5', illuminant=Illuminant.D65, observer=Observer.DEG_10)
        self.assertEqual(RGB_to_XYZ('7838d5', illuminant=Illuminant.CSS_D65, observer=Observer.DEG_10), res)
        for white in (Illuminant.ACES, Illuminant.DCI_P3, Illuminant.BLACKMAGIC_WIDE_GAMUT):
            with self.subTest(illuminant=white), self.assertRaises(ValueError):
                RGB_to_XYZ('7838d5', illuminant=white, observer=Observer.DEG_10)

    def test_rec_2100(self):
        """Test that Rec. 2100 has the primaries, white and RGB <-> XYZ matrices of Rec. 2020, with PQ. The
        matrices to other RGB spaces are printed for Rec. 2020 only."""
        rec_2020, rec_2100 = COLOR_SPACES[ColorSpace.REC_2020], COLOR_SPACES[ColorSpace.REC_2100]
        for key in ("illuminant", "primaries", "whitepoint"):
            self.assertEqual(rec_2100[key], rec_2020[key])
        for key in ("to XYZ", "to RGB"):
            self.assertEqual(rec_2100["published matrix"][key], rec_2020["published matrix"][key])
        self.assertIs(rec_2100["transfer function"], PQ)

    def test_dcdm(self):
        """Test the DCDM codes: 0.18 cd/m^2 is 0.1128186 or 462 (colour-science's examples), and the relative
        white (48 cd/m^2) is 3960"""
        self.assertEqual(XYZ_to_DCDM(0.18, 0.18, 0.18, absolute=True), (462, 462, 462))
        result = XYZ_to_DCDM(0.18, 0.18, 0.18, absolute=True, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, (0.1128186,) * 3, 1e-7), result)
        self.assertEqual(XYZ_to_DCDM(100, 100, 100), (3960, 3960, 3960))
        self.assertEqual(XYZ_to_DCDM((1.0, 1.0, 1.0), big_float=False), (3960, 3960, 3960))
        self.assertEqual(XYZ_to_DCDM(52.37, 0, 52.37, absolute=True, output=RGBOut.HEX), "fff000fff")
        # Code 4095 is 52.37 cd/m^2, 52.37 / 48 of the relative white
        self.assertTrue(all_close(DCDM_to_XYZ("fff000fff", absolute=True), (52.37, 0.0, 52.37), 1e-12))
        self.assertTrue(all_close(DCDM_to_XYZ(4095, 0, 4095), (5237 / 48, 0.0, 5237 / 48), 1e-12))
        # Round trips without rounding
        for XYZ in ((95.047, 100.0, 108.883), (0.0, 0.0, 0.0), (20.5, 10.25, 60.0)):
            with self.subTest(XYZ=XYZ):
                result = DCDM_to_XYZ(XYZ_to_DCDM(XYZ, output=RGBOut.NORMALIZED))
                self.assertTrue(all_close(result, XYZ, 1e-9), result)
                # The same color in cd/m^2, with Y = 100 at 48 cd/m^2
                absolute = tuple(i * 0.48 for i in XYZ)
                codes = XYZ_to_DCDM(absolute, absolute=True, output=RGBOut.NORMALIZED)
                result = DCDM_to_XYZ(codes, absolute=True)
                self.assertTrue(all_close(result, absolute, 1e-9), result)
                self.assertTrue(all_close(codes, XYZ_to_DCDM(XYZ, output=RGBOut.NORMALIZED), 1e-12), codes)

    def test_dcdm_errors(self):
        """Test the values the DCDM codes can't hold and the checks of absolute"""
        # Relative Y above the white: 109 is 52.32 cd/m^2, code 4093 (4093.496), and 110 is 52.8 cd/m^2
        self.assertEqual(XYZ_to_DCDM(0, 109, 0), (0, 4093, 0))
        for XYZ, kwargs in (((110, 50, 50), {}), ((0, 110, 0), {}), ((53, 0, 0), {"absolute": True}),
                            ((-1, 0, 0), {"absolute": True})):
            with self.subTest(XYZ=XYZ, **kwargs), self.assertRaises(ValueError):
                XYZ_to_DCDM(XYZ, **kwargs)
        with self.assertRaises(ValueError):
            DCDM_to_XYZ(4096, 0, 0)
        with self.assertRaises(TypeError):
            XYZ_to_DCDM(1, 1, 1, absolute=1)
        with self.assertRaises(TypeError):
            DCDM_to_XYZ(1, 1, 1, absolute=None)


def reference_ycbcr_codes(RGB: tuple, standard: YCbCrStandard, depth: int, target_depth: int, legal: bool) -> tuple:
    """Y'CbCr codes of int R, G, B, computed with exact fractions from ITU-T H.273's formulas"""
    Kr, Kb = (Fraction(repr(k)) for k in YCBCR_WEIGHTS[standard])
    R, G, B = (Fraction(i, (2 ** depth) - 1) for i in RGB)
    Y = Kr * R + (1 - Kr - Kb) * G + Kb * B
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


class TestRGBToRGB(unittest.TestCase):
    """Tests for RGB_to_RGB and get_conversion_matrix"""

    def through_XYZ(self, color, source, target):
        """The conversion as RGB_to_XYZ and XYZ_to_RGB do it, in the target's white, as normalized floats"""
        white = COLOR_SPACES[target]["illuminant"]
        XYZ = RGB_to_XYZ(color, color_space=source, illuminant=white, output=ScaleOut.NORMALIZED)
        return XYZ_to_RGB(XYZ, big_float=False, color_space=target, illuminant=white, gamut=Gamut.KEEP,
                          output=RGBOut.NORMALIZED)

    def test_same_as_through_XYZ(self):
        """Test that the calculated matrix gives the same result as going through XYZ"""
        S = ColorSpace
        for source, target in ((S.SRGB, S.DISPLAY_P3), (S.REC_2020, S.ADOBE_RGB), (S.PROPHOTO, S.SRGB),
                               (S.V_GAMUT, S.ACES2065_1), (S.ACESCCT, S.REC_709)):
            with self.subTest(source=source, target=target):
                color = (0.8, 0.3, 0.2)
                result = RGB_to_RGB(color, source=source, target=target, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(result, self.through_XYZ(color, source, target), 1e-12))

    def test_outputs(self):
        """Test the output forms, the bit depths, a gray staying gray and the same color space"""
        self.assertEqual(RGB_to_RGB("ff8040", source=ColorSpace.SRGB, target=ColorSpace.SRGB), (255, 128, 64))
        self.assertEqual(RGB_to_RGB("ff0000", source=ColorSpace.SRGB, target=ColorSpace.DISPLAY_P3,
                                    output=RGBOut.HEX), "ea3323")
        # 8-bit input, 10-bit output
        result = RGB_to_RGB(255, 0, 0, source=ColorSpace.SRGB, target=ColorSpace.REC_2020, target_depth=10)
        self.assertTrue(all(0 <= i <= 1023 for i in result) and max(result) > 255)
        gray = RGB_to_RGB(0.5, 0.5, 0.5, source=ColorSpace.ARRI_WIDE_GAMUT_3, target=ColorSpace.REC_709,
                          source_options={"EI": 800}, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(gray, (gray[0],) * 3, 1e-12))

    def test_options(self):
        """Test that each color space's options go to its own transfer function, and stay in the caller's dict"""
        options = {"EI": 1600}
        base = RGB_to_RGB(0.5, 0.5, 0.5, source=ColorSpace.ARRI_WIDE_GAMUT_3, target=ColorSpace.REC_709,
                          output=RGBOut.NORMALIZED)
        changed = RGB_to_RGB(0.5, 0.5, 0.5, source=ColorSpace.ARRI_WIDE_GAMUT_3, target=ColorSpace.REC_709,
                             source_options=options, output=RGBOut.NORMALIZED)
        self.assertNotEqual(base, changed)
        self.assertEqual(options, {"EI": 1600})
        with self.assertRaises(TypeError):
            RGB_to_RGB(0.5, 0.5, 0.5, source=ColorSpace.SRGB, target=ColorSpace.REC_709, target_options={"EI": 800})

    def test_wrong_arguments(self):
        """Test that the color spaces, the gamut and the mapping must be members of their enums"""
        with self.assertRaises(TypeError):
            RGB_to_RGB(0.5, 0.5, 0.5, source="sRGB", target=ColorSpace.REC_709)
        with self.assertRaises(TypeError):
            RGB_to_RGB(0.5, 0.5, 0.5, source=ColorSpace.SRGB, target=ColorSpace.REC_709, gamut="clip")
        with self.assertRaises(TypeError):
            get_conversion_matrix(ColorSpace.SRGB, "Rec. 709")

    def test_same_primaries(self):
        """Test that color spaces with the same primaries and white get the identity matrix, published or not"""
        identity = tuple(tuple(float(i == j) for j in range(3)) for i in range(3))
        self.assertEqual(get_conversion_matrix(ColorSpace.ACESCG, ColorSpace.ACESCCT), identity)
        with settings(matrix_source=MatrixSource.PUBLISHED):
            self.assertEqual(get_conversion_matrix(ColorSpace.SRGB, ColorSpace.REC_709), identity)

    def test_published(self):
        """Test that PUBLISHED uses the printed matrix, the inverse of the one printed for the other direction,
        and the published RGB <-> XYZ matrices when no document prints one for the pair"""
        S = ColorSpace
        printed = COLOR_SPACES[S.REC_709]["published matrix"]["to"][S.REC_2020]
        self.assertNotEqual(get_conversion_matrix(S.REC_709, S.REC_2020), printed)
        with settings(matrix_source=MatrixSource.PUBLISHED):
            self.assertEqual(get_conversion_matrix(S.REC_709, S.REC_2020), printed)
            # ARRI prints only Wide Gamut 3 -> Rec. 709
            inverse = numpy.linalg.inv(COLOR_SPACES[S.ARRI_WIDE_GAMUT_3]["published matrix"]["to"][S.REC_709])
            matrix = get_conversion_matrix(S.REC_709, S.ARRI_WIDE_GAMUT_3)
            self.assertLess(numpy.abs(numpy.array(matrix) - inverse).max(), 1e-12)
            # A printed matrix keeps ARRI's CAT02, whatever adaptation is asked for
            self.assertEqual(get_conversion_matrix(S.ARRI_WIDE_GAMUT_3, S.ACES2065_1, Adaptation.BRADFORD),
                             COLOR_SPACES[S.ARRI_WIDE_GAMUT_3]["published matrix"]["to"][S.ACES2065_1])
            # sRGB -> Display P3 has no printed matrix: the published matrices of both through XYZ
            from_xyz = numpy.array(get_working_space_matrix(S.DISPLAY_P3, to_xyz=False))
            to_xyz = numpy.array(get_working_space_matrix(S.SRGB, illuminant=Illuminant.D65))
            matrix = get_conversion_matrix(S.SRGB, S.DISPLAY_P3)
            self.assertLess(numpy.abs(numpy.array(matrix) - from_xyz @ to_xyz).max(), 1e-15)
            result = RGB_to_RGB(0.8, 0.3, 0.2, source=S.REC_709, target=S.REC_2020, gamut=Gamut.KEEP,
                                output=RGBOut.NORMALIZED)
            linear_709 = Rec709((0.8, 0.3, 0.2), decode=True)
            expected = Rec2020(tuple(numpy.array(printed) @ linear_709), output=RGBOut.NORMALIZED)
            self.assertTrue(all_close(result, expected, 1e-12))


class TestYCbCr(unittest.TestCase):
    """Tests for the R'G'B' <-> Y'CbCr conversions"""

    def test_reference_codes(self):
        """Test colour-science's examples: JPEG's codes of (102, 0, 51), 10-bit SDI white and 10-bit gray"""
        self.assertEqual(RGB_to_YCbCr(102, 0, 51, standard=YCbCrStandard.BT_601, legal=False), (36, 136, 175))
        self.assertEqual(RGB_to_YCbCr(1.0, 1.0, 1.0, standard=YCbCrStandard.BT_709, depth=10), (940, 512, 512))
        result = YCbCr_to_RGB(502, 512, 512, standard=YCbCrStandard.BT_709, depth=10, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, (0.5, 0.5, 0.5), 1e-12), result)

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

    def test_oklab_mixing(self):
        """Test MixSpace.OKLAB: a color is its own mean, and grays mix to grays"""
        self.assertEqual(cu.get_mean_color('7838d5', '7838d5', space=MixSpace.OKLAB), '7838d5')
        for gray in cu.get_gradient('000000', 'ffffff', steps=5, space=MixSpace.OKLAB, output=RGBOut.ROUND):
            with self.subTest(gray=gray):
                self.assertEqual(len(set(gray)), 1)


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


class TestColorDifference(unittest.TestCase):
    """Tests for the CIEDE2000 and deltaEOK color differences"""

    # Sharma, Wu and Dalal 2005, the test data: L*a*b* 1, L*a*b* 2 and the difference to 4 decimals:
    # https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt
    SHARMA_DATA = (
        (50.0000, 2.6772, -79.7751, 50.0000, 0.0000, -82.7485, 2.0425),
        (50.0000, 3.1571, -77.2803, 50.0000, 0.0000, -82.7485, 2.8615),
        (50.0000, 2.8361, -74.0200, 50.0000, 0.0000, -82.7485, 3.4412),
        (50.0000, -1.3802, -84.2814, 50.0000, 0.0000, -82.7485, 1.0000),
        (50.0000, -1.1848, -84.8006, 50.0000, 0.0000, -82.7485, 1.0000),
        (50.0000, -0.9009, -85.5211, 50.0000, 0.0000, -82.7485, 1.0000),
        (50.0000, 0.0000, 0.0000, 50.0000, -1.0000, 2.0000, 2.3669),
        (50.0000, -1.0000, 2.0000, 50.0000, 0.0000, 0.0000, 2.3669),
        (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0009, 7.1792),
        (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0010, 7.1792),
        (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0011, 7.2195),
        (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0012, 7.2195),
        (50.0000, -0.0010, 2.4900, 50.0000, 0.0009, -2.4900, 4.8045),
        (50.0000, -0.0010, 2.4900, 50.0000, 0.0010, -2.4900, 4.8045),
        (50.0000, -0.0010, 2.4900, 50.0000, 0.0011, -2.4900, 4.7461),
        (50.0000, 2.5000, 0.0000, 50.0000, 0.0000, -2.5000, 4.3065),
        (50.0000, 2.5000, 0.0000, 73.0000, 25.0000, -18.0000, 27.1492),
        (50.0000, 2.5000, 0.0000, 61.0000, -5.0000, 29.0000, 22.8977),
        (50.0000, 2.5000, 0.0000, 56.0000, -27.0000, -3.0000, 31.9030),
        (50.0000, 2.5000, 0.0000, 58.0000, 24.0000, 15.0000, 19.4535),
        (50.0000, 2.5000, 0.0000, 50.0000, 3.1736, 0.5854, 1.0000),
        (50.0000, 2.5000, 0.0000, 50.0000, 3.2972, 0.0000, 1.0000),
        (50.0000, 2.5000, 0.0000, 50.0000, 1.8634, 0.5757, 1.0000),
        (50.0000, 2.5000, 0.0000, 50.0000, 3.2592, 0.3350, 1.0000),
        (60.2574, -34.0099, 36.2677, 60.4626, -34.1751, 39.4387, 1.2644),
        (63.0109, -31.0961, -5.8663, 62.8187, -29.7946, -4.0864, 1.2630),
        (61.2901, 3.7196, -5.3901, 61.4292, 2.2480, -4.9620, 1.8731),
        (35.0831, -44.1164, 3.7933, 35.0232, -40.0716, 1.5901, 1.8645),
        (22.7233, 20.0904, -46.6940, 23.0331, 14.9730, -42.5619, 2.0373),
        (36.4612, 47.8580, 18.3852, 36.2715, 50.5065, 21.2231, 1.4146),
        (90.8027, -2.0831, 1.4410, 91.1528, -1.6435, 0.0447, 1.4441),
        (90.9257, -0.5406, -0.9208, 88.6381, -0.8985, -0.7239, 1.5381),
        (6.7747, -0.2908, -2.4247, 5.8714, -0.0985, -2.2286, 0.6377),
        (2.0776, 0.0795, -1.1350, 0.9033, -0.0636, -0.5514, 0.9082))

    def test_sharma_data(self):
        """Test CIEDE2000 against the 34 pairs of Sharma's test data, in both orders"""
        for row in self.SHARMA_DATA:
            with self.subTest(row=row):
                self.assertEqual(round(get_DeltaE2000(row[0:3], row[3:6]), 4), row[6])
                self.assertEqual(round(get_DeltaE2000(row[3:6], row[0:3]), 4), row[6])

    def test_color_js(self):
        """Test CIEDE2000 against Color.js 0.7.1's deltaE2000, for colors far apart and near gray"""
        for lab1, lab2, expected in (
                ((9.661652850760918, 80.15871057294248, 107.4485994444455),
                 (3.5878594981449936, -117.22899522503326, -107.72274713391566), 72.93686475946642),
                ((47.968300128340864, -112.27138314036252, -65.13644007273784),
                 (4.938207289640888, 111.4798007865808, -38.98817993653388), 115.89751729034694),
                ((72.63943090692136, 0.05491515763798471, -1.0409455783855845),
                 (63.79440122460686, 2.5500829180470124, 1.24360361613501), 8.09298190285677),
                ((50, 0, 0), (60, 10, -10), 15.92276474758564)):
            with self.subTest(lab1=lab1):
                self.assertTrue(math.isclose(get_DeltaE2000(lab1, lab2), expected, abs_tol=1e-12))

    def test_weights_and_same_color(self):
        """Test that the same color gives 0, and kL, kC, kH divide their difference"""
        self.assertEqual(get_DeltaE2000((50, 20, -30), (50, 20, -30)), 0.0)
        self.assertEqual(get_DeltaE2000((40, 0, 0), (60, 0, 0), kL=2),
                         get_DeltaE2000((40, 0, 0), (60, 0, 0)) / 2)
        self.assertLess(get_DeltaE2000((50, 20, 0), (50, 40, 0), kC=2), get_DeltaE2000((50, 20, 0), (50, 40, 0)))

    def test_delta_e_ok(self):
        """Test deltaEOK, the Euclidean distance in Oklab"""
        self.assertEqual(get_DeltaE_OK((1, 0, 0), (0, 0, 0)), 1.0)
        self.assertTrue(math.isclose(get_DeltaE_OK((0.5, 0.03, 0.04), (0.5, 0, 0)), 0.05, abs_tol=1e-15))
        self.assertEqual(get_DeltaE_OK((0.5, 0.1, -0.1), (0.5, 0.1, -0.1)), 0.0)

    def test_errors(self):
        """Test the checks of the color difference functions"""
        for call, error in ((lambda: get_DeltaE2000((50, 0), (50, 0, 0)), ValueError),
                            (lambda: get_DeltaE2000((50, 0, 0), (50, 0, 0), kL=0), ValueError),
                            (lambda: get_DeltaE2000((50, 0, 0), (50, 0, 0), kH="1"), TypeError),
                            (lambda: get_DeltaE_OK((0.5, 0, "0"), (0.5, 0, 0)), TypeError)):
            with self.subTest(call=call), self.assertRaises(error):
                call()
        # Lightness below 0 is an imaginary color, refused only with allow_imaginary_colors off
        self.assertTrue(math.isclose(get_DeltaE_OK((0.5, 0, 0), (-0.1, 0, 0)), 0.6, abs_tol=1e-15))
        with settings(allow_imaginary_colors=False):
            for call in (lambda: get_DeltaE2000((-1, 0, 0), (50, 0, 0)),
                         lambda: get_DeltaE_OK((0.5, 0, 0), (-0.1, 0, 0))):
                with self.subTest(call=call), self.assertRaises(ValueError):
                    call()


class TestChromaticAdaptation(unittest.TestCase):
    """Tests for get_adaptation_matrix and apply_chromatic_adaptation

    The expected matrices adapt the 2° D65 white of ILLUMINANTS to its D50 white. They are
    colour-science 0.4.7's results (matrix_chromatic_adaptation_VonKries) for the same two whites."""

    d65 = ILLUMINANTS[Observer.DEG_2][Illuminant.D65]
    d50 = ILLUMINANTS[Observer.DEG_2][Illuminant.D50]
    D65_TO_D50 = {
        Adaptation.BRADFORD: (( 1.0478112437,  0.0228866025, -0.0501269760),
                              ( 0.0295423983,  0.9904844035, -0.0170490956),
                              (-0.0092344897,  0.0150436168,  0.7521316355)),
        Adaptation.VON_KRIES: (( 1.0160803316,  0.0552296614, -0.0521325957),
                               ( 0.0060665866,  0.9955661181, -0.0012235396),
                               ( 0.0,           0.0,           0.7578869061)),
        Adaptation.CAT02: (( 1.0424826937,  0.0308011846, -0.0527444233),
                           ( 0.0221295995,  1.0018821940, -0.0210461821),
                           (-0.0011629502, -0.0034171226,  0.7620404213)),
        Adaptation.CAT16: (( 1.0108226168,  0.0405990541, -0.0341059915),
                           ( 0.0054138769,  0.9935956309,  0.0011559578),
                           ( 0.0002508483, -0.0114801597,  0.7682115077)),
    }

    def test_d65_to_d50(self):
        """Test the D65 to D50 matrices of four methods to 1e-9"""
        for adaptation, expected in self.D65_TO_D50.items():
            with self.subTest(adaptation=adaptation):
                result = get_adaptation_matrix(self.d65, self.d50, adaptation)
                self.assertLess(numpy.abs(result - expected).max(), 1e-9)

    def test_every_method(self):
        """Test that every method takes the source white to the target white, gives no change for the
        same white, and that the way back is the inverse"""
        for adaptation in Adaptation:
            with self.subTest(adaptation=adaptation):
                forward = get_adaptation_matrix(self.d65, self.d50, adaptation)
                back = get_adaptation_matrix(self.d50, self.d65, adaptation)
                same = get_adaptation_matrix(self.d65, self.d65, adaptation)
                self.assertLess(numpy.abs(forward @ self.d65 - self.d50).max(), 1e-12)
                self.assertLess(numpy.abs(back @ forward - numpy.eye(3)).max(), 1e-12)
                self.assertLess(numpy.abs(same - numpy.eye(3)).max(), 1e-12)

    def test_apply(self):
        """Test that apply_chromatic_adaptation uses the matrix of the two illuminants' whites"""
        XYZ = (0.4, 0.3, 0.2)
        expected = numpy.array(self.D65_TO_D50[Adaptation.BRADFORD]) @ XYZ
        result = apply_chromatic_adaptation(XYZ, Illuminant.D65, Illuminant.D50)
        self.assertLess(numpy.abs(result - expected).max(), 1e-9)
        # The whites of the observer are used
        for observer in Observer:
            with self.subTest(observer=observer):
                src, dst = ILLUMINANTS[observer][Illuminant.D65], ILLUMINANTS[observer][Illuminant.A]
                result = apply_chromatic_adaptation(src, Illuminant.D65, Illuminant.A, observer=observer,
                                                    adaptation=Adaptation.CAT02)
                self.assertLess(numpy.abs(result - dst).max(), 1e-12)
        # ICC D50 has no 10° values, so the 10° D50 is used
        d65_10, d50_10 = ILLUMINANTS[Observer.DEG_10][Illuminant.D65], ILLUMINANTS[Observer.DEG_10][Illuminant.D50]
        result = apply_chromatic_adaptation(d65_10, Illuminant.D65, Illuminant.ICC_D50, observer=Observer.DEG_10)
        self.assertLess(numpy.abs(result - d50_10).max(), 1e-12)

    def test_errors(self):
        """Test the arguments that aren't members of their enums, an illuminant without 10° values, and the
        whites and X, Y, Z values that aren't 3 finite numbers of the right range"""
        for call in (lambda: apply_chromatic_adaptation((0.4, 0.3, 0.2), "D65", Illuminant.D50),
                     lambda: apply_chromatic_adaptation((0.4, 0.3, 0.2), Illuminant.D65, Illuminant.D50, "bradford"),
                     lambda: get_adaptation_matrix(self.d65, self.d50, "bradford")):
            with self.subTest(), self.assertRaises(TypeError):
                call()
        with self.assertRaises(ValueError):
            apply_chromatic_adaptation((0.4, 0.3, 0.2), Illuminant.D65, Illuminant.ACES, observer=Observer.DEG_10)
        for white in ((0.95, 1.0), (0.95, 0.0, 1.09), (0.95, float("nan"), 1.09), (0.95, True, 1.09), "white"):
            with self.subTest(white=white), self.assertRaises((TypeError, ValueError)):
                get_adaptation_matrix(white, self.d50)
        for XYZ in ((0.4, 0.3), (0.4, float("inf"), 0.2), ("0.4", 0.3, 0.2)):
            with self.subTest(XYZ=XYZ), self.assertRaises((TypeError, ValueError)):
                apply_chromatic_adaptation(XYZ, Illuminant.D65, Illuminant.D50)
        # Negative values are colors outside the spectral locus, and adapt like any other
        result = apply_chromatic_adaptation((0.4, -0.1, 0.2), Illuminant.D65, Illuminant.D50)
        back = apply_chromatic_adaptation(result, Illuminant.D50, Illuminant.D65)
        self.assertLess(numpy.abs(back - (0.4, -0.1, 0.2)).max(), 1e-12)

    def test_white_scale(self):
        """Test that the whites can be tuples, lists or arrays in any scale, and that the matrix takes
        the source white to the target white as given"""
        d65, d50 = numpy.array(self.d65), numpy.array(self.d50)
        result = get_adaptation_matrix(tuple(d65 * 100), list(d50 * 100))
        self.assertLess(numpy.abs(result - self.D65_TO_D50[Adaptation.BRADFORD]).max(), 1e-9)
        result = get_adaptation_matrix(d65 * 2, d50)
        self.assertLess(numpy.abs(result @ (d65 * 2) - d50).max(), 1e-12)
        # Any scale of X, Y, Z
        result = apply_chromatic_adaptation((40, 30, 20), Illuminant.D65, Illuminant.D50)
        expected = apply_chromatic_adaptation((0.4, 0.3, 0.2), Illuminant.D65, Illuminant.D50) * 100
        self.assertLess(numpy.abs(result - expected).max(), 1e-12)


class TestDataTables(unittest.TestCase):
    """Tests for the tables of the data package"""

    # The xy of the illuminants, for the 2° observer. A to FL12: CIE 015 as colour-science 0.4.7 lists them
    # (CCS_ILLUMINANTS, citing CIE 015:2004), with 4 or 5 decimals. The others: the xy of their own
    # definitions, the same as data/illuminants.py quotes.
    XY_2 = {
        Illuminant.A: (0.44758, 0.40745), Illuminant.B: (0.34842, 0.35161), Illuminant.C: (0.31006, 0.31616),
        Illuminant.D50: (0.3457, 0.3585), Illuminant.D55: (0.33243, 0.34744), Illuminant.D65: (0.3127, 0.3290),
        Illuminant.CIE_D65: (0.3127, 0.3290), Illuminant.D75: (0.29903, 0.31488), Illuminant.E: (1 / 3, 1 / 3),
        Illuminant.FL1: (0.3131, 0.3371), Illuminant.FL2: (0.3721, 0.3751), Illuminant.FL3: (0.4091, 0.3941),
        Illuminant.FL4: (0.4402, 0.4031), Illuminant.FL5: (0.3138, 0.3452), Illuminant.FL6: (0.3779, 0.3882),
        Illuminant.FL7: (0.3129, 0.3292), Illuminant.FL8: (0.3458, 0.3586), Illuminant.FL9: (0.3741, 0.3727),
        Illuminant.FL10: (0.3458, 0.3588), Illuminant.FL11: (0.3805, 0.3769), Illuminant.FL12: (0.4370, 0.4042),
        Illuminant.ICC_D50: (0.3457, 0.3585), Illuminant.CSS_D50: (0.3457, 0.3585),
        Illuminant.CSS_D65: (0.3127, 0.3290), Illuminant.ACES: (0.32168, 0.33767), Illuminant.DCI_P3: (0.314, 0.351),
        Illuminant.BLACKMAGIC_WIDE_GAMUT: (0.312717, 0.3290312),
    }
    # The same for the 10° observer, without the FL illuminants: CIE 015 prints their xy for 2° only
    XY_10 = {
        Illuminant.A: (0.45117, 0.40594), Illuminant.B: (0.3498, 0.3527), Illuminant.C: (0.31039, 0.31905),
        Illuminant.D50: (0.34773, 0.35952), Illuminant.D55: (0.33412, 0.34877), Illuminant.D65: (0.31382, 0.331),
        Illuminant.CIE_D65: (0.31382, 0.331), Illuminant.D75: (0.29968, 0.3174), Illuminant.E: (1 / 3, 1 / 3),
    }

    @staticmethod
    def primaries_matrix(data: dict) -> numpy.ndarray:
        """The RGB -> XYZ matrix of a color space's primaries and white point"""
        xr, yr, xg, yg, xb, yb = data["primaries"].values()
        P = numpy.array(((xr, xg, xb), (yr, yg, yb), (1 - xr - yr, 1 - xg - yg, 1 - xb - yb)))
        xw, yw = data["whitepoint"]
        W = numpy.array((xw / yw, 1.0, (1 - xw - yw) / yw))
        return P @ numpy.diag(numpy.linalg.solve(P, W))

    def test_illuminants(self):
        """Test that every illuminant has 2° values, every white has Y = 1, and the xy are those of the
        references within their rounding (5e-5)"""
        self.assertEqual(set(ILLUMINANTS[Observer.DEG_2]), set(Illuminant))
        for observer, expected_xy in ((Observer.DEG_2, self.XY_2), (Observer.DEG_10, self.XY_10)):
            for illuminant, (X, Y, Z) in ILLUMINANTS[observer].items():
                with self.subTest(observer=observer, illuminant=illuminant):
                    self.assertEqual(Y, 1)
                    self.assertTrue(X > 0 and Z > 0)
                    if illuminant in expected_xy:
                        xy = (X / (X + Y + Z), Y / (X + Y + Z))
                        self.assertTrue(all_close(xy, expected_xy[illuminant], 5e-5), xy)
        # ICC.1:2022, 7.2.16: the PCS white as the profiles store it
        self.assertEqual(ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50], (0.9642, 1.0, 0.8249))

    def test_fluorescent_illuminants(self):
        """Test the FL, HP and LED whites against the calculation of ILLUMINANTS_CALCULATED: the
        ones ASTM E308 doesn't list are that calculation rounded to 5 decimals, and the ASTM E308 ones (FL2, FL7
        and FL11) are within 2e-5 of it for 2° and 3.7e-4 for 10°"""
        astm = (Illuminant.FL2, Illuminant.FL7, Illuminant.FL11)
        for observer, key, astm_tolerance in ((Observer.DEG_2, "2", 2e-5), (Observer.DEG_10, "10", 3.7e-4)):
            for name, calculated in ILLUMINANTS_CALCULATED[key].items():
                if not name.startswith(("FL", "HP", "LED")):
                    continue
                illuminant = Illuminant(name)
                with self.subTest(observer=observer, illuminant=illuminant):
                    result = ILLUMINANTS[observer][illuminant]
                    if illuminant in astm:
                        self.assertTrue(all_close(result, calculated, astm_tolerance), result)
                    else:
                        self.assertEqual(result, tuple(round(value, 5) for value in calculated))

    def test_cie_2018_illuminants(self):
        """Test the 2° xy of FL3.1-FL3.15, HP1-HP5 and LED-B1 to LED-V2 against the 4 decimals CIE 015:2018
        prints in Tables 13.2, 13.3, 14 and 15. Table 15 matches a sum of the LEDs' 5 nm data: summed at 1 nm,
        LED-V1 has x = 0.45474, so it's checked within 1e-4"""
        printed = {
            "FL3.1": (0.4407, 0.4033), "FL3.2": (0.3808, 0.3734), "FL3.3": (0.3153, 0.3439),
            "FL3.4": (0.4429, 0.4043), "FL3.5": (0.3749, 0.3672), "FL3.6": (0.3488, 0.3600),
            "FL3.7": (0.4384, 0.4045), "FL3.8": (0.3820, 0.3832), "FL3.9": (0.3499, 0.3591),
            "FL3.10": (0.3455, 0.3560), "FL3.11": (0.3245, 0.3434), "FL3.12": (0.4377, 0.4037),
            "FL3.13": (0.3831, 0.3724), "FL3.14": (0.3447, 0.3609), "FL3.15": (0.3127, 0.3288),
            "HP1": (0.5330, 0.4150), "HP2": (0.4778, 0.4158), "HP3": (0.4302, 0.4075), "HP4": (0.3812, 0.3797),
            "HP5": (0.3776, 0.3713), "LED-B1": (0.4560, 0.4078), "LED-B2": (0.4357, 0.4012),
            "LED-B3": (0.3756, 0.3723), "LED-B4": (0.3422, 0.3502), "LED-B5": (0.3118, 0.3236),
            "LED-BH1": (0.4474, 0.4066), "LED-RGB1": (0.4557, 0.4211), "LED-V1": (0.4548, 0.4044),
            "LED-V2": (0.3781, 0.3775)}
        for name, xy in printed.items():
            with self.subTest(illuminant=name):
                X, Y, Z = ILLUMINANTS[Observer.DEG_2][Illuminant(name)]
                tolerance = 1e-4 if name == "LED-V1" else 5e-5
                self.assertTrue(all_close((X / (X + Y + Z), Y / (X + Y + Z)), xy, tolerance), name)

    def test_adaptation_matrices(self):
        """Test that every Adaptation member has a matrix, that XYZ scaling is the identity, and that the
        third (S) row of von Kries, Hunt-Pointer-Estevez and CAT02 Brill 2008 uses Z alone"""
        self.assertEqual(set(ADAPTATION_MATRICES), set(Adaptation))
        for adaptation in (Adaptation.VON_KRIES, Adaptation.HUNT_POINTER_ESTEVEZ, Adaptation.CAT02_BRILL2008):
            with self.subTest(adaptation=adaptation):
                self.assertEqual(tuple(ADAPTATION_MATRICES[adaptation][2][:2]), (0, 0))
        self.assertTrue((ADAPTATION_MATRICES[Adaptation.XYZ_SCALING] == numpy.eye(3)).all())

    def test_d65_10_to_d50_2(self):
        """Test that MAT_D65_10_TO_D50_2 takes the 10° D65 white to within 5e-4 of ICC D50 (it's fitted to
        reflectances, not to the white), and that estimate_10_degrees gives the 10° white exactly"""
        d65_10, icc_d50 = ILLUMINANTS[Observer.DEG_10][Illuminant.D65], ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50]
        self.assertTrue(all_close(MAT_D65_10_TO_D50_2 @ d65_10, icc_d50, 5e-4))
        matrix = estimate_10_degrees(get_working_space_matrix(ColorSpace.SRGB), d65_10)
        self.assertTrue(all_close(matrix.sum(axis=1), d65_10, 1e-12))

    def test_color_spaces(self):
        """Test that every color space's white point is its illuminant's (they're printed with 3 or 4
        decimals) and that it has a transfer function"""
        for space, data in COLOR_SPACES.items():
            with self.subTest(space=space):
                X, Y, Z = ILLUMINANTS[Observer.DEG_2][data["illuminant"]]
                self.assertTrue(all_close(data["whitepoint"], (X / (X + Y + Z), Y / (X + Y + Z)), 5e-4))
                self.assertTrue(callable(data["transfer function"]))

    def test_published_matrices(self):
        """Test that every published "to XYZ" is the matrix of the primaries and the white point within
        3e-4 (the farthest, ROMM RGB's with 4 decimals, is off by 2.1e-4), and "to RGB" its inverse
        within 2e-4"""
        for space, data in COLOR_SPACES.items():
            published = data.get("published matrix")
            if not published:
                continue
            with self.subTest(space=space):
                to_xyz = numpy.array(published["to XYZ"])
                self.assertLess(numpy.abs(to_xyz - self.primaries_matrix(data)).max(), 3e-4)
                self.assertLess(numpy.abs(numpy.linalg.inv(to_xyz) - published["to RGB"]).max(), 2e-4)

    def test_adapted_published_matrices(self):
        """Test the ICC's sRGB -> XYZ matrix for ICC D50: its rows sum to the ICC D50 white, it's within 5e-5
        of the calculated Bradford adaptation, and PUBLISHED uses it (and its inverse) for sRGB and linear sRGB
        with any adaptation, but not for the 10° observer"""
        printed = COLOR_SPACES[ColorSpace.SRGB]["published matrix"]["to XYZ adapted"][Illuminant.ICC_D50]
        icc_d50 = ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50]
        self.assertTrue(all_close(numpy.array(printed).sum(axis=1), icc_d50, 1e-7))
        calculated = numpy.array(get_working_space_matrix(ColorSpace.SRGB, Illuminant.ICC_D50))
        self.assertLess(numpy.abs(calculated - printed).max(), 5e-5)
        with settings(matrix_source=MatrixSource.PUBLISHED):
            for space in (ColorSpace.SRGB, ColorSpace.SRGB_LINEAR):
                for adaptation in (Adaptation.BRADFORD, Adaptation.CAT02):
                    with self.subTest(space=space, adaptation=adaptation):
                        self.assertEqual(get_working_space_matrix(space, Illuminant.ICC_D50, adaptation=adaptation),
                                         printed)
                        to_rgb = get_working_space_matrix(space, Illuminant.ICC_D50, to_xyz=False)
                        self.assertLess(numpy.abs(numpy.array(to_rgb) @ printed - numpy.eye(3)).max(), 1e-12)
            self.assertNotEqual(
                get_working_space_matrix(ColorSpace.SRGB, Illuminant.ICC_D50, observer=Observer.DEG_10), printed)

    def test_calculated_matrices(self):
        """Test that the conversions use the matrix calculated from the primaries and the white point, not
        the published one, so sRGB and Rec. 709 (same primaries and white) give the same XYZ"""
        for space, data in COLOR_SPACES.items():
            with self.subTest(space=space):
                matrix = numpy.array(get_working_space_matrix(space))
                self.assertLess(numpy.abs(matrix - self.primaries_matrix(data)).max(), 1e-15)
        self.assertEqual(get_working_space_matrix(ColorSpace.SRGB), get_working_space_matrix(ColorSpace.REC_709))

    def test_conversion_matrices(self):
        """Test every published matrix between two color spaces (the "to" matrices) against the conversion
        through XYZ, with the adaptation each publisher used. Every printed matrix needs a case here. The
        4-decimal ITU-R and DJI ones and the RED ones are off by up to 2.4e-4, and Panasonic's ACES one, whose
        adaptation isn't named, by 2.4e-4 with Bradford."""
        S, A = ColorSpace, Adaptation
        ap1 = (S.ACESCC, S.ACESCCT, S.ACESCG, S.ACESPROXY)
        cases = {
            **{(S.ACES2065_1, space): (A.BRADFORD, 1e-9) for space in ap1},
            **{(space, S.ACES2065_1): (A.BRADFORD, 1e-9) for space in ap1},
            (S.ARRI_WIDE_GAMUT_3, S.ACES2065_1): (A.CAT02, 1e-5),
            (S.ARRI_WIDE_GAMUT_3, S.REC_709): (A.BRADFORD, 1e-6),
            (S.ARRI_WIDE_GAMUT_4, S.ACES2065_1): (A.CAT02, 1e-5),
            (S.DJI_D_GAMUT, S.REC_709): (A.BRADFORD, 3e-4),
            (S.REC_709, S.DJI_D_GAMUT): (A.BRADFORD, 3e-4),
            (S.REC_709, S.REC_2020): (A.BRADFORD, 5e-5),
            (S.REC_2020, S.REC_709): (A.BRADFORD, 5e-5),
            (S.REDWIDEGAMUTRGB, S.ACES2065_1): (A.BRADFORD, 3e-4),
            (S.ACES2065_1, S.REDWIDEGAMUTRGB): (A.BRADFORD, 3e-4),
            (S.REDWIDEGAMUTRGB, S.REC_709): (A.BRADFORD, 3e-4),
            (S.REC_709, S.REDWIDEGAMUTRGB): (A.BRADFORD, 3e-4),
            (S.REDWIDEGAMUTRGB, S.REC_2020): (A.BRADFORD, 1e-6),
            (S.REC_2020, S.REDWIDEGAMUTRGB): (A.BRADFORD, 1e-6),
            (S.V_GAMUT, S.REC_709): (A.BRADFORD, 1e-6),
            (S.V_GAMUT, S.ACES2065_1): (A.BRADFORD, 3e-4),
        }
        printed = {(source, target): matrix for source, data in COLOR_SPACES.items()
                   for target, matrix in data.get("published matrix", {}).get("to", {}).items()}
        self.assertEqual(set(printed), set(cases))
        for (source, target), (adaptation, tolerance) in cases.items():
            with self.subTest(source=source, target=target):
                illuminant = COLOR_SPACES[target]["illuminant"]
                from_xyz = numpy.array(get_working_space_matrix(target, illuminant=illuminant, to_xyz=False))
                to_xyz = numpy.array(get_working_space_matrix(source, illuminant=illuminant, adaptation=adaptation))
                self.assertLess(numpy.abs(from_xyz @ to_xyz - printed[source, target]).max(), tolerance)

    def test_eci_regebe(self):
        """Test ECI RGB's "D50 to ReGeBe": the ECI primaries with the D65 white xy (0.3127, 0.3290), after
        Bradford from ICC D50 to that white, to within 2e-4"""
        eci_d65 = dict(COLOR_SPACES[ColorSpace.ECI_RGB], whitepoint=(0.3127, 0.3290))
        d65 = (0.3127 / 0.3290, 1.0, (1 - 0.3127 - 0.3290) / 0.3290)
        icc_d50 = ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50]
        expected = numpy.linalg.inv(self.primaries_matrix(eci_d65)) @ get_adaptation_matrix(icc_d50, d65)
        published = COLOR_SPACES[ColorSpace.ECI_RGB]["published matrix"]["D50 to ReGeBe"]
        self.assertLess(numpy.abs(expected - published).max(), 2e-4)


class TestTransferFunctions(unittest.TestCase):
    """Tests for the transfer functions

    The expected encoded values are calculated independently of the library, with mpmath and the formulas
    of each curve's specification: IEC 61966-2-1 (sRGB), ITU-R BT.709, BT.2020 and BT.2100 (PQ, HLG),
    ROMM / RIMM / ERIMM, eciRGB v2 (L*), SMPTE 240M, Sony S-Log3, Panasonic V-Log, ARRI LogC3 (EI 800),
    ACES S-2014-003 (ACEScc) and the ACESproxy reference CTL, RED Log3G10 and DCI (DCDM).
    Round trips alone can't catch a curve that encodes and decodes in the wrong direction, so every
    curve with a reference value is checked in both directions against it."""

    # (function, linear value, encoded value, keyword arguments)
    REFERENCES = (
        (sRGB, 0.18, 0.46135612950044161, {}),
        (Rec709, 0.18, 0.40900772886415042, {}),
        (Rec2020, 0.18, 0.4088481088912259, {}),
        (PQ, 0.01, 0.50807842151739486, {}),                # 100 cd/m^2
        (HLG, 0.5, 0.87164347087417718, {}),
        (ROMM, 0.18, 0.38571142475113764, {}),
        (ECI, 0.18, 0.49496107610119583, {}),
        (RIMM, 0.18, 0.29167373247574595, {}),
        (ERIMM, 0.18, 0.41005238949212911, {}),
        (SMPTE_240M, 0.18, 0.40228579675387004, {}),
        (SLog3, 0.18, 420 / 1023, {}),                      # 18% grey is code value 420
        (VLog, 0.18, 0.42331144876013616, {}),
        (ARRI_LogC3, 0.18, 0.39100683203408372, {}),
        (ACEScc, 0.18, 0.41358840249244227, {}),
        (ACESproxy, 0.17924440600197842, 426 / 1023, {}),   # Code values are integers
        (Log3G10, 0.18, 0.33333291202599184, {}),          # 18% grey is about 1/3
        (DCDM, 48., 0.96704267531793354, {}),               # 48 cd/m^2 is code value 3960
        (gamma_function, 0.18, 0.18 ** (1 / 2.2), {'gamma': 2.2}),
        (sRGB, 0.18, 0.18 ** (1 / 2.2), {'pure_gamma': True}),
        (Rec709, 0.18, 0.18 ** (1 / 2.4), {'bt1886': True}),   # BT.1886 with LB = 0 is a pure 2.4 power
        (Rec2020, 0.18, 0.18 ** (1 / 2.4), {'bt1886': True}),
    )

    def test_encoding(self):
        """Test encoding linear values against the reference values"""
        for func, lin, enc, kwargs in self.REFERENCES:
            with self.subTest(function=func.__name__):
                res = func((lin, lin, lin), **kwargs)
                self.assertTrue(all_close(res, (enc, enc, enc), 1e-12), res)

    def test_decoding(self):
        """Test decoding the reference values back to linear"""
        for func, lin, enc, kwargs in self.REFERENCES:
            with self.subTest(function=func.__name__):
                res = func((enc, enc, enc), decode=True, **kwargs)
                self.assertTrue(all_close(res, (lin, lin, lin), 1e-9), res)

    def test_vendor_values(self):
        """Test the values that the vendors' documents print, to their precision: the 10-bit codes of 0%, 18%
        and 90% reflectance (S-Log and S-Log2 in Sony's S-Log2 Technical Paper, F-Log in Fujifilm's data sheet
        1.2, D-Log in DJI's white paper) and the encoded values of DaVinci Intermediate, Blackmagic Film Gen 5,
        ARRI LogC4 and RED Log3G10"""
        codes = ((SLog, (90, 394, 636)), (SLog2, (90, 347, 582)), (FLog, (95, 470, 705)),
                 (DJI_DLog, (95, 408, 586)))
        for func, expected in codes:
            with self.subTest(function=func.__name__):
                result = tuple(func((i, i, i), output=RGBOut.ROUND)[0] for i in (0.0, 0.18, 0.9))
                self.assertEqual(result, expected)
        # (function, linear values, encoded values as printed)
        values = (
            (DaVinciIntermediate, (-0.01, 0.0, 0.18, 1.0, 10.0, 100.0),
             (-0.104443, 0.0, 0.336043, 0.513837, 0.756599, 1.0)),
            (BlackmagicFilmGen5, (0.0, 0.18, 1.0, 10.0, 40.0, 100.0),
             (0.0924657534246575, 0.3835616438356165, 0.5304896249573048, 0.7302219538415439,
              0.8506949973834717, 0.9303398518999735)),
            (ARRI_LogC4, (0.0, 0.18), (0.0929, 0.2784)),
            (Log3G10, (-0.01, 0.0, 0.18, 1.0), (0.0, 0.091551, 0.333333, 0.493449)),
        )
        for func, linear_, expected in values:
            for lin, enc in zip(linear_, expected):
                with self.subTest(function=func.__name__, linear=lin):
                    # Half a unit in the last printed digit
                    places = len(repr(enc).split(".")[1]) if enc % 1 else 6
                    self.assertAlmostEqual(func((lin,) * 3)[0], enc, delta=0.5 * 10 ** -places + 1e-15)
        # LogC4, Appendix B: the code of 0 decodes to -0.0181 and the hardware maximum to 469.80
        self.assertAlmostEqual(ARRI_LogC4((0.0,) * 3, decode=True)[0], -0.0181, delta=5e-5)
        self.assertAlmostEqual(ARRI_LogC4((1.0,) * 3, decode=True)[0], 469.80, delta=5e-3)

    def test_round_trip(self):
        """Test encoding and decoding with every transfer function in the color space table, \
            including values on the linear segments near black"""
        functions = {id(i["transfer function"]): i["transfer function"] for i in COLOR_SPACES.values()}
        functions[id(HLG)] = HLG
        functions[id(DCDM)] = DCDM
        for func in functions.values():
            if func is ACESproxy:  # Quantized to integer code values
                continue
            # D-Log's decoding constants are its encoding constants inverted and rounded to 6 digits
            tol = 1e-6 if func is DJI_DLog else 1e-9
            for lin in (0.001, 0.005, 0.18, 0.9):
                with self.subTest(function=repr(func), linear=lin):
                    res = func(func((lin, lin, lin)), decode=True)
                    self.assertTrue(all_close(res, (lin, lin, lin), tol), res)

    def test_bt1886(self):
        """Test the BT.1886 EOTF (Annex 1) with a black level: V = 0 gives LB, V = 1 gives LW, and a mid
        value matches the formula, computed with mpmath for LW = 100 and LB = 0.1 cd/m^2"""
        display = {"bt1886": True, "LW": 100, "LB": 0.1}
        for func in (Rec709, Rec2020):
            with self.subTest(function=func.__name__):
                res = func((0.0, 0.5, 1.0), decode=True, **display)
                self.assertTrue(all_close(res, (0.1, 21.604911167389364, 100.0), 1e-12), res)
                res = func((0.1, 21.604911167389364, 100.0), **display)
                self.assertTrue(all_close(res, (0.0, 0.5, 1.0), 1e-12), res)
                # Scaling LW and LB together keeps the curve relative to white
                res = func((0.5, 0.5, 0.5), decode=True, bt1886=True, LW=1, LB=0.001)
                self.assertTrue(all_close(res, (0.21604911167389364,) * 3, 1e-12), res)
        for options, error in (({"LW": 1, "LB": 1}, ValueError), ({"LB": -0.1}, ValueError),
                               ({"LW": "1"}, TypeError), ({"LW": float("nan")}, ValueError)):
            with self.subTest(options=options), self.assertRaises(error):
                Rec709((0.5, 0.5, 0.5), decode=True, bt1886=True, **options)
        # LW and LB work only with bt1886, and the curves take no other options
        for options in ({"LW": 100}, {"LB": 0.1}, {"bt1866": True}, {"bt1886": True, "LX": 100}):
            for func in (Rec709, Rec2020):
                with self.subTest(function=func.__name__, options=options), self.assertRaises(TypeError):
                    func((0.5, 0.5, 0.5), decode=True, **options)

    def test_display_curves_in_converters(self):
        """Test that the converters pass pure_gamma and bt1886 to the transfer function: the shadows get darker,
        and the round trips stay exact"""
        self.assertAlmostEqual(sRGB((0.02,) * 3, decode=True, pure_gamma=True)[0], 0.02 ** 2.2, delta=1e-15)
        for space, option in ((ColorSpace.SRGB, {"pure_gamma": True}), (ColorSpace.DISPLAY_P3, {"pure_gamma": True}),
                              (ColorSpace.REC_709, {"bt1886": True}), (ColorSpace.REC_601_525, {"bt1886": True}),
                              (ColorSpace.REC_2020, {"bt1886": True, "LB": 0.001})):
            depth = 10 if space == ColorSpace.REC_2020 else 8
            with self.subTest(color_space=space.name):
                plain = RGB_to_XYZ((40, 60, 80), depth=depth, color_space=space)
                display = RGB_to_XYZ((40, 60, 80), depth=depth, color_space=space, **option)
                self.assertLess(display[1], plain[1])
                self.assertEqual(XYZ_to_RGB(display, depth=depth, color_space=space, **option), (40, 60, 80))

    def test_encoding_output(self):
        """Test the output types when encoding"""
        self.assertEqual(sRGB((0.5, 0.5, 0.5), output=RGBOut.ROUND), (188, 188, 188))
        self.assertEqual(sRGB((0.5, 0.5, 0.5), output=RGBOut.HEXP), "#bcbcbc")
        self.assertEqual(PQ((0.01, 0.01, 0.01), output=RGBOut.ROUND), (520, 520, 520))
        self.assertEqual(ACESproxy((0.18, 0.18, 0.18), output=RGBOut.ROUND), (426, 426, 426))
        # Rec. 709 at 10 bits: linear 0.5 encodes to code value 721.74
        self.assertEqual(Rec709((0.5, 0.5, 0.5), depth=10, output=RGBOut.ROUND), (722, 722, 722))
        res = Rec709((722, 722, 722), decode=True, depth=10)
        self.assertEqual(res, Rec709((722 / 1023,) * 3, decode=True))
        with self.assertRaises(TypeError):
            sRGB((0.5, 0.5, 0.5), output="round")

        # ACEScc encodes linear 0 below code value 0: round keeps it, hex can't hold it
        self.assertEqual(ACEScc((0., 0., 0.), output=RGBOut.ROUND), (-367, -367, -367))
        with self.assertRaises(ValueError):
            ACEScc((0., 0., 0.), output=RGBOut.HEX)


class TestColorUtils(unittest.TestCase):
    """Tests for the color utility functions"""

    def test_desaturate(self):
        """Test desaturating a color with every input type"""
        for i in ("hex", "hexp", "rgb", "normal"):
            with self.subTest(input_type=i):
                self.assertEqual(cu.desaturate(COLORS['yellow'][i]), "98a262")

    def test_return_rgb_rounding(self):
        """Test that return_RGB rounds halves towards +infinity, as CSS Color 4 does"""
        self.assertEqual(return_RGB((126.5, 0.5, 2.5), output=RGBOut.ROUND), (127, 1, 3))
        self.assertEqual(return_RGB((126.5, 0.5, 2.5), output=RGBOut.HEX), "7f0103")
        self.assertEqual(return_RGB((0.5, 0.5, 0.5), normalized_input=True, output=RGBOut.ROUND), (128, 128, 128))
        self.assertEqual(return_RGB((-2.5, 126.4, 1.5), clamp=False, output=RGBOut.ROUND), (-2, 126, 2))

    def test_rounding_sites(self):
        """Test that the other functions rounding R, G, B or alpha also round halves towards +infinity"""
        # Each product below is an exact half: 126.5 / 255 * 255 == 126.5 and 0.3 * 255 == 76.5
        self.assertEqual(RGB_to_Hex((126.5 / 255, 0.5 / 255, 2.5 / 255)), "#7f0103")
        self.assertEqual(return_RGBA((0.0, 0.0, 0.0, 0.3), RGBOut.ROUND), (0, 0, 0, 77))
        self.assertEqual(return_RGBA((0.0, 0.0, 0.0, 0.3), RGBOut.HEX), "0000004d")
        result = cu.interpolate_color((0, 0, 0), (253, 253, 253), output=RGBOut.DIRECT)
        self.assertEqual(result, (126.5, 126.5, 126.5))
        self.assertEqual(cu.interpolate_color((0, 0, 0), (253, 253, 253), output=RGBOut.ROUND), (127, 127, 127))
        # 0.1, 0.3 and 0.5 are 0.5, 1.5 and 2.5 steps of 51
        self.assertEqual(RGB_to_WebSafe((0.1, 0.3, 0.5)), (51, 102, 153))


class TestColorChanges(unittest.TestCase):
    """Tests for halve_color, change_color_brightness and saturate"""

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

    def test_saturate_negative(self):
        """Test that a negative value does the opposite, and the limits of `value`"""
        for mode in ColorModel:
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


class TestBlending(unittest.TestCase):
    """Tests for composite_colors (W3C Compositing 1, 5.1) and interpolate_color_with_alpha (CSS Color 4, 13.5)"""

    R, N = RGBOut.ROUND, RGBOut.NORMALIZED
    red, blue = (255, 0, 0), (0, 0, 255)

    def test_alpha_blend(self):
        """Test source-over: the alpha is a_s + a_b (1 - a_s), and each color counts as much as it covers"""
        self.assertEqual(cu.composite_colors((255, 128, 0, 51), (255, 255, 255, 204), output=self.R), (255, 225, 194, 214))
        self.assertEqual(cu.composite_colors("ff800033", "#ffffffcc"), "ffe1c2d6")
        self.assertEqual(cu.composite_colors(self.red, (0, 0, 255, 128), output=self.R), (*self.red, 255))
        self.assertEqual(cu.composite_colors((255, 0, 0, 0), (0, 0, 255, 128), output=self.R), (*self.blue, 128))
        self.assertEqual(cu.composite_colors((255, 0, 0, 0), (0, 0, 255, 0), output=self.R), (0, 0, 0, 0))
        # 0.5 of red, then 0.5 of blue under the other half: alpha 0.75, red 0.5 / 0.75, blue 0.25 / 0.75
        result = cu.composite_colors((1.0, 0.0, 0.0, 0.5), (0.0, 0.0, 1.0, 0.5), output=self.N)
        self.assertTrue(all_close(result, (2 / 3, 0.0, 1 / 3, 0.75), 1e-12), result)

    def test_blend(self):
        """Test the premultiplied mix: a fully transparent color doesn't pull the mix toward its color"""
        self.assertEqual(cu.interpolate_color_with_alpha((0.5, 0.0, 0.2), (1.0, 1.0, 0.6), output=self.N), (0.75, 0.5, 0.4, 1.0))
        self.assertEqual(cu.interpolate_color_with_alpha((0.5, 0.0, 0.2), (1.0, 1.0, 0.6)), "bf8066ff")
        self.assertEqual(cu.interpolate_color_with_alpha((255, 0, 0, 0), self.blue, output=self.R), (*self.blue, 128))
        self.assertEqual(cu.interpolate_color_with_alpha((255, 0, 0, 0), (0, 0, 255, 0), output=self.R), (0, 0, 0, 0))
        self.assertEqual(cu.interpolate_color_with_alpha(self.red, self.blue, percent=0, output=self.R), (*self.red, 255))
        self.assertEqual(cu.interpolate_color_with_alpha(self.red, self.blue, percent=100, output=RGBOut.HEXP), "#0000ffff")
        # Alpha 0.5 + 0.25 (1 - 0.5) = 0.625. Red 0.5 - 0.25 * 0.5 = 0.375 and blue 0.25, divided by it.
        result = cu.interpolate_color_with_alpha((1.0, 0.0, 0.0, 0.5), (0.0, 0.0, 1.0), percent=25, output=self.N)
        self.assertTrue(all_close(result, (0.6, 0.0, 0.4, 0.625), 1e-12), result)
        # 10 bits: 3 hex digits and codes 0-1023 for the alpha too
        self.assertEqual(cu.interpolate_color_with_alpha("3ff0000003ff", "0000003ff3ff", depth=10, output=self.R), (512, 0, 512, 1023))
        self.assertEqual(cu.interpolate_color_with_alpha("3ff0000003ff", "0000003ff000", depth=10), "3ff000000200")

    def test_rgba_input(self):
        """Test that the alpha is the 4th component, in the form of R, G and B, and that RGB is opaque"""
        self.assertEqual(check_RGBA("ff000080"), (1.0, 0.0, 0.0, 128 / 255))
        self.assertEqual(check_RGBA("#ff0000"), (1.0, 0.0, 0.0, 1.0))
        self.assertEqual(check_RGBA(numpy.array((0.0, 0.5, 1.0, 0.25))), (0.0, 0.5, 1.0, 0.25))
        self.assertEqual(check_RGBA((0, 0, 0)), (0.0, 0.0, 0.0, 1.0))

    def test_errors(self):
        """Test the alphas and percentages outside their ranges, and alphas of another form than R, G, B"""
        for kwargs in ({"percent": 101}, {"percent": 1.5}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                cu.interpolate_color_with_alpha(self.red, self.blue, **kwargs)
        for color in ((255, 0, 0, 256), (1.0, 0.0, 0.0, 1.5), (255, 0, 0, -1), "ff0000g0"):
            with self.subTest(color=color), self.assertRaises(ValueError):
                cu.composite_colors(color, self.blue)
        for color in ((255, 0, 0, 0.5), (1.0, 0.0, 0.0, 1), (255, 0, 0, True)):
            with self.subTest(color=color), self.assertRaises(TypeError):
                cu.interpolate_color_with_alpha(color, self.blue)
        with self.assertRaises(ValueError):
            cu.interpolate_color_with_alpha((255, 0, 0, 255, 255), self.blue)


class TestMeanColor(unittest.TestCase):
    """Tests for get_mean_color"""

    black_white = ((0, 0, 0), (255, 255, 255))

    def assert_gray(self, result, expected):
        """Checks a normalized gray result"""
        self.assertTrue(all_close(result, (expected,) * 3, 1e-9), result)

    def test_srgb(self):
        """Test the mean of the encoded values, and its rounding"""
        self.assertEqual(cu.get_mean_color(*self.black_white, output=RGBOut.DIRECT), (127.5, 127.5, 127.5))
        self.assertEqual(cu.get_mean_color(*self.black_white), "808080")
        # 126.5 rounds up, as CSS Color 4 rounds halves
        self.assertEqual(cu.get_mean_color((0, 0, 0), (253, 253, 253), output=RGBOut.ROUND), (127, 127, 127))
        self.assertEqual(cu.get_mean_color("ff0000", 0, 0, 255, "#00ff00", output=RGBOut.DIRECT), (85, 85, 85))

    def test_srgb_linear(self):
        """Test the mean in linear light: black and white give linear 0.5, encoded with the sRGB curve"""
        result = cu.get_mean_color(*self.black_white, space=MixSpace.SRGB_LINEAR, output=RGBOut.NORMALIZED)
        self.assert_gray(result, 1.055 * 0.5 ** (1 / 2.4) - 0.055)
        result = cu.get_mean_color((255, 0, 0), (0, 255, 0), space=MixSpace.SRGB_LINEAR, output=RGBOut.ROUND)
        self.assertEqual(result, (188, 188, 0))

    def test_lab(self):
        """Test the mean in Lab: black and white give L* 50, which is Y = (66 / 116) ** 3"""
        result = cu.get_mean_color(*self.black_white, space=MixSpace.LAB, output=RGBOut.NORMALIZED)
        self.assert_gray(result, 1.055 * ((66 / 116) ** 3) ** (1 / 2.4) - 0.055)
        self.assertTrue(all(isinstance(i, float) for i in result), result)

    def test_lab_matches_css(self):
        """Test the Lab mean against CSS Color 4's sample code (section 19), with its matrices and D50
        white. The sRGB matrix here has the 4-digit IEC values, so the results differ a little."""
        pairs = {
            ((0, 0, 255), (255, 255, 0)): (0.7587920645165688, 0.5364920657430983, 0.672719014632844),
            ((12, 200, 77), (240, 30, 190)): (0.6847530303278647, 0.5743481752615192, 0.5439418166964194),
        }
        for pair, expected in pairs.items():
            with self.subTest(colors=pair):
                result = cu.get_mean_color(*pair, space=MixSpace.LAB, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(result, expected, 1e-4), result)

    def test_css_d50(self):
        """Test the CSS D50 white: X = x / y and Z = (1 - x - y) / y from x = 0.3457, y = 0.3585, 2° only"""
        css_d50 = ILLUMINANTS[Observer.DEG_2][Illuminant.CSS_D50]
        self.assertTrue(all_close(css_d50, (0.9642956764, 1.0, 0.8251046025), 1e-10))
        self.assertNotIn(Illuminant.CSS_D50, ILLUMINANTS[Observer.DEG_10])

    def test_single_color_and_depth(self):
        """Test that one color is its own mean in every space, and a 10-bit input"""
        purple = COLORS['purple']['rgb']
        for space in MixSpace:
            with self.subTest(space=space):
                result = cu.get_mean_color(purple, space=space, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(result, COLORS['purple']['normal'], 1e-9), result)
        # (1023 + 0) / 2 = 511.5 rounds up to 512
        result = cu.get_mean_color((1023, 0, 0), (0, 0, 1023), depth=10, output=RGBOut.ROUND)
        self.assertEqual(result, (512, 0, 512))

    def test_errors(self):
        """Test the invalid inputs"""
        with self.assertRaises(ValueError):
            cu.get_mean_color(0, 0, 0, 255, 255)
        with self.assertRaises(ValueError):
            cu.get_mean_color()
        with self.assertRaises(TypeError):
            cu.get_mean_color(*self.black_white, space="lab")

    def test_float_input(self):
        """Test that float input isn't rounded to integers before the mean: 0.25 * 255 = 63.75"""
        result = cu.get_mean_color((0.5, 0.25, 1.0), (0.0, 0.25, 0.0), output=RGBOut.DIRECT)
        self.assertTrue(all_close(result, (63.75, 63.75, 127.5), 1e-9), result)


class TestMixing(unittest.TestCase):
    """Tests for the MixSpace option of interpolate_color and get_gradient"""

    black, white = (0, 0, 0), (255, 255, 255)
    pair = ((0, 0, 255), (255, 255, 0))

    def test_halfway_is_the_mean(self):
        """Test that the color halfway between two colors is their mean, in every space"""
        for space in MixSpace:
            with self.subTest(space=space):
                mean = cu.get_mean_color(*self.pair, space=space, output=RGBOut.NORMALIZED)
                halfway = cu.interpolate_color(*self.pair, factor=50, space=space, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(halfway, mean, 1e-12), halfway)
                gradient = cu.get_gradient(*self.pair, steps=1, space=space, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(gradient[1], mean, 1e-12), gradient)

    def test_spaces(self):
        """Test the middle of black and white: linear 0.5 encoded, and L* 50 (Y = (66 / 116) ** 3) encoded"""
        expected = {
            MixSpace.SRGB: 0.5,
            MixSpace.SRGB_LINEAR: 1.055 * 0.5 ** (1 / 2.4) - 0.055,
            MixSpace.LAB: 1.055 * ((66 / 116) ** 3) ** (1 / 2.4) - 0.055,
        }
        for space, value in expected.items():
            with self.subTest(space=space):
                result = cu.interpolate_color(self.black, self.white, space=space, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(result, (value,) * 3, 1e-9), result)

    def test_gradients(self):
        """Test that the gradient gives the colors of interpolate_color at equal steps in every space, with the
        inputs as they are"""
        for space in MixSpace:
            with self.subTest(space=space):
                gradient = cu.get_gradient(*self.pair, steps=4, space=space, output=RGBOut.NORMALIZED)
                expected = [cu.interpolate_color(*self.pair, factor=20 * step, space=space, output=RGBOut.NORMALIZED)
                            for step in range(6)]
                self.assertEqual(len(gradient), 6)
                self.assertEqual(gradient[0], (0.0, 0.0, 1.0))
                self.assertEqual(gradient[-1], (1.0, 1.0, 0.0))
                for color, color_expected in zip(gradient, expected):
                    self.assertTrue(all_close(color, color_expected, 1e-9), (color, color_expected))

    def test_gradients_through_colors(self):
        """Test that the gradient goes through every input color, with `steps` colors between each pair that
        are the gradient of that pair alone"""
        colors = ("0000ff", (255, 255, 0), (0.0, 0.5, 0.25), "#ff0000")
        for space in MixSpace:
            with self.subTest(space=space):
                gradient = cu.get_gradient(*colors, steps=3, space=space, output=RGBOut.NORMALIZED)
                self.assertEqual(len(gradient), 3 * 4 + 1)
                for pair in range(3):
                    expected = cu.get_gradient(*colors[pair:pair + 2], steps=3, space=space, output=RGBOut.NORMALIZED)
                    self.assertEqual(gradient[pair * 4:pair * 4 + 5], expected)

    def test_exact_halves(self):
        """Test that the gradient keeps exact halves: 26 + (203 - 26) * 3 / 6 = 114.5 rounds up to 115"""
        gradient = cu.get_gradient((0, 26, 0), (0, 203, 0), steps=5, output=RGBOut.ROUND)
        self.assertEqual(gradient[3], (0, 115, 0))

    def test_float_input(self):
        """Test that float input isn't rounded to integers first"""
        result = cu.interpolate_color((0.5, 0.25, 1.0), (0.0, 0.25, 0.0), output=RGBOut.DIRECT)
        self.assertTrue(all_close(result, (63.75, 63.75, 127.5), 1e-9), result)
        # 102.45 / 1023 is 25.537 at 8 bits; rounded to 10 bits first (102) it would give 25.425
        result = cu.convert_bit_depth((102.45 / 1023, 0.0, 1.0), base_depth=10, target_depth=8, output=RGBOut.ROUND)
        self.assertEqual(result, (26, 0, 255))
        # C and L of HCL scale with R, G and B, so DIRECT is 255 times HALF_NORMALIZED
        direct = RGB_to_HCL((0.5, 0.25, 1.0), output=HueOut.DIRECT)
        half = RGB_to_HCL((0.5, 0.25, 1.0), output=HueOut.HALF_NORMALIZED)
        self.assertTrue(all_close(direct, (half[0], half[1] * 255, half[2] * 255), 1e-9), direct)

    def test_errors(self):
        """Test that a space that isn't a MixSpace member raises, and that the gradients need 2 or more colors"""
        with self.assertRaises(TypeError):
            cu.interpolate_color(self.black, self.white, space="lab")
        with self.assertRaises(TypeError):
            cu.get_gradient(self.black, self.white, space="lab")
        # Fewer than 2 colors, and loose R, G, B values instead of colors
        for colors, error in (((), ValueError), ((self.black,), ValueError), ((0, 0, 0, 255, 255, 255), TypeError)):
            with self.subTest(colors=colors), self.assertRaises(error):
                cu.get_gradient(*colors)


class TestMonochromeSchemeAlt(unittest.TestCase):
    """Tests for make_monochrome_scheme_alt"""

    # Purple (120, 56, 213): HSL lightness (213 + 56) / 510 and chroma (213 - 56) / 255
    purple = COLORS['purple']['rgb']
    purple_lightness = 269 / 510
    purple_chroma = 157 / 255

    def scheme_hsl(self, color=purple, **options):
        """The HSL values (range 0-1) of the scheme, from normalized output so nothing is rounded"""
        scheme = cu.make_monochrome_scheme_alt(color, output=RGBOut.NORMALIZED, **options)
        return [RGB_to_HSL(rgb, output=HueOut.NORMALIZED) for rgb in scheme]

    def assert_lightness(self, scheme_hsl, expected):
        """Checks the lightness of every color of a scheme"""
        lightness = [L for _, _, L in scheme_hsl]
        self.assertTrue(all_close(lightness, expected, 1e-9), lightness)

    def test_defaults(self):
        """Test that the default scheme is fixed, keeps the hue and spaces the lightness evenly"""
        self.assertEqual(cu.make_monochrome_scheme_alt(self.purple), ['aa95ca', 'd3bcf4', '322446', '52209c'])
        self.assertEqual(cu.make_monochrome_scheme_alt(self.purple), cu.make_monochrome_scheme_alt(self.purple))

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

    def test_seed(self):
        """Test that a seed gives the same scheme and doesn't change the caller's random numbers"""
        options = {"step_variation": 0.05, "saturation_variation": 0.2, "seed": 5}
        self.assertEqual(cu.make_monochrome_scheme_alt(self.purple, **options),
                         cu.make_monochrome_scheme_alt(self.purple, **options))

        random.seed(3)
        expected = random.random()
        random.seed(3)
        cu.make_monochrome_scheme_alt(self.purple, step_variation=0.05, seed=None)
        self.assertEqual(random.random(), expected)

    def test_grays(self):
        """Test that a gray gives grays"""
        for options in ({}, {"keep_chroma": True}, {"seed": None, "step_variation": 0.05}):
            for gray in ((0, 0, 0), COLORS['gray']['rgb'], (255, 255, 255)):
                with self.subTest(gray=gray, **options):
                    for R, G, B in cu.make_monochrome_scheme_alt(gray, output=RGBOut.ROUND, **options):
                        self.assertTrue(R == G == B, (R, G, B))

    def test_new_colors_and_depth(self):
        """Test the number of colors and a 10-bit input"""
        self.assertEqual(len(cu.make_monochrome_scheme_alt(self.purple, new_colors=1)), 1)
        self.assertEqual(len(cu.make_monochrome_scheme_alt(self.purple, new_colors=7)), 7)

        ten_bit = cu.make_monochrome_scheme_alt((1000, 500, 10), depth=10, output=RGBOut.NORMALIZED)
        floats = cu.make_monochrome_scheme_alt((1000 / 1023, 500 / 1023, 10 / 1023), output=RGBOut.NORMALIZED)
        for result, expected in zip(ten_bit, floats):
            self.assertTrue(all_close(result, expected, 1e-12), (result, expected))

    def test_errors(self):
        """Test the invalid options"""
        for options in ({"new_colors": 0}, {"step": -0.1}, {"growth": 0}, {"step_variation": -0.1},
                        {"saturation_variation": -0.1}, {"lightness_range": (0.9, 0.1)},
                        {"lightness_range": (0, 1.2)}):
            with self.subTest(**options), self.assertRaises(ValueError):
                cu.make_monochrome_scheme_alt(self.purple, **options)


class TestComboConverters(unittest.TestCase):
    """Tests for the conversions between HSV, HSL, HSI and HSP that go through RGB"""

    def test_hsv_to_hsi(self):
        """Test HSV->HSI conversion"""
        self.assertEqual(HSV_to_HSI(COLORS['blue']['hsv']), (215, 38, 50))

        res = HSV_to_HSI(*COLORS['blue']['hsv'], output=HueOut.DIRECT)
        self.assertTrue(all_close(res, (215.0, 38.49821215733016, 50.34), 1e-9), res)

        res = HSV_to_HSI(COLORS['blue']['hsv_norm'], output=HueOut.NORMALIZED)
        expected = (0.5972222222222221, 0.3849821215733016, 0.5034)
        self.assertTrue(all_close(res, expected, 1e-9), res)

        res = HSV_to_HSI(*COLORS['blue']['hsv_h-norm'], output=HueOut.HALF_NORMALIZED)
        self.assertTrue(all_close(res, (215, 0.3849821215733016, 0.5034), 1e-9), res)

    def test_hsi_to_hsv(self):
        """Test HSI->HSV conversion"""
        self.assertEqual(HSI_to_HSV(COLORS['yellow']['hsi']), (69, 44, 64))

        res = HSI_to_HSV(*COLORS['yellow']['hsi'], output=HueOut.DIRECT)
        self.assertTrue(all_close(res, (69.0, 44.40457501681992, 63.87216216216216), 1e-9), res)

        res = HSI_to_HSV(*COLORS['yellow']['hsi_norm'], output=HueOut.NORMALIZED)
        expected = (0.19166666666666668, 0.4440457501681992, 0.6387216216216216)
        self.assertTrue(all_close(res, expected, 1e-9), res)

        res = HSI_to_HSV(*COLORS['yellow']['hsi_h-norm'], output=HueOut.HALF_NORMALIZED)
        self.assertTrue(all_close(res, (69, 0.4440457501681992, 0.6387216216216216), 1e-9), res)


class TestRoundTrips(unittest.TestCase):
    """RGB -> model -> RGB for every model, over a grid of 4,096 colors (every 17th 8-bit code value)"""

    GRID = [(R / 255, G / 255, B / 255) for R in range(0, 256, 17) for G in range(0, 256, 17)
            for B in range(0, 256, 17)]
    N = RGBOut.NORMALIZED
    PAIRS = {
        "HSL": lambda c: HSL_to_RGB(RGB_to_HSL(c, output=HueOut.NORMALIZED), output=RGBOut.NORMALIZED),
        "HLS": lambda c: HLS_to_RGB(RGB_to_HLS(c, output=HueOut.NORMALIZED), output=RGBOut.NORMALIZED),
        "HSV": lambda c: HSV_to_RGB(RGB_to_HSV(c, output=HueOut.NORMALIZED), output=RGBOut.NORMALIZED),
        "HSI": lambda c: HSI_to_RGB(RGB_to_HSI(c, output=HueOut.NORMALIZED), output=RGBOut.NORMALIZED),
        "HSP": lambda c: HSP_to_RGB(RGB_to_HSP(c, output=HueOut.NORMALIZED), output=RGBOut.NORMALIZED),
        "HCL": lambda c: HCL_to_RGB(RGB_to_HCL(c, output=HueOut.NORMALIZED), big_float=False,
                                    output=RGBOut.NORMALIZED),
        "IHLS": lambda c: IHLS_to_RGB(RGB_to_IHLS(c, output=HueOut.NORMALIZED), output=RGBOut.NORMALIZED),
        "XYZ": lambda c: XYZ_to_RGB(RGB_to_XYZ(c, output=ScaleOut.NORMALIZED), big_float=False,
                                    output=RGBOut.NORMALIZED),
        "Lab": lambda c: Lab_to_RGB(RGB_to_Lab(c), output=RGBOut.NORMALIZED),
        "Yxy": lambda c: Yxy_to_RGB(RGB_to_Yxy(c, output=ScaleOut.NORMALIZED), big_float=False,
                                    output=RGBOut.NORMALIZED),
        "Y'CbCr": lambda c: YCbCr_to_RGB(RGB_to_YCbCr(c, output=ScaleOut.NORMALIZED), output=RGBOut.NORMALIZED),
        "CMYK": lambda c: CMYK_to_RGB(RGB_to_CMYK(c, output=ScaleOut.NORMALIZED), output=RGBOut.NORMALIZED),
        "CMYK PostScript": lambda c: CMYK_to_RGB(
            RGB_to_CMYK(c, formula=CMYKFormula.POSTSCRIPT, output=ScaleOut.NORMALIZED),
            formula=CMYKFormula.POSTSCRIPT, output=RGBOut.NORMALIZED),
    }

    def test_round_trips(self):
        """Test that every model gives the color back to within 1e-13"""
        for model, round_trip in self.PAIRS.items():
            with self.subTest(model=model):
                worst = max(max(abs(i - j) for i, j in zip(round_trip(color), color)) for color in self.GRID)
                self.assertLess(worst, 1e-13)

    def test_hcl_depths(self):
        """Test that HCL in code values gives the color back at any depth: C and L scale with the depth"""
        for depth, color in ((8, (200, 120, 40)), (10, (800, 480, 160)), (16, (51400, 30840, 10280))):
            with self.subTest(depth=depth):
                HCL = RGB_to_HCL(color, depth=depth)
                RGB = HCL_to_RGB(HCL, depth=depth, output=RGBOut.DIRECT)
                self.assertLess(max(abs(i - j) for i, j in zip(RGB, color)), 1e-9)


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

    def test_other_checks(self):
        """Test that the other checks reject bools, NaN and wrong counts too"""
        for call in (lambda: check_XYZ((True, 50, 50)), lambda: check_XYZ((50.0, float("nan"), 50.0)),
                     lambda: HSL_to_RGB(0, True, 50), lambda: CMYK_to_RGB(0, 0, 0), lambda: CMYK_to_RGB(0, 0, 0, True),
                     lambda: RGB_to_CMYK(0.5, 0.5, float("nan")), lambda: YCbCr_to_RGB(16, 128, True),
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
                                           (cu.make_monochrome_scheme_alt, "new_colors", 0),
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
        H = RGB_to_HCL(200, 100, 50)[0]
        self.assertEqual(RGB_to_HCL(200, 100, 50, gamma=0), (H, 100.0, 100.0))
        self.assertTrue(all_close(HCL_to_RGB(H, 100.0, 100.0, gamma=0, output=RGBOut.DIRECT), (200, 100, 50), 1e-9))
        for function, color in ((RGB_to_HCL, (200, 100, 50)), (HCL_to_RGB, (20, 100, 100))):
            for kwargs in ({"gamma": -1}, {"Y0": 0}, {"Y0": -100}, {"gamma": True}, {"Y0": float("inf")}):
                with self.subTest(function=function.__name__, **kwargs), self.assertRaises((TypeError, ValueError)):
                    function(*color, **kwargs)
        # Only floats limit gamma / Y0: a white's L overflows from about 703 with 8 bits. Min 0 gives Q = 1.
        self.assertEqual(RGB_to_HCL(255, 128, 0, gamma=1e6)[1:], (170.0, 127.5))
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


class TestOutputs(unittest.TestCase):
    """Tests for the output forms: tuples of Python numbers, rounded halves up"""

    def test_python_numbers_and_tuples(self):
        """Test that every result is a tuple of Python ints or floats, never numpy numbers or lists"""
        results = (XYZ_to_RGB(40.0, 50.0, 30.0, output=RGBOut.NORMALIZED), RGB_to_XYZ('7838d5'),
                   RGB_to_IHLS('7838d5', output=HueOut.DIRECT), RGB_to_Lab('7838d5'), RGB_to_Yxy('7838d5'),
                   Lab_to_XYZ(50, 10, 10), RGB_to_CMYK('7838d5'), check_HSW([200, 50, 50]),
                   return_scale([0.1, 0.2, 0.3], ScaleOut.DIRECT))
        for result in results:
            with self.subTest(result=result):
                self.assertIs(type(result), tuple)
                self.assertTrue(all(type(i) in (int, float) for i in result), result)
        self.assertEqual(return_scale([0.01, 0.02, 0.03], ScaleOut.ROUND), (1, 2, 3))

    def test_return_scale(self):
        """Test the scale and the rounding of each value"""
        values = (0.2, 0.31271, 0.32902)
        self.assertEqual(return_scale(values, ScaleOut.ROUND, scales=(100, 1, 1), rounded=(True, False, False)),
                         (20, 0.31271, 0.32902))
        self.assertEqual(return_scale(values, ScaleOut.NORMALIZED), values)
        self.assertEqual(return_scale((0.5,), ScaleOut.DIRECT, scales=360), (180.0,))
        with self.assertRaises(TypeError):
            return_scale(values, RGBOut.ROUND)

    def test_halves_round_up(self):
        """Test that the hue, scale and Lab outputs round halves up, as return_RGB does"""
        # (0, 3, 24) has the hue 232.5 and the lightness 4.70588...
        self.assertEqual(RGB_to_HSL(0, 3, 24), (233, 100, 5))
        self.assertEqual(RGB_to_HSL(0, 3, 24, output=HueOut.HALF_NORMALIZED)[0], 233)
        self.assertEqual(cu.get_hue(0, 3, 24, output=ScaleOut.ROUND), 233)
        self.assertEqual(XYZ_to_Yxy(12.5, 12.5, 12.5, output=ScaleOut.ROUND)[0], 13)
        self.assertEqual(return_scale((0.025, -0.025), ScaleOut.ROUND), (3, -2))

    def test_noisy_halves_round_up(self):
        """Test that the hue models round up exact halves that float noise puts a hair below .5"""
        # The hue of (0, 120, 7) is 123.5, the HSL saturation of (7, 9, 105) and the HSV one of (7, 9, 56) 87.5
        self.assertEqual(RGB_to_HSL(0, 120, 7)[0], 124)
        self.assertEqual(RGB_to_HLS(0, 120, 7, output=HueOut.HALF_NORMALIZED)[0], 124)
        self.assertEqual(cu.get_hue(0, 120, 7, output=ScaleOut.ROUND), 124)
        self.assertEqual(RGB_to_HSL(7, 9, 105)[1], 88)
        self.assertEqual(RGB_to_HSV(7, 9, 56)[1], 88)

    def test_noisy_code_value_halves_round_up(self):
        """Test that code values round up exact halves that float noise puts a hair below .5, at any depth"""
        # G of HSV (20, 100, 50) is 255 / 6 = 42.5. At 24 bits, G of HSV (2, 100, 100) is 1118481 / 2, and
        # the noise there is larger than at 8 bits, so the margin has to grow with the value.
        self.assertEqual(HSV_to_RGB(20, 100, 50), (128, 43, 0))
        self.assertEqual(HSV_to_RGB(2, 100, 100, depth=24)[1], 559241)

    def test_gray_hue(self):
        """Test that a gray's hue is 0, as a float except for ROUND"""
        self.assertEqual(cu.get_hue(5, 5, 5), 0.0)
        self.assertIs(type(cu.get_hue(5, 5, 5)), float)
        self.assertIs(type(cu.get_hue(5, 5, 5, output=ScaleOut.ROUND)), int)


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
            colors = cu.make_analogous_scheme(200, 60, 60, output_colors=7, seed=seed, lightness_range=(5, 20),
                                         saturation_range=(10, 40), output=RGBOut.NORMALIZED)
            del colors[3]  # The input, in the middle
            hsl = [RGB_to_HSL(i, output=HueOut.NORMALIZED) for i in colors]
            self.assertTrue(all(0.05 - 1e-9 <= L <= 0.2 + 1e-9 for _, _, L in hsl), hsl)
            self.assertTrue(all(0.1 - 1e-9 <= S <= 0.4 + 1e-9 for _, S, _ in hsl), hsl)
        # Both ends are included: a range of one value gives that value. The input comes first here.
        colors = cu.make_analogous_scheme(200, 60, 60, output_colors=2, seed=1, lightness_range=(50, 50),
                                     saturation_range=(100, 100), output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(RGB_to_HSL(colors[1], output=HueOut.NORMALIZED)[1:], (1.0, 0.5), 1e-12))
        for ranges in ({"lightness_range": (20, 5)}, {"saturation_range": (0, 101)},
                       {"lightness_range": (5, 6), "output_colors": 4}, {"saturation_range": (5.0, 50)}):
            with self.subTest(**ranges), self.assertRaises((TypeError, ValueError)):
                cu.make_analogous_scheme(200, 60, 60, **ranges)

    def test_scheme_values(self):
        """Test that make_monochrome_scheme's values have no repeats and stay in 5-99"""
        for seed in range(100):
            colors = cu.make_monochrome_scheme(200, 60, 60, new_colors=20, seed=seed, output=RGBOut.ROUND)
            self.assertEqual(len(set(colors)), 20)


class TestGamut(unittest.TestCase):
    """Tests for the Gamut options of HSI_to_RGB, IHLS_to_RGB and the XYZ to RGB functions"""

    def test_hsi(self):
        """Test HSI (0, 1.0, 0.9), which needs R = 2.7"""
        self.assertEqual(HSI_to_RGB(0.0, 1.0, 0.9), (255, 0, 0))
        result = HSI_to_RGB(0.0, 1.0, 0.9, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, (2.7, 0.0, 0.0), 1e-12), result)
        for output in (RGBOut.ROUND, RGBOut.HEX, RGBOut.HEXP):
            with self.subTest(output=output), self.assertRaises(ValueError):
                HSI_to_RGB(0.0, 1.0, 0.9, gamut=Gamut.KEEP, output=output)
        # Colors inside the RGB range are the same with both
        self.assertEqual(HSI_to_RGB(0.5, 0.5, 0.5, gamut=Gamut.KEEP), HSI_to_RGB(0.5, 0.5, 0.5))
        with self.assertRaises(TypeError):
            HSI_to_RGB(0.0, 1.0, 0.9, gamut="keep")

    def test_ihls(self):
        """Test an IHLS color outside the RGB range"""
        result = IHLS_to_RGB(0.0, 0.9, 1.0, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
        self.assertGreater(max(result), 1.0)
        self.assertEqual(IHLS_to_RGB(0.0, 0.9, 1.0, output=RGBOut.NORMALIZED),
                         tuple(min(max(i, 0.0), 1.0) for i in result))

    def test_xyz(self):
        """Test Rec. 2020 green, which is outside sRGB, in the XYZ to RGB functions"""
        normalized = {"big_float": False, "output": RGBOut.NORMALIZED}
        green = RGB_to_XYZ(0.0, 1.0, 0.0, color_space=ColorSpace.REC_2020, output=ScaleOut.NORMALIZED)
        self.assertEqual(XYZ_to_RGB(green, **normalized), (0.0, 1.0, 0.0))
        kept = XYZ_to_RGB(green, gamut=Gamut.KEEP, **normalized)
        self.assertTrue(kept[0] < 0 and kept[1] > 1 and kept[2] < 0, kept)
        # The kept values go back to the same Rec. 2020 green
        back = XYZ_to_RGB(RGB_to_XYZ(kept, output=ScaleOut.NORMALIZED), color_space=ColorSpace.REC_2020,
                          gamut=Gamut.KEEP, **normalized)
        self.assertTrue(all_close(back, (0.0, 1.0, 0.0), 1e-12), back)
        for output in (RGBOut.ROUND, RGBOut.HEX, RGBOut.HEXP):
            with self.subTest(output=output), self.assertRaises(ValueError):
                XYZ_to_RGB(green, big_float=False, gamut=Gamut.KEEP, output=output)
        with self.assertRaises(TypeError):
            XYZ_to_RGB(green, big_float=False, gamut="keep")

    def test_rounding_keep(self):
        """Test that KEEP raises for a rounded output only if a value rounds to a code outside the range"""
        # The D65 white is G = 1.0000097 in sRGB: 255.0025 at 8 bits, 65535.63 at 16 bits
        white = (95.047, 100.0, 108.883)
        self.assertEqual(XYZ_to_RGB(white, gamut=Gamut.KEEP), (255, 255, 255))
        self.assertEqual(XYZ_to_RGB(white, gamut=Gamut.KEEP, output=RGBOut.HEX), "ffffff")
        with self.assertRaises(ValueError):
            XYZ_to_RGB(white, depth=16, gamut=Gamut.KEEP)

    def test_scene_referred(self):
        """Test that CLIP keeps the linear values above 1 of a log space, which encode inside 0-1"""
        options = {"color_space": ColorSpace.ARRI_WIDE_GAMUT_3, "EI": 1600}
        XYZ = RGB_to_XYZ(0.4, 0.5, 0.6, output=ScaleOut.NORMALIZED, **options)
        result = XYZ_to_RGB(XYZ, big_float=False, output=RGBOut.NORMALIZED, **options)
        self.assertTrue(all_close(result, (0.4, 0.5, 0.6), 1e-12), result)

    def test_adobe_rgb(self):
        """Test that KEEP makes Adobe RGB -> sRGB -> Adobe RGB exact, while CLIP loses Adobe RGB green's
        negative R and B in sRGB (-0.398 and -0.043 linear)"""
        to_srgb = {"source": ColorSpace.ADOBE_RGB, "target": ColorSpace.SRGB, "output": RGBOut.NORMALIZED}
        to_adobe = {"source": ColorSpace.SRGB, "target": ColorSpace.ADOBE_RGB, "output": RGBOut.NORMALIZED}
        in_srgb = RGB_to_RGB(0.0, 1.0, 0.0, gamut=Gamut.KEEP, **to_srgb)
        self.assertLess(max(in_srgb[0], in_srgb[2]), 0)
        result = RGB_to_RGB(in_srgb, gamut=Gamut.KEEP, **to_adobe)
        # Adobe RGB's pure power curve encodes a float error of 1e-16 at 0 as about 1e-7
        self.assertTrue(all_close(result, (0.0, 1.0, 0.0), 1e-6), result)
        clipped = RGB_to_RGB(RGB_to_RGB(0.0, 1.0, 0.0, **to_srgb), **to_adobe)
        self.assertFalse(all_close(clipped, (0.0, 1.0, 0.0), 1e-4), clipped)

    def test_lab_and_yxy(self):
        """Test the gamut argument of Lab_to_RGB and Yxy_to_RGB"""
        normalized = RGBOut.NORMALIZED
        kept = Lab_to_RGB(50, 90, 0, gamut=Gamut.KEEP, output=normalized)
        self.assertLess(min(kept), 0)
        self.assertEqual(Lab_to_RGB(50, 90, 0, output=normalized), tuple(max(i, 0.0) for i in kept))
        kept = Yxy_to_RGB(0.2, 0.17, 0.7, big_float=False, gamut=Gamut.KEEP, output=normalized)
        self.assertLess(min(kept), 0)

    def test_map_color_js(self):
        """Test MAP against Color.js 0.7.1's toGamut with the "css" method (CSS Color 4, 14.2.2), to sRGB and
        Display P3. The colors are Display P3 and Rec. 2020 primaries and OkLCh colors."""
        css_d65 = Illuminant.CSS_D65
        options = {"big_float": False, "illuminant": css_d65, "gamut": Gamut.MAP, "output": RGBOut.NORMALIZED}
        for space, color, in_srgb, in_p3 in (
                (ColorSpace.DISPLAY_P3, (0.0, 1.0, 0.0), (0.0, 0.9857637107710325, 0.1597424439734371), None),
                (ColorSpace.DISPLAY_P3, (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), None),
                (ColorSpace.REC_2020, (0.0, 1.0, 0.0), (0.0, 0.9473440908897225, 0.44628054350229934),
                 (0.0, 0.9740718107126568, 0.3744480224385998)),
                (ColorSpace.REC_2020, (1.0, 0.0, 1.0), (1.0, 0.33719950539850413, 0.9070299145450834),
                 (1.0, 0.1971251195806204, 0.9435567218434088)),
                ("oklch", (0.9, 0.3, 260), (0.7665252943794596, 0.8767424821461589, 1.0),
                 (0.7816394082408229, 0.8732903485614475, 1.0)),
                ("oklch", (0.2, 0.25, 300), (0.1319889959654002, 0.0, 0.27332753469520815),
                 (0.11600138189484419, 0.0, 0.266860567205872)),
                ("oklch", (0.97, 0.2, 100), (1.0, 0.97002650262781, 0.44777975184150526),
                 (1.0, 0.9728906808129062, 0.4944115538739097)),
                ("oklch", (0.8, 0.15, 180), (0.0, 0.864120378540414, 0.758197679044292),
                 (0.3722703573672423, 0.8509916579939606, 0.7606098186189265))):
            if space == "oklch":
                XYZ = Oklab_to_XYZ(OkLCh_to_Oklab(color), xyz_illuminant=css_d65, output=ScaleOut.NORMALIZED)
            else:
                XYZ = RGB_to_XYZ(color, color_space=space, illuminant=css_d65, output=ScaleOut.NORMALIZED)
            with self.subTest(space=space, color=color):
                result = XYZ_to_RGB(XYZ, color_space=ColorSpace.SRGB, **options)
                self.assertTrue(all_close(result, in_srgb, 1e-12), result)
                if in_p3 is not None:
                    result = XYZ_to_RGB(XYZ, color_space=ColorSpace.DISPLAY_P3, **options)
                    self.assertTrue(all_close(result, in_p3, 1e-12), result)

    def test_map_outside_the_locus(self):
        """Test MAP for colors whose XYZ is negative, against Color.js: Display P3 red (Z = -3e-17) and
        OkLCh (0.7, 0.4, 30) (Z = -0.058)"""
        normalized = RGBOut.NORMALIZED
        XYZ = RGB_to_XYZ(1.0, 0.0, 0.0, color_space=ColorSpace.DISPLAY_P3, illuminant=Illuminant.CSS_D65,
                         output=ScaleOut.NORMALIZED)
        result = XYZ_to_RGB(XYZ, big_float=False, illuminant=Illuminant.CSS_D65, gamut=Gamut.MAP, output=normalized)
        self.assertTrue(all_close(result, (1.0, 0.04456951620418833, 0.04593161114017428), 1e-12), result)
        result = Oklab_to_RGB(OkLCh_to_Oklab(0.7, 0.4, 30), gamut=Gamut.MAP, output=normalized)
        self.assertTrue(all_close(result, (1.0, 0.345135078748321, 0.26457511225176483), 1e-12), result)

    def test_map_inside_white_and_black(self):
        """Test that MAP doesn't change colors inside the gamut, and gives white above the white's lightness
        and black at Oklab lightness 0 or less"""
        options = {"big_float": False, "output": RGBOut.NORMALIZED}
        for color in ((0.2, 0.5, 0.7), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)):
            with self.subTest(color=color):
                XYZ = RGB_to_XYZ(color, output=ScaleOut.NORMALIZED)
                self.assertEqual(XYZ_to_RGB(XYZ, gamut=Gamut.MAP, **options),
                                 XYZ_to_RGB(XYZ, gamut=Gamut.KEEP, **options))
        # sRGB white comes back from XYZ with float noise, up to 4e-16 above 1: it counts as inside, as with
        # CLIP. DCI-P3-P yellow is lighter in Oklab than its white, and stays yellow.
        white = RGB_to_XYZ(1.0, 1.0, 1.0, output=ScaleOut.NORMALIZED)
        self.assertEqual(XYZ_to_RGB(white, gamut=Gamut.MAP, **options), XYZ_to_RGB(white, **options))
        p3_p = {"color_space": ColorSpace.DCI_P3_P, "illuminant": Illuminant.CSS_D65}
        yellow = RGB_to_XYZ(1.0, 1.0, 0.0, output=ScaleOut.NORMALIZED, **p3_p)
        self.assertEqual(XYZ_to_RGB(yellow, gamut=Gamut.MAP, output=RGBOut.ROUND, big_float=False, **p3_p),
                         (255, 255, 0))
        # The D65 white of the table is G = 1.0000097 in sRGB, outside: it gives the white
        self.assertEqual(XYZ_to_RGB(95.047, 100.0, 108.883, gamut=Gamut.MAP, output=RGBOut.NORMALIZED),
                         (1.0, 1.0, 1.0))
        for mapping in GamutMapping:
            with self.subTest(mapping=mapping):
                self.assertEqual(map_gamut((2.0, 1.5, 1.5), ColorSpace.SRGB, Adaptation.BRADFORD, mapping),
                                 (1.0, 1.0, 1.0))
                self.assertEqual(map_gamut((-0.1, -0.1, -0.1), ColorSpace.SRGB, Adaptation.BRADFORD, mapping),
                                 (0.0, 0.0, 0.0))

    def test_map_hsi_and_ihls(self):
        """Test MAP in HSI_to_RGB and IHLS_to_RGB, which take their R, G, B as sRGB, against Color.js. Colors
        inside the RGB range are the same as with CLIP."""
        normalized = RGBOut.NORMALIZED
        for hsi, expected in (((0.0, 1.0, 0.5), (1.0, 0.7171440955906974, 0.664665925394912)),
                              ((0.6, 0.8, 0.6), (0.24154138058745056, 0.5524102224840541, 1.0))):
            with self.subTest(hsi=hsi):
                result = HSI_to_RGB(hsi, gamut=Gamut.MAP, output=normalized)
                self.assertTrue(all_close(result, expected, 1e-12), result)
        result = IHLS_to_RGB(0.3, 0.4, 0.9, gamut=Gamut.MAP, output=normalized)
        self.assertTrue(all_close(result, (0.21593258834933615, 0.5935046772239663, 0.0), 1e-12), result)
        self.assertEqual(HSI_to_RGB(0.5, 0.5, 0.5, gamut=Gamut.MAP, output=normalized),
                         HSI_to_RGB(0.5, 0.5, 0.5, output=normalized))
        # Lighter than white, the brightest HSI red gives white
        self.assertEqual(HSI_to_RGB(0.0, 1.0, 0.9, gamut=Gamut.MAP), (255, 255, 255))
        self.assertEqual(IHLS_to_RGB(0.3, 0.4, 0.9, gamut=Gamut.MAP, output=RGBOut.HEX), "379700")

    def test_map_scene_referred(self):
        """Test MAP in a log space: linear values above 1 that encode inside 0-1 are inside its gamut"""
        options = {"color_space": ColorSpace.ARRI_WIDE_GAMUT_3, "EI": 800}
        XYZ = RGB_to_XYZ(0.4, 0.5, 0.6, output=ScaleOut.NORMALIZED, **options)
        result = XYZ_to_RGB(XYZ, big_float=False, gamut=Gamut.MAP, output=RGBOut.NORMALIZED, **options)
        self.assertTrue(all_close(result, (0.4, 0.5, 0.6), 1e-12), result)
        # A bright color outside the gamut keeps its lightness instead of becoming white
        for mapping in (GamutMapping.BINARY_SEARCH, GamutMapping.RAY_TRACE):
            with self.subTest(mapping=mapping):
                result = map_gamut((4.0, -0.3, 4.0), ColorSpace.ARRI_WIDE_GAMUT_3, Adaptation.BRADFORD, mapping, EI=800)
                self.assertTrue(all(0 <= i <= 1 for i in result) and result != (1.0, 1.0, 1.0), result)

    def test_map_ray_trace_color_js(self):
        """Test GamutMapping.RAY_TRACE against Color.js 0.7.1's toGamut with the "raytrace" method (CSS Color 4,
        14.2.6), for OkLCh colors to sRGB and Display P3"""
        options = {"gamut": Gamut.MAP, "mapping": GamutMapping.RAY_TRACE, "output": RGBOut.NORMALIZED}
        for oklch, in_srgb, in_p3 in (
                ((0.7, 0.4, 30), (0.9999999999999997, 0.3962424693560374, 0.31821473116208315),
                 (0.9999999999999994, 0.34975571215655454, 0.258413047061154)),
                ((0.5, 0.3, 264), (0.01085516665679075, 0.24693882007911389, 0.9999999999999999),
                 (0.06983979694992934, 0.20764433989274284, 0.9999999999999997)),
                ((0.3, 0.25, 150), (-4.258399188827866e-16, 0.2221823944687869, 0.08339846534133413),
                 (-6.219504078419646e-16, 0.23047798199755254, 0.0567782990769456)),
                ((0.45, 0.35, 280), (0.29561558569431917, 3.0032920594891265e-15, 0.8955852637936332),
                 (0.2683336014683445, 1.3447576385772208e-16, 0.8672287892917223)),
                ((0.2, 0.2, 20), (0.19509346397892885, -1.7684963736497307e-17, 0.023319168174449553),
                 (0.18519564274277303, 6.7412980579717454e-18, 0.021102541151283502)),
                ((0.65, 0.3, 140), (0.20311680612030797, 0.6715601453131461, 2.4205637494389974e-15),
                 (0.2982329456862383, 0.6758579132532673, 1.5240586570541835e-15))):
            with self.subTest(oklch=oklch):
                result = OkLCh_to_RGB(oklch, color_space=ColorSpace.SRGB, **options)
                self.assertTrue(all_close(result, in_srgb, 1e-12), result)
                result = OkLCh_to_RGB(oklch, color_space=ColorSpace.DISPLAY_P3, **options)
                self.assertTrue(all_close(result, in_p3, 1e-12), result)

    def test_map_edge_seeker(self):
        """Test GamutMapping.EDGE_SEEKER: the table's cusps are the primaries and secondaries, so a color of their
        lightness and hue with more chroma gives them back. Other colors come close to RAY_TRACE's results."""
        options = {"gamut": Gamut.MAP, "mapping": GamutMapping.EDGE_SEEKER, "output": RGBOut.NORMALIZED}
        for space in (ColorSpace.SRGB, ColorSpace.DISPLAY_P3, ColorSpace.REC_2020):
            for color in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
                          (1.0, 1.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 1.0)):
                with self.subTest(space=space, color=color):
                    L, C, H = RGB_to_OkLCh(color, color_space=space)
                    result = OkLCh_to_RGB(L, 1.5 * C, H, color_space=space, **options)
                    # sRGB blue is at a hue fold of the table: it comes back to about 1e-9, and how
                    # close depends on the numpy build, whose pinv results differ in the last digit
                    self.assertTrue(all_close(result, color, 1e-8), result)
        ray_trace = options | {"mapping": GamutMapping.RAY_TRACE}
        for oklch in ((0.7, 0.4, 30), (0.9, 0.3, 100), (0.6, 0.37, 330), (0.8, 0.2, 200), (0.45, 0.35, 280)):
            with self.subTest(oklch=oklch):
                result = RGB_to_Oklab(OkLCh_to_RGB(oklch, **options))
                self.assertLess(get_DeltaE_OK(result, RGB_to_Oklab(OkLCh_to_RGB(oklch, **ray_trace))), 0.001)

    def test_map_errors(self):
        """Test that EDGE_SEEKER raises for the color spaces its table can't be built for, even for a color
        inside the gamut, and that `mapping` must be a GamutMapping member"""
        for space in (ColorSpace.PROPHOTO, ColorSpace.ACES2065_1, ColorSpace.ARRI_WIDE_GAMUT_3):
            with self.subTest(space=space), self.assertRaises(ValueError):
                XYZ_to_RGB(50, 50, 50, color_space=space, gamut=Gamut.MAP, mapping=GamutMapping.EDGE_SEEKER)
        with self.assertRaises(TypeError):
            XYZ_to_RGB(50, 50, 50, gamut=Gamut.MAP, mapping="ray trace")
        with self.assertRaises(TypeError):
            HSI_to_RGB(0.0, 1.0, 0.9, gamut=Gamut.MAP, mapping=2)

    def test_is_in_gamut(self):
        """Test is_in_gamut: float noise at the white counts as inside, and wider primaries are outside"""
        normalized = {"big_float": False}
        self.assertTrue(is_in_gamut(RGB_to_XYZ(1.0, 1.0, 1.0, output=ScaleOut.NORMALIZED), **normalized))
        green = RGB_to_XYZ(0.0, 1.0, 0.0, color_space=ColorSpace.DISPLAY_P3, output=ScaleOut.NORMALIZED)
        self.assertFalse(is_in_gamut(green, **normalized))
        self.assertTrue(is_in_gamut(green, color_space=ColorSpace.DISPLAY_P3, **normalized))
        self.assertTrue(is_in_gamut(green, color_space=ColorSpace.ARRI_WIDE_GAMUT_3, EI=800, **normalized))

    def test_map_into_gamut(self):
        """Test map_into_gamut: values kept outside 0-1 map as Gamut.MAP maps the XYZ color, and colors inside
        the gamut come back unchanged"""
        XYZ = Oklab_to_XYZ(OkLCh_to_Oklab(0.7, 0.4, 30), output=ScaleOut.NORMALIZED)
        options = {"big_float": False, "output": RGBOut.NORMALIZED}
        kept = XYZ_to_RGB(XYZ, gamut=Gamut.KEEP, **options)
        for mapping in GamutMapping:
            with self.subTest(mapping=mapping):
                # The two routes agree to float rounding: numpy builds differ in the last digit of pinv
                result = map_into_gamut(kept, mapping=mapping, output=RGBOut.NORMALIZED)
                expected = XYZ_to_RGB(XYZ, gamut=Gamut.MAP, mapping=mapping, **options)
                self.assertTrue(all_close(result, expected, 1e-12), (result, expected))
        result = map_into_gamut(0.2, 0.5, 0.7, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, (0.2, 0.5, 0.7), 1e-15), result)
        self.assertEqual(map_into_gamut(kept, output=RGBOut.HEX), XYZ_to_RGB(XYZ, big_float=False, gamut=Gamut.MAP,
                                                                              output=RGBOut.HEX))
        with self.assertRaises(TypeError):
            map_into_gamut(1, 0, 0)
        with self.assertRaises(TypeError):
            map_into_gamut(kept, mapping="ray trace")
        with self.assertRaises(ValueError):
            map_into_gamut(kept, color_space=ColorSpace.PROPHOTO, mapping=GamutMapping.EDGE_SEEKER)

    def test_get_max_chroma(self):
        """Test get_max_chroma: the primaries are the largest chromas at their lightness and hue, the result is
        the edge (inside, and a little more chroma is outside), also past a hue fold, and black and white give 0"""
        for color in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            with self.subTest(color=color):
                L, C, H = RGB_to_OkLCh(color)
                self.assertAlmostEqual(get_max_chroma(L, H), C, delta=1e-12)
        # Just past sRGB blue, the chromas 0.2404 to 0.2806 are outside, and 0.2806 to 0.2820 inside again
        for L, H, space, expected in ((0.407, 264.0708, ColorSpace.SRGB, 0.2819702692258381),
                                      (0.5, 150, ColorSpace.DISPLAY_P3, None), (0.04, 195, ColorSpace.PROPHOTO, None)):
            with self.subTest(L=L, H=H, space=space):
                chroma = get_max_chroma(L, H, color_space=space)
                if expected is not None:
                    self.assertAlmostEqual(chroma, expected, delta=1e-12)
                for factor, inside in ((1.0, True), (1.000001, False)):
                    XYZ = Oklab_to_XYZ(OkLCh_to_Oklab(L, chroma * factor, H), xyz_illuminant=Illuminant.CSS_D65,
                                       output=ScaleOut.NORMALIZED)
                    self.assertEqual(is_in_gamut(XYZ, big_float=False, illuminant=Illuminant.CSS_D65,
                                                 color_space=space), inside)
        for L in (0.0, 1.0, -0.1, 1.5):
            with self.subTest(L=L):
                self.assertEqual(get_max_chroma(L, 30), 0.0)


class TestScRGB(unittest.TestCase):
    """Tests for scRGB: the 16-bit codes of IEC 61966-2-2 (code = 8192 x + 4096, clause 4) and the float form
    (SRGB_LINEAR with Gamut.KEEP)"""

    # Rec. 2020 green, which is (-0.5876, 1.1329, -0.1006) in linear sRGB
    green_2020 = RGB_to_XYZ((0.0, 1.0, 0.0), color_space=ColorSpace.REC_2020, output=ScaleOut.NORMALIZED)

    def test_codes(self):
        """Test the codes of 1, 0, -0.5 and the largest value, 65535 / 8192 - 0.5"""
        self.assertEqual(scRGB((1.0, 0.0, -0.5), output=RGBOut.ROUND), (12288, 4096, 0))
        self.assertEqual(scRGB((65535 / 8192 - 0.5,) * 3, output=RGBOut.ROUND), (65535,) * 3)
        self.assertEqual(scRGB((0, 4096, 65535), decode=True), (-0.5, 0.0, 65535 / 8192 - 0.5))
        # 6144, 16384 and 61440
        self.assertEqual(scRGB((0.25, 1.5, 7.0), output=RGBOut.HEX), "18004000f000")
        with self.assertRaises(ValueError):
            scRGB((0.5, 0.5, 0.5), depth=8)

    def test_white(self):
        """Test that the white of the matrix (its row sums) is code 12288, and code 12288 is that white"""
        white = (0.9504559270516717, 1.0, 1.0890577507598784)
        result = XYZ_to_RGB(white, big_float=False, color_space=ColorSpace.SCRGB, depth=16)
        self.assertEqual(result, (12288,) * 3)
        result = RGB_to_XYZ((12288,) * 3, color_space=ColorSpace.SCRGB, depth=16, output=ScaleOut.NORMALIZED)
        self.assertTrue(all_close(result, white, 1e-12), result)

    def test_clip_to_the_range(self):
        """Test that CLIP clips scRGB to -0.5 to 7.4999 and linear sRGB to 0-1, and KEEP keeps both"""
        expected = (-0.5876411, 1.1328999, -0.1005789)
        for space, gamut, linear_ in ((ColorSpace.SCRGB, Gamut.CLIP, (-0.5, 1.1328999, -0.1005789)),
                                      (ColorSpace.SCRGB, Gamut.KEEP, expected),
                                      (ColorSpace.SRGB_LINEAR, Gamut.CLIP, (0.0, 1.0, 0.0)),
                                      (ColorSpace.SRGB_LINEAR, Gamut.KEEP, expected)):
            with self.subTest(space=space, gamut=gamut):
                result = XYZ_to_RGB(self.green_2020, big_float=False, color_space=space, gamut=gamut, depth=16,
                                    output=RGBOut.NORMALIZED)
                if space == ColorSpace.SCRGB:
                    result = scRGB(result, decode=True)
                self.assertTrue(all_close(result, linear_, 1e-7), result)
        # Code 0 is -0.5, so the clipped red is the lowest code
        result = XYZ_to_RGB(self.green_2020, big_float=False, color_space=ColorSpace.SCRGB, depth=16)
        self.assertEqual(result[0], 0)

    def test_round_trip(self):
        """Test that values outside 0-1 come back from XYZ, as codes and as linear floats, also brighter than
        the white"""
        # Linear -0.378, 3.162 and 6.824: Y = 2.674
        codes = (1000, 30000, 60000)
        XYZ = RGB_to_XYZ(codes, color_space=ColorSpace.SCRGB, depth=16, output=ScaleOut.NORMALIZED)
        self.assertGreater(XYZ[1], 1)
        for gamut in Gamut:
            with self.subTest(gamut=gamut):
                result = XYZ_to_RGB(XYZ, big_float=False, color_space=ColorSpace.SCRGB, gamut=gamut, depth=16)
                self.assertEqual(result, codes)
        linear_ = (-0.3, 0.5, 1.2)
        XYZ = RGB_to_XYZ(linear_, color_space=ColorSpace.SRGB_LINEAR, output=ScaleOut.NORMALIZED)
        result = XYZ_to_RGB(XYZ, big_float=False, color_space=ColorSpace.SRGB_LINEAR, gamut=Gamut.KEEP,
                            output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, linear_, 1e-12), result)

    def test_above_the_white(self):
        """Test that XYZ, L*a*b* and Yxy take colors brighter than the white: twice the D65 white is
        linear sRGB (2, 2, 2), its L* is above 100, and Lab and Yxy give the same XYZ back"""
        XYZ = (95.047 * 2, 200.0, 108.883 * 2)
        result = XYZ_to_RGB(XYZ, color_space=ColorSpace.SRGB_LINEAR, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, (2.0, 2.0, 2.0), 5e-4), result)
        # CLIP keeps the white of an encoded space
        self.assertEqual(XYZ_to_RGB(XYZ, color_space=ColorSpace.SRGB), (255, 255, 255))
        lab = XYZ_to_Lab(XYZ, xyz_illuminant=Illuminant.D65, lab_illuminant=Illuminant.D65)
        self.assertGreater(lab[0], 100)
        result = Lab_to_XYZ(lab, lab_illuminant=Illuminant.D65, xyz_illuminant=Illuminant.D65)
        self.assertTrue(all_close(result, XYZ, 1e-9), result)
        result = Yxy_to_XYZ(XYZ_to_Yxy(XYZ))
        self.assertTrue(all_close(result, XYZ, 1e-9), result)

    def test_negative_xyz(self):
        """Test XYZ values below 0, which RGB spaces with imaginary primaries give: ACEScg red has Z < 0, and
        ACES2065-1 blue Y < 0. They go back to the same RGB, and X + Y + Z = 0 has no chromaticity."""
        normalized = {"big_float": False, "gamut": Gamut.KEEP, "output": RGBOut.NORMALIZED}
        for space, color in ((ColorSpace.ACESCG, (1.0, 0.0, 0.0)), (ColorSpace.ACES2065_1, (0.0, 0.0, 1.0))):
            with self.subTest(space=space):
                XYZ = RGB_to_XYZ(color, color_space=space, output=ScaleOut.NORMALIZED)
                self.assertLess(min(XYZ), 0)
                result = XYZ_to_RGB(XYZ, color_space=space, **normalized)
                self.assertTrue(all_close(result, color, 1e-12), result)
        self.assertEqual(check_XYZ((50, -1, 50)), (50.0, -1.0, 50.0))
        # x = X / (X + Y + Z) = -1 / 99 and y = 50 / 99
        result = XYZ_to_Yxy(-1.0, 50.0, 50.0)
        self.assertTrue(all_close(result, (50.0, -1 / 99, 50 / 99), 1e-12), result)
        with self.assertRaises(ValueError):
            XYZ_to_Yxy(1.0, -1.0, 0.0)


class TestNegatives(unittest.TestCase):
    """Tests for the Negatives options of the transfer functions with a power curve"""

    CURVES = {"sRGB": sRGB, "Rec709": Rec709, "Rec2020": Rec2020, "PQ": PQ, "HLG": HLG, "ROMM": ROMM, "ECI": ECI,
              "SMPTE_240M": SMPTE_240M, "gamma 2.2": lambda *args, **kwargs: gamma_function(*args, gamma=2.2, **kwargs)}

    def test_styles(self):
        """Test the three styles with sRGB, whose linear segment is 12.92 x"""
        linear_ = (-0.1, 0.5, 1.5)
        mirror = -(1.055 * 0.1 ** (1 / 2.4) - 0.055)
        self.assertAlmostEqual(sRGB(linear_)[0], mirror, delta=1e-15)
        self.assertAlmostEqual(sRGB(linear_, negatives=Negatives.LINEAR)[0], -1.292, delta=1e-15)
        self.assertEqual(sRGB(linear_, negatives=Negatives.CLAMP)[0], 0.0)
        # Above 1 the curve goes on, the same for all three
        above = 1.055 * 1.5 ** (1 / 2.4) - 0.055
        for negatives in Negatives:
            with self.subTest(negatives=negatives):
                self.assertAlmostEqual(sRGB(linear_, negatives=negatives)[2], above, delta=1e-15)

    def test_round_trips(self):
        """Test that each curve decodes what it encoded, with MIRROR and LINEAR"""
        linear_ = (-0.25, 0.5, 1.5)
        for name, curve in self.CURVES.items():
            for negatives in (Negatives.MIRROR, Negatives.LINEAR):
                with self.subTest(curve=name, negatives=negatives):
                    encoded = curve(linear_, negatives=negatives)
                    result = curve(encoded, decode=True, negatives=negatives)
                    self.assertTrue(all_close(result, linear_, 1e-12), result)

    def test_in_range(self):
        """Test that the styles only change values below 0"""
        values = (0.0, 0.25, 1.0)
        for name, curve in self.CURVES.items():
            for decode in (False, True):
                with self.subTest(curve=name, decode=decode):
                    results = {curve(values, decode=decode, negatives=negatives) for negatives in Negatives}
                    self.assertEqual(len(results), 1)

    def test_no_linear_segment(self):
        """Test that LINEAR mirrors on the curves without a linear segment"""
        values = (-0.25, 0.5, 1.5)
        for name in ("PQ", "HLG", "gamma 2.2"):
            curve = self.CURVES[name]
            with self.subTest(curve=name):
                self.assertEqual(curve(values, negatives=Negatives.LINEAR), curve(values, negatives=Negatives.MIRROR))

    def test_errors(self):
        """Test a wrong negatives argument, an option on a curve without it, and PQ's highest code"""
        with self.assertRaises(TypeError):
            sRGB((-0.1, 0.5, 0.5), negatives="mirror")
        with self.assertRaises(TypeError):
            XYZ_to_RGB(50.0, 50.0, 50.0, color_space=ColorSpace.ARRI_WIDE_GAMUT_3, negatives=Negatives.LINEAR)
        with self.assertRaises(ValueError):
            PQ((2.5, 0.5, 0.5), decode=True)

    def test_xyz_functions(self):
        """Test that the XYZ functions pass negatives on, and that it matters only with KEEP"""
        green = RGB_to_XYZ(0.0, 1.0, 0.0, color_space=ColorSpace.REC_2020, output=ScaleOut.NORMALIZED)
        normalized = {"big_float": False, "output": RGBOut.NORMALIZED}
        mirror = XYZ_to_RGB(green, gamut=Gamut.KEEP, **normalized)
        linear_ = XYZ_to_RGB(green, gamut=Gamut.KEEP, negatives=Negatives.LINEAR, **normalized)
        self.assertLess(linear_[0], mirror[0])
        self.assertEqual(linear_[1], mirror[1])
        self.assertEqual(XYZ_to_RGB(green, negatives=Negatives.LINEAR, **normalized), XYZ_to_RGB(green, **normalized))


class TestLogCurvesBelowZero(unittest.TestCase):
    """Tests for the log curves whose published formulas end just below 0, and D-Log's inverse"""

    def test_round_trips(self):
        """Test that the curves decode what they encoded, far below 0 too"""
        values = (-0.5, -0.02, 0.18)
        for curve in (NLog, Protune, REDlog, REDlogFilm, DJI_DLog):
            with self.subTest(curve=curve.__name__):
                result = curve(curve(values), decode=True)
                self.assertTrue(all_close(result, values, 1e-12), result)

    def test_straight_line(self):
        """Test that Protune and REDLogFilm go on below 0 with their slope at 0, and keep the formula above"""
        self.assertAlmostEqual(Protune((-0.01,) * 3)[0], -0.01 * 112 / math.log(113), delta=1e-15)
        self.assertAlmostEqual(Protune((0.18,) * 3)[0], math.log1p(0.18 * 112) / math.log(113), delta=1e-15)
        offset = 0.01079775
        black = (685 + 300 * math.log10(offset)) / 1023
        slope = 300 * (1 - offset) / (1023 * math.log(10) * offset)
        result = REDlogFilm((-0.02,) * 3, black_offset=offset)[0]
        self.assertAlmostEqual(result, black - 0.02 * slope, delta=1e-15)

    def test_dji_dlog(self):
        """Test that D-Log decodes its own encoding exactly, around the breakpoint 0.0078 too"""
        values = (0.0077, 0.0078, 0.00781)
        result = DJI_DLog(DJI_DLog(values), decode=True)
        self.assertTrue(all_close(result, values, 1e-15), result)
        self.assertTrue(all_close(DJI_DLog(DJI_DLog((0.5, 1.0, 3.0)), decode=True), (0.5, 1.0, 3.0), 1e-14))

    def test_keep(self):
        """Test KEEP into the color spaces of these curves, with Rec. 2020 green, which has R below 0 in them"""
        green = RGB_to_XYZ(0.0, 1.0, 0.0, color_space=ColorSpace.REC_2020, output=ScaleOut.NORMALIZED)
        for space in (ColorSpace.PROTUNE_NATIVE, ColorSpace.DRAGONCOLOR2, ColorSpace.DJI_D_GAMUT):
            with self.subTest(space=space):
                RGB = XYZ_to_RGB(green, big_float=False, color_space=space, gamut=Gamut.KEEP,
                                 output=RGBOut.NORMALIZED)
                result = RGB_to_XYZ(RGB, color_space=space, output=ScaleOut.NORMALIZED)
                self.assertTrue(all_close(result, green, 1e-12), result)


class TestSettings(unittest.TestCase):
    """Tests for the library-wide settings: the with blocks, the matrix sources and imaginary colors"""

    def test_defaults(self):
        """Test the default values and that the object is the one the package exports"""
        self.assertIs(settings.matrix_source, MatrixSource.CALCULATED_XY_WHITE)
        self.assertIs(settings.allow_imaginary_colors, True)
        self.assertIs(cu.settings, settings)
        self.assertIn("settings", cu.__all__)
        self.assertIn("MatrixSource", cu.__all__)

    def test_blocks(self):
        """Test that a with block sets values only inside it, nests, and restores them after an error"""
        with settings(matrix_source=MatrixSource.PUBLISHED):
            self.assertIs(settings.matrix_source, MatrixSource.PUBLISHED)
            with settings(allow_imaginary_colors=False):
                self.assertIs(settings.matrix_source, MatrixSource.PUBLISHED)
                self.assertIs(settings.allow_imaginary_colors, False)
            self.assertIs(settings.allow_imaginary_colors, True)
        self.assertIs(settings.matrix_source, MatrixSource.CALCULATED_XY_WHITE)
        with self.assertRaises(ZeroDivisionError), settings(allow_imaginary_colors=False):
            _ = 1 / 0
        self.assertIs(settings.allow_imaginary_colors, True)

    def test_program_value(self):
        """Test that a value set with = holds in every thread, while a block's value stays in its thread"""
        seen = {}

        def read_in_thread(name):
            thread = threading.Thread(target=lambda: seen.update({name: settings.matrix_source}))
            thread.start()
            thread.join()

        try:
            settings.matrix_source = MatrixSource.CALCULATED_TABLE_WHITE
            read_in_thread("program")
        finally:
            settings.matrix_source = MatrixSource.CALCULATED_XY_WHITE
        with settings(matrix_source=MatrixSource.PUBLISHED):
            read_in_thread("block")
        self.assertIs(seen["program"], MatrixSource.CALCULATED_TABLE_WHITE)
        self.assertIs(seen["block"], MatrixSource.CALCULATED_XY_WHITE)

    def test_errors(self):
        """Test that unknown settings, values of the wrong type and a second Settings object raise a TypeError,
        also for a block created directly"""
        for call in (lambda: settings(matrix_sorce=MatrixSource.PUBLISHED),
                     lambda: settings(matrix_source="PUBLISHED"),
                     lambda: settings(allow_imaginary_colors=1),
                     lambda: setattr(settings, "matrix_source", 0),
                     lambda: setattr(settings, "allow_imaginary", False),
                     lambda: SettingsBlock({"matrix_source": "nonsense"}),
                     lambda: SettingsBlock({"typo": True}),
                     Settings):
            with self.subTest(call=call), self.assertRaises(TypeError):
                call()
        self.assertIs(settings.matrix_source, MatrixSource.CALCULATED_XY_WHITE)
        with SettingsBlock({"matrix_source": MatrixSource.PUBLISHED}):
            self.assertIs(settings.matrix_source, MatrixSource.PUBLISHED)
        self.assertIs(settings.matrix_source, MatrixSource.CALCULATED_XY_WHITE)

    def test_table_white(self):
        """Test that with the table white, RGB white is exactly the table's D65 and L*a*b* (100, 0, 0), while
        the xy white gives b* -0.014"""
        d65 = ILLUMINANTS[Observer.DEG_2][Illuminant.D65]
        with settings(matrix_source=MatrixSource.CALCULATED_TABLE_WHITE):
            self.assertTrue(all_close(RGB_to_XYZ(1.0, 1.0, 1.0, output=ScaleOut.NORMALIZED), d65, 1e-15))
            self.assertTrue(all_close(XYZ_to_Lab(RGB_to_XYZ(1.0, 1.0, 1.0)), (100, 0, 0), 1e-12))
            self.assertEqual(XYZ_to_RGB(RGB_to_XYZ("7838d5")), (120, 56, 213))
        self.assertTrue(math.isclose(XYZ_to_Lab(RGB_to_XYZ(1.0, 1.0, 1.0))[2], -0.014135, abs_tol=1e-6))

    def test_published(self):
        """Test that PUBLISHED uses both printed matrices, undoes the adaptation with the printed "to RGB", and
        falls back to the xy white for the color spaces without one"""
        printed = COLOR_SPACES[ColorSpace.SRGB]["published matrix"]
        with settings(matrix_source=MatrixSource.PUBLISHED):
            self.assertEqual(get_working_space_matrix(ColorSpace.SRGB), printed["to XYZ"])
            self.assertEqual(get_working_space_matrix(ColorSpace.SRGB, to_xyz=False), printed["to RGB"])
            to_xyz = numpy.array(get_working_space_matrix(ColorSpace.SRGB, illuminant=Illuminant.D50))
            to_rgb = numpy.array(get_working_space_matrix(ColorSpace.SRGB, illuminant=Illuminant.D50, to_xyz=False))
            expected = numpy.array(printed["to RGB"]) @ numpy.array(printed["to XYZ"])
            self.assertLess(numpy.abs(to_rgb @ to_xyz - expected).max(), 1e-12)
            bruce = get_working_space_matrix(ColorSpace.BRUCE_RGB)
        self.assertEqual(bruce, get_working_space_matrix(ColorSpace.BRUCE_RGB))
        # The printed matrices are rounded, so they differ from the calculated ones
        self.assertNotEqual(get_working_space_matrix(ColorSpace.SRGB), printed["to XYZ"])

    def test_gamut_follows_the_matrix(self):
        """Test that the gamut mapping builds its gamut from the matrices of the setting in effect"""
        default = get_RGB_gamut(ColorSpace.SRGB, Adaptation.BRADFORD)
        with settings(matrix_source=MatrixSource.CALCULATED_TABLE_WHITE):
            table = get_RGB_gamut(ColorSpace.SRGB, Adaptation.BRADFORD)
            self.assertEqual(table.to_xyz, get_working_space_matrix(
                ColorSpace.SRGB, Illuminant.CSS_D65, Observer.DEG_2, Adaptation.BRADFORD))
        self.assertIsNot(default, table)
        self.assertIs(get_RGB_gamut(ColorSpace.SRGB, Adaptation.BRADFORD), default)

    def test_imaginary_colors(self):
        """Test that ACES2065-1 blue, an imaginary color, goes to L*a*b*, L*u*v*, Oklab and Yxy and back, and
        that turning imaginary colors off refuses those values"""
        XYZ = RGB_to_XYZ((0.0, 0.0, 1.0), color_space=ColorSpace.ACES2065_1)
        self.assertLess(XYZ[1], 0)
        for forward, back in ((XYZ_to_Lab, Lab_to_XYZ), (XYZ_to_Luv, Luv_to_XYZ), (XYZ_to_Oklab, Oklab_to_XYZ),
                              (XYZ_to_Yxy, Yxy_to_XYZ)):
            with self.subTest(space=forward.__name__):
                values = forward(XYZ)
                self.assertLess(values[0], 0)
                self.assertTrue(all_close(back(values), XYZ, 1e-9), back(values))
        with settings(allow_imaginary_colors=False):
            for call in (lambda: XYZ_to_Lab(XYZ), lambda: XYZ_to_Oklab(XYZ), lambda: Yxy_to_XYZ(-1, 0.3, 0.3),
                         lambda: Yxy_to_XYZ(10, -0.1, 0.3), lambda: Yxy_to_XYZ(10, 0.6, 0.6),
                         lambda: is_in_gamut(XYZ)):
                with self.subTest(call=call), self.assertRaises(ValueError):
                    call()
            # Results aren't checked: the RGB color still gives its XYZ
            self.assertEqual(RGB_to_XYZ((0.0, 0.0, 1.0), color_space=ColorSpace.ACES2065_1), XYZ)


class TestAPI(unittest.TestCase):
    """Tests for the transfer function options, the bit depths and the package namespace"""

    def test_transfer_function_options(self):
        """Test that an option a transfer function doesn't take raises, and the XYZ functions pass them on"""
        with self.assertRaises(TypeError):
            SLog((0.5, 0.5, 0.5), wrong_spelling=False)
        with self.assertRaises(TypeError):
            RGB_to_XYZ(0.5, 0.5, 0.5, EI=1600)
        for EI in (800, 1600):
            with self.subTest(EI=EI):
                options = {"color_space": ColorSpace.ARRI_WIDE_GAMUT_3, "EI": EI}
                XYZ = RGB_to_XYZ(0.4, 0.5, 0.3, output=ScaleOut.NORMALIZED, **options)
                result = XYZ_to_RGB(XYZ, big_float=False, output=RGBOut.NORMALIZED, **options)
                self.assertTrue(all_close(result, (0.4, 0.5, 0.3), 1e-12), result)

    def test_depth(self):
        """Test the depth of the XYZ functions: of the input, the output and the transfer function"""
        self.assertTrue(all_close(RGB_to_XYZ(1023, 512, 0, depth=10), RGB_to_XYZ(1.0, 512 / 1023, 0.0), 1e-12))
        self.assertEqual(XYZ_to_RGB(RGB_to_XYZ(1023, 512, 0, depth=10), depth=10), (1023, 512, 0))
        # S-Log of 0.5 depends on the depth (its legal range)
        options = {"color_space": ColorSpace.S_GAMUT, "output": ScaleOut.NORMALIZED}
        self.assertNotEqual(RGB_to_XYZ(0.5, 0.5, 0.5, depth=10, **options),
                            RGB_to_XYZ(0.5, 0.5, 0.5, depth=12, **options))
        self.assertEqual(Lab_to_RGB(RGB_to_Lab(1000, 20, 500, depth=10), depth=10), (1000, 20, 500))

    def test_color_space_argument(self):
        """Test the color_space argument of the Lab and Yxy shortcuts against RGB_to_XYZ"""
        adobe = ColorSpace.ADOBE_RGB
        XYZ = RGB_to_XYZ('7838d5', illuminant=Illuminant.ICC_D50, color_space=adobe)
        lab = XYZ_to_Lab(XYZ, xyz_illuminant=Illuminant.ICC_D50, lab_illuminant=Illuminant.ICC_D50)
        self.assertTrue(all_close(RGB_to_Lab('7838d5', color_space=adobe), lab, 1e-12))
        self.assertEqual(Lab_to_RGB(lab, color_space=adobe), (120, 56, 213))
        self.assertEqual(Yxy_to_RGB(RGB_to_Yxy('7838d5', color_space=adobe), color_space=adobe), (120, 56, 213))

    def test_adobe_rgb(self):
        """Test that an 8-bit color comes back from sRGB -> Adobe RGB -> sRGB"""
        srgb, adobe = ColorSpace.SRGB, ColorSpace.ADOBE_RGB
        in_adobe = RGB_to_RGB('7838d5', source=srgb, target=adobe)
        self.assertEqual(RGB_to_RGB(in_adobe, source=adobe, target=srgb), (120, 56, 213))

    def test_convert_range(self):
        """Test that the ranges are mapped in the order given"""
        self.assertEqual(convert_range(10000, (-16000, 16000), (0, 100)), 81.25)
        self.assertEqual(convert_range(25, (0, 100), (100, 0)), 75.0)
        self.assertEqual(convert_range(25, (100, 0), (0, 1)), 0.75)
        with self.assertRaises(ValueError):
            convert_range(25, (5, 5), (0, 1))

    def test_namespace(self):
        """Test that the package exports the functions most work needs, but not the advanced ones, the internal \
            helpers or its imports"""
        namespace = {}
        exec("from color_utilities import *", namespace)  # pylint: disable=exec-used
        for name in ("RGB_to_HSL", "get_gradient", "Gamut", "RGB_to_Lab", "RGB_to_Oklab", "Color", "Triplet"):
            self.assertIn(name, namespace)
        for name in ("sRGB", "RGB_to_XYZ", "RGB_to_YCbCr", "RGB_to_HCL", "RGB_to_IHLS", "COLOR_SPACES", "colorimetry",
                     "check_color", "return_RGB", "check_colorimetry", "numpy", "random", "floor", "tf", "Enum"):
            self.assertNotIn(name, namespace)

    def test_advanced_names(self):
        """Test that the advanced names are in their packages and modules, reached from the package by name"""
        for module, names in ((cu.colorimetry, ("RGB_to_XYZ", "XYZ_to_Oklab", "is_in_gamut")),
                              (cu.video, ("RGB_to_YCbCr", "XYZ_to_DCDM")), (cu.transfer_functions, ("sRGB", "SLog3")),
                              (cu.research_models, ("RGB_to_HCL", "IHLS_to_RGB")),
                              (cu.data.color_spaces, ("COLOR_SPACES",)), (cu.data.illuminants, ("ILLUMINANTS",))):
            for name in names:
                with self.subTest(module=module.__name__, name=name):
                    self.assertIn(name, module.__all__)
                    self.assertTrue(hasattr(module, name))

    def test_perceptual(self):
        """Test that the top level's perceptual functions are the ones of colorimetry"""
        for name in cu.perceptual.__all__:
            self.assertIs(getattr(cu, name), getattr(cu.colorimetry, name))

    def test_import_loops(self):
        """Test that the modules of the package don't import each other in a loop, inside functions included"""
        package = Path(cu.__file__).parent
        modules = {}
        for path in package.rglob("*.py"):
            name = ".".join(path.relative_to(package.parent).with_suffix("").parts)
            modules[name.removesuffix(".__init__")] = path

        imports = {}
        for module, path in modules.items():
            parent = module if path.name == "__init__.py" else module.rpartition(".")[0]
            imports[module] = set()
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    source = resolve_name("." * node.level + (node.module or ""), parent)
                    # An imported name is a module of the source, or something the source defines
                    names = [f"{source}.{alias.name}" for alias in node.names]
                    names = [name if name in modules else source for name in names]
                imports[module].update(name for name in names if name in modules)

        self.assertIn("color_utilities.options", imports["color_utilities.colorimetry.rgb_xyz"])
        try:
            TopologicalSorter(imports).prepare()
        except CycleError as error:
            self.fail(f"The modules import each other in a loop: {' -> '.join(error.args[1])}")


class TestColor(unittest.TestCase):
    """Tests for the Color class: it gives the same results as the functions it calls"""

    def test_construction(self):
        """Test the forms an RGB color takes, the defaults of the other spaces and the stored values"""
        color = Color("ff8040")
        self.assertEqual(color, Color(255, 128, 64))
        self.assertEqual(color, Color((255, 128, 64)))
        self.assertEqual(color.values, (1.0, 128 / 255, 64 / 255))
        self.assertEqual((color.space, color.illuminant, color.observer), (ColorSpace.SRGB, Illuminant.D65,
                                                                            Observer.DEG_2))
        self.assertEqual(Color(1023, 0, 0, depth=10).values, (1.0, 0.0, 0.0))
        self.assertEqual(Color(50, 10, 20, space=IndependentSpace.LAB).illuminant, Illuminant.ICC_D50)
        self.assertEqual(Color(0.5, 0.5, 0.5, space=IndependentSpace.XYZ).illuminant, Illuminant.D65)
        self.assertEqual(Color(50, 50, 50, space=IndependentSpace.XYZ).values, (0.5, 0.5, 0.5))
        self.assertEqual(Color(0.5, 0.1, 30, space=IndependentSpace.OKLCH).illuminant, Illuminant.CSS_D65)

    def test_wrong_arguments(self):
        """Test the arguments each kind of color refuses"""
        I = IndependentSpace
        cases = (
            (TypeError, (0.5, 0.5, 0.5), {"space": "sRGB"}),
            (TypeError, (0.5, 0.5, 0.5), {"illuminant": Illuminant.D50}),
            (ValueError, (0.5, 0.5, 0.5), {"observer": Observer.DEG_10}),
            (TypeError, (0.5, 0.5, 0.5), {"options": {"EI": 800}}),
            (TypeError, (50, 0, 0), {"space": I.LAB, "depth": 10}),
            (ValueError, (0.5, 0.1, 30), {"space": I.OKLCH, "illuminant": Illuminant.D50}),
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
            Color("ff8040").convert_to(ColorSpace.REC_709, illuminant=Illuminant.D50)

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

    def test_conversions(self):
        """Test convert_to against the converters"""
        S, I = ColorSpace, IndependentSpace
        color = Color("ff8040")
        expected = RGB_to_RGB("ff8040", source=S.SRGB, target=S.DISPLAY_P3, output=RGBOut.NORMALIZED)
        self.assertEqual(color.convert_to(S.DISPLAY_P3).values, expected)
        # L*a*b* keeps sRGB's D65 white unless asked otherwise
        self.assertTrue(all_close(color.convert_to(I.LAB).values, RGB_to_Lab("ff8040", illuminant=Illuminant.D65),
                                  1e-12))
        self.assertTrue(all_close(color.convert_to(I.LAB, illuminant=Illuminant.ICC_D50).values,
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

    def test_outputs(self):
        """Test the output methods against the converters"""
        color = Color("ff8040")
        self.assertEqual(color.get_hex(), "#ff8040")
        self.assertEqual(color.get_hex(depth=10, pound=False), RGB_to_Hex(color.values, depth=10, pound=False))
        self.assertEqual(color.get_RGB(output=RGBOut.HEX), "ff8040")
        cases = ((color.get_HSL, RGB_to_HSL), (color.get_HLS, RGB_to_HLS), (color.get_HSV, RGB_to_HSV),
                 (color.get_HSI, RGB_to_HSI), (color.get_HSP, RGB_to_HSP), (color.get_HCL, RGB_to_HCL),
                 (color.get_IHLS, RGB_to_IHLS), (color.get_CMYK, RGB_to_CMYK), (color.get_YCbCr, RGB_to_YCbCr))
        for method, function in cases:
            with self.subTest(method=method.__name__):
                self.assertEqual(method(), function("ff8040"))
        outside = Color(1.2, 0.5, 0.0)
        with self.assertRaises(ValueError):
            outside.get_hex()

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
        self.assertEqual(color.interpolate_color(blue, 25).get_hex(pound=False),
                         interpolate_color("ff8040", "0000ff", factor=25))
        # The other color is converted to this color's space first
        p3_blue = blue.convert_to(ColorSpace.DISPLAY_P3)
        self.assertEqual(color.interpolate_color(p3_blue, 25).get_hex(), color.interpolate_color(blue, 25).get_hex())
        self.assertEqual([i.get_hex(pound=False) for i in color.make_monochrome_scheme_alt()],
                         make_monochrome_scheme_alt("ff8040"))
        self.assertEqual(color.get_WebSafe_color().get_hex(pound=False), RGB_to_WebSafe("ff8040", output=RGBOut.HEX))

    def test_other_colors(self):
        """Test the methods that take other colors, in every form they take them"""
        color = Color("ff8040")
        # A Color, a hex string and R, G, B values give the same color
        for other in (Color("0000ff"), Color("0000ff").convert_to(ColorSpace.DISPLAY_P3), "#0000ff", (0, 0, 255),
                      [0.0, 0.0, 1.0]):
            with self.subTest(other=other):
                self.assertEqual(color.interpolate_color(other, 25).get_hex(pound=False),
                                 interpolate_color("ff8040", "0000ff", factor=25))
        self.assertEqual([i.get_hex(pound=False) for i in color.get_gradient("00ff00", (0, 0, 255), steps=3)],
                         get_gradient("ff8040", "00ff00", "0000ff", steps=3))
        self.assertEqual(color.get_gradient("0000ff")[0], color)
        self.assertEqual(color.get_mean_color("00ff00", Color("0000ff"), space=MixSpace.LAB).get_hex(pound=False),
                         get_mean_color("ff8040", "00ff00", "0000ff", space=MixSpace.LAB))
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
        self.assertEqual(color.interpolate_color_with_alpha((0, 0, 255, 0), 25).get_hex(pound=False, alpha=True),
                         interpolate_color_with_alpha("ff804080", "0000ff00", percent=25))
        self.assertAlmostEqual(color.interpolate_color("0000ff", 25).alpha, 0.75 * color.alpha + 0.25, places=15)
        self.assertEqual([i.alpha for i in Color("ff804000").get_gradient("0000ffff", steps=3)],
                         [0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertEqual(Color("ff804000").get_mean_color("0000ffff").alpha, 0.5)

    def test_from_models(self):
        """Test the constructors from other color models against the converters"""
        cases = ((Color.from_HSL, HSL_to_RGB, RGB_to_HSL), (Color.from_HLS, HLS_to_RGB, RGB_to_HLS),
                 (Color.from_HSV, HSV_to_RGB, RGB_to_HSV), (Color.from_HSI, HSI_to_RGB, RGB_to_HSI),
                 (Color.from_HSP, HSP_to_RGB, RGB_to_HSP), (Color.from_HCL, HCL_to_RGB, RGB_to_HCL),
                 (Color.from_IHLS, IHLS_to_RGB, RGB_to_IHLS), (Color.from_CMYK, CMYK_to_RGB, RGB_to_CMYK),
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
        # DCDM
        color = Color("ff8040")
        XYZ = RGB_to_XYZ("ff8040", illuminant=Illuminant.D65, output=ScaleOut.NORMALIZED)
        self.assertEqual(color.get_DCDM(), XYZ_to_DCDM(XYZ, big_float=False))
        self.assertEqual(Color.from_DCDM(3031, 2704, 1594).values,
                         DCDM_to_XYZ(3031, 2704, 1594, output=ScaleOut.NORMALIZED))
        self.assertEqual(Color.from_DCDM(color.get_DCDM()).convert_to(ColorSpace.SRGB).get_hex(), "#ff8040")

    def test_differences_and_gamut(self):
        """Test the color differences and the gamut methods"""
        color, other = Color("ff8040"), Color("ff8a40")
        lab1, lab2 = RGB_to_Lab("ff8040", illuminant=Illuminant.D65), RGB_to_Lab("ff8a40", illuminant=Illuminant.D65)
        self.assertAlmostEqual(color.get_DeltaE2000(other), get_DeltaE2000(lab1, lab2), places=12)
        self.assertAlmostEqual(color.get_DeltaE_OK(other), get_DeltaE_OK(RGB_to_Oklab("ff8040"),
                                                                          RGB_to_Oklab("ff8a40")), places=12)
        self.assertLess(color.get_DeltaE2000(color.convert_to(IndependentSpace.LUV)), 1e-9)
        green = Color(0.0, 1.0, 0.0, space=ColorSpace.REC_2020)
        self.assertFalse(green.is_in_gamut(ColorSpace.SRGB))
        self.assertTrue(green.is_in_gamut(ColorSpace.REC_2020))
        kept = green.convert_to(ColorSpace.SRGB, gamut=Gamut.KEEP)
        self.assertEqual(kept.map_into_gamut().values, map_into_gamut(kept.values, output=RGBOut.NORMALIZED))
        L, _, h = color.convert_to(IndependentSpace.OKLCH).values
        self.assertEqual(color.get_max_chroma(ColorSpace.DISPLAY_P3),
                         get_max_chroma(L, h, color_space=ColorSpace.DISPLAY_P3))
        luv = RGB_to_Luv("ff8040", illuminant=Illuminant.D65)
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


if __name__ == "__main__":
    unittest.main()
