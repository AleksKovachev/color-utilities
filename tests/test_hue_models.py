"""Tests for the `hue_models` module"""
import unittest
from collections.abc import Sequence

from color_utilities import (HLS_to_RGB, HSI_to_HSV, HSI_to_RGB, HSL_to_HSV, HSL_to_RGB, HSP_to_RGB,
                             HSV_to_HSI, HSV_to_HSL, HSV_to_RGB, HueOut, RGB_to_HLS, RGB_to_HSI,
                             RGB_to_HSL, RGB_to_HSP, RGB_to_HSV, RGBOut)

from .constants import COLORS, FULL_PRECISION
from .helpers import all_close


def to_direct(color: Sequence, is_rgb: bool = False, depth: int = 8):
    """Converts normalized color to direct output type"""
    if is_rgb:
        return tuple(i * (2**depth - 1) for i in color)
    return color[0] * 360, color[1] * 100, color[2] * 100


class TestHueModels(unittest.TestCase):
    """Tests for the conversions between RGB and the hue models

    They are checked against values at full precision (FULL_PRECISION in tests/constants.py), \
    calculated without the library, to within 1e-12. Rounded values (whole degrees and percents) \
    can't give back the exact RGB color, so they're only checked where their result is known exactly."""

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

    def test_hsl_saturation_next_to_black_and_white(self):
        """The HSL and HLS saturation is exact for colors that differ from black or white in the last digits"""
        next_to_1 = 1 - 2**-53  # The largest float below 1
        cases = (((1.0, 1.0, next_to_1), 1.0), ((next_to_1, 1 - 2**-52, 1 - 2**-52), 1/3),
                 ((1.0, 0.0, 0.0), 1.0), ((5e-324, 0.0, 0.0), 1.0), ((3e-20, 1e-20, 1e-20), 0.5),
                 ((0.0, 0.0, 0.0), 0.0), ((1.0, 1.0, 1.0), 0.0))
        for color, saturation in cases:
            with self.subTest(color=color):
                self.assertAlmostEqual(RGB_to_HSL(color, output=HueOut.NORMALIZED)[1], saturation, 14)
                self.assertAlmostEqual(RGB_to_HLS(color, output=HueOut.NORMALIZED)[2], saturation, 14)

        cases = (((0.5, 2**-53, 1.0), 1.0), ((0.5, 1e-20, 1.0), 1.0), ((0.5, 1.0, 1e-20), 1.0),
                 ((0.5, 2**-52, next_to_1), 0.5), ((0.5, 0.0, 1.0), 0.0), ((0.5, 0.5, 0.0), 0.0))
        for hsv, saturation in cases:
            with self.subTest(hsv=hsv):
                self.assertAlmostEqual(HSV_to_HSL(hsv, output=HueOut.NORMALIZED)[1], saturation, 14)

    def test_hsi_gray(self):
        """Every 8-bit gray has the HSI saturation 0 and comes back from HSI"""
        for value in range(256):
            with self.subTest(value=value):
                hsi = RGB_to_HSI(value, value, value, output=HueOut.NORMALIZED)
                self.assertEqual(hsi[:2], (0.0, 0.0))
                self.assertEqual(HSI_to_RGB(hsi), (value, value, value))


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
