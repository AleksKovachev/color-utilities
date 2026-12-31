"""Tests for the round trips of every color model"""
# pylint: disable=invalid-name
import unittest

from color_utilities import (CMYK_to_RGB_approx, CMYKFormula, HLS_to_RGB, HSI_to_RGB, HSL_to_RGB,
                             HSP_to_RGB, HSV_to_RGB, HueOut, Lab_to_RGB, RGB_to_CMYK_approx, RGB_to_HLS,
                             RGB_to_HSI, RGB_to_HSL, RGB_to_HSP, RGB_to_HSV, RGB_to_Lab, RGBOut,
                             ScaleOut)
from color_utilities.colorimetry import RGB_to_XYZ, RGB_to_Yxy, XYZ_to_RGB, Yxy_to_RGB
from color_utilities.research_models import HCL_to_RGB, IHLS_to_RGB, RGB_to_HCL, RGB_to_IHLS
from color_utilities.video import RGB_to_YCbCr, YCbCr_to_RGB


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
        "CMYK": lambda c: CMYK_to_RGB_approx(
            RGB_to_CMYK_approx(c, output=ScaleOut.NORMALIZED), output=RGBOut.NORMALIZED),
        "CMYK PostScript": lambda c: CMYK_to_RGB_approx(
            RGB_to_CMYK_approx(c, formula=CMYKFormula.POSTSCRIPT, output=ScaleOut.NORMALIZED),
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
                HCL = RGB_to_HCL(color, depth=depth, output=HueOut.DIRECT)
                RGB = HCL_to_RGB(HCL, depth=depth, output=RGBOut.DIRECT)
                self.assertLess(max(abs(i - j) for i, j in zip(RGB, color)), 1e-9)
