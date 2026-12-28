"""Tests for the `video.dcdm` module"""
# pylint: disable=invalid-name
import unittest

from color_utilities import RGBOut
from color_utilities.video import DCDM_to_XYZ, XYZ_to_DCDM

from .helpers import all_close


class TestDCDM(unittest.TestCase):
    """Tests for the XYZ <-> DCDM conversions"""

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
