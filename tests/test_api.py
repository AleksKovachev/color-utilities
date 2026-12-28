"""Tests for the names the package exports"""
import unittest

import color_utilities as cu


class TestAPI(unittest.TestCase):
    """Tests for the package namespace"""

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
