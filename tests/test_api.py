"""Tests for the names the package exports, and the arguments and default outputs of its functions"""
import inspect
import unittest

import color_utilities as cu
from color_utilities import HueOut, LStarOut, RGBOut, ScaleOut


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
                              (cu.kernels, ("RGB_to_HSL", "XYZ_to_Lab", "apply_matrix")),
                              (cu.data.color_spaces, ("COLOR_SPACES",)), (cu.data.illuminants, ("ILLUMINANTS",))):
            for name in names:
                with self.subTest(module=module.__name__, name=name):
                    self.assertIn(name, module.__all__)
                    self.assertTrue(hasattr(module, name))

    def test_perceptual(self):
        """Test that the top level's perceptual functions are the ones of colorimetry"""
        for name in cu.perceptual.__all__:
            self.assertIs(getattr(cu, name), getattr(cu.colorimetry, name))

    def test_no_kwargs(self):
        """Test that the functions of colorimetry name all their arguments, so a misspelled one raises an error \
            that names the function"""
        for name in cu.colorimetry.__all__:
            kinds = {parameter.kind for parameter in inspect.signature(getattr(cu.colorimetry, name)).parameters.values()}
            with self.subTest(function=name):
                self.assertNotIn(inspect.Parameter.VAR_KEYWORD, kinds)

    def test_output_defaults(self):
        """Test that each kind of result has one default output: hex for the color tools (adjust, mixing, schemes), \
            rounded for the other RGB colors and the color models, unrounded for the other color spaces and single \
            numbers, and normalized for the transfer functions"""
        defaults = {RGBOut: RGBOut.ROUND, HueOut: HueOut.ROUND, LStarOut: LStarOut.DIRECT, ScaleOut: ScaleOut.DIRECT}
        exceptions = {name: ScaleOut.ROUND
                      for name in ("RGB_to_CMYK", "Lab_to_CMYK", "RGB_to_CMYK_approx", "RGB_to_YCbCr",
                                   "get_CMYK", "get_CMYK_approx", "get_YCbCr")}
        exceptions |= {name: RGBOut.HEX for tools in (cu.adjust, cu.mixing, cu.schemes) for name in tools.__all__}
        exceptions |= {name: RGBOut.NORMALIZED for name in cu.transfer_functions.__all__}
        modules = (cu, cu.colorimetry, cu.video, cu.research_models, cu.transfer_functions, cu.Color)
        functions = {(module, name): function for module in modules
                     for name, function in inspect.getmembers(module, inspect.isfunction) if not name.startswith("_")}
        for (module, name), function in functions.items():
            parameter = inspect.signature(function).parameters.get("output")
            # None in convert stands for the default of the target
            if parameter is not None and parameter.default is not None:
                with self.subTest(module=module.__name__, function=name):
                    self.assertIs(parameter.default, exceptions.get(name, defaults[type(parameter.default)]))
