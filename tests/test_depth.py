"""Tests for what `depth` means: the bit depth of the RGB color a conversion is named after, and of both the input and \
the output of the functions that take RGB colors and return RGB colors"""
import inspect
import unittest
from collections.abc import Callable
from functools import partial

import color_utilities as cu
from color_utilities import ColorSpace, RGBOut
from color_utilities.colorimetry import RGB_to_RGB
from color_utilities._kernels.transfer_functions.checks import SUPPORTED_DEPTHS

from .helpers import all_close
from .icc_profiles import make_press_profile

# The same colors as 10-bit code values and as floats
CODES = ((800, 400, 200), (100, 900, 300))
FLOATS = tuple(tuple(i / 1023 for i in codes) for codes in CODES)
# Values of the spaces that don't take (50, 30, 40)
VALUES = {"CMYK": (10, 20, 30, 40), "Yxy": (20.0, 0.3, 0.3), "Oklab": (0.6, 0.1, -0.1), "OkLCh": (0.6, 0.1, 250)}


def get_functions(*modules) -> dict[str, Callable]:
    """Returns the public functions of the modules that take a depth"""
    functions = {name: getattr(module, name) for module in modules for name in module.__all__}
    return {name: function for name, function in functions.items()
            if inspect.isfunction(function) and "depth" in inspect.signature(function).parameters}


def flatten(result) -> list:
    """Returns the values of a number, a color or a list of colors in one list"""
    return [i for part in result for i in flatten(part)] if isinstance(result, (list, tuple)) else [result]


class TestDepth(unittest.TestCase):
    """Tests for the depth argument at 10 bits, over all the functions that take one"""
    # Hex colors are tested in test_rgb.py, and the custom whites change nothing about the depth
    conversions = {name: function for name, function in get_functions(cu, cu.colorimetry, cu.research_models).items()
                   if "_to_" in name and "Hex" not in name and "custom" not in name}
    # The conversions with an ICC profile get one
    conversions |= {name: partial(function, profile=make_press_profile()) for name, function in conversions.items()
                    if "profile" in inspect.signature(function).parameters}

    def assert_rounded(self, rounded, exact) -> None:
        """Checks that rounded values are the 10-bit codes of the exact ones"""
        self.assertTrue(all_close(flatten(rounded), [i * 1023 for i in flatten(exact)], 0.5 + 1e-9), rounded)

    def test_from_RGB(self):  # pylint: disable=invalid-name
        """Test that the conversions from RGB read code values at the depth"""
        functions = {name: function for name, function in self.conversions.items()
                     if name.startswith("RGB_to_") and name != "RGB_to_RGB"}
        self.assertGreaterEqual(len(functions), 15)
        for name, function in functions.items():
            with self.subTest(function=name):
                result, expected = function(CODES[0], depth=10), function(FLOATS[0], depth=10)
                self.assertTrue(all_close(result, expected, 1e-9), (result, expected))

    def test_to_RGB(self):  # pylint: disable=invalid-name
        """Test that the conversions to RGB give code values at the depth"""
        # HCL has its own scale at each depth, which test_round_trips.py tests
        functions = {name: function for name, function in self.conversions.items()
                     if name.endswith(("_to_RGB", "_to_RGB_approx")) and name not in ("RGB_to_RGB", "HCL_to_RGB")}
        self.assertGreaterEqual(len(functions), 15)
        for name, function in functions.items():
            with self.subTest(function=name):
                color = VALUES.get(name.partition("_to_")[0], (50, 30, 40))
                self.assert_rounded(*(function(color, depth=10, output=i) for i in (RGBOut.ROUND, RGBOut.NORMALIZED)))

    def test_same_depth(self):
        """Test that the functions that take and return RGB colors use one depth for both"""
        functions = get_functions(cu.adjust, cu.mixing, cu.schemes)
        self.assertGreaterEqual(len(functions), 15)
        functions["RGB_to_RGB"] = RGB_to_RGB
        for name, function in functions.items():
            options = {"source": ColorSpace.SRGB, "target": ColorSpace.DISPLAY_P3} if name == "RGB_to_RGB" else {}
            if "seed" in inspect.signature(function).parameters:
                options["seed"] = 1
            count = 2 if function.__module__ == cu.mixing.__name__ else 1
            with self.subTest(function=name):
                expected = function(*FLOATS[:count], depth=10, output=RGBOut.NORMALIZED, **options)
                result = function(*CODES[:count], depth=10, output=RGBOut.NORMALIZED, **options)
                self.assertTrue(all_close(flatten(result), flatten(expected), 1e-9), (result, expected))
                self.assert_rounded(function(*CODES[:count], depth=10, output=RGBOut.ROUND, **options), expected)

    def test_wrong_depths(self):
        """Test that every conversion refuses wrong depths with an error that says so"""
        for name, function in self.conversions.items():
            color = (0.2, 0.4, 0.6) if name.startswith("RGB_to_") else VALUES.get(name.partition("_to_")[0], (50, 30, 40))
            options = {"source": ColorSpace.SRGB, "target": ColorSpace.DISPLAY_P3} if name == "RGB_to_RGB" else {}
            for depth, error in ((0, ValueError), (7.5, ValueError), ("8", TypeError), (True, TypeError)):
                with self.subTest(function=name, depth=depth), self.assertRaisesRegex(error, "bit depth"):
                    function(color, depth=depth, **options)

    def test_documented_depths(self):
        """Test that the transfer functions that only take some depths say so in their docstrings"""
        for name, depths in SUPPORTED_DEPTHS.items():
            with self.subTest(function=name):
                expected = " or ".join(", ".join(map(str, depths)).rsplit(", ", 1))
                self.assertIn(f"`depth` isn't {expected}", getattr(cu.transfer_functions, name).__doc__)


if __name__ == "__main__":
    unittest.main()
