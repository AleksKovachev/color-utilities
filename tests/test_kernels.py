"""Tests for the `kernels` module: each function against the public one of the same name"""
# pylint: disable=invalid-name
import doctest
import itertools
import unittest
from functools import partial
from math import degrees, pi

import color_utilities as cu
from color_utilities import (Adaptation, CMYKFormula, ColorSpace, Gamut, GamutMapping, HueOut, ICCRenderingIntent,
                             Illuminant, LStarOut,
                             MatrixSource, Observer, RGBOut, ScaleOut, YCbCrStandard, colorimetry, kernels, research_models,
                             video)
from color_utilities.data.color_spaces import COLOR_SPACES
from color_utilities.data.constants import DEFAULT_CMYK_PROFILE
from color_utilities.data.illuminants import ILLUMINANTS

from .helpers import all_close
from .icc_profiles import make_press_profile

# Grays, pure colors and colors in between, as R, G, B in range 0-1
RGB_COLORS = tuple(itertools.product((0.0, 0.03, 0.2, 0.55, 0.9, 1.0), repeat=3))
D50 = ILLUMINANTS[Observer.DEG_2][Illuminant.D50]
TOLERANCE = 1e-12


class TestKernels(unittest.TestCase):
    """Tests for the functions of `kernels`"""

    def compare(self, name: str, public, colors, kernel=None) -> list:
        """Compares a kernel with its public function on every color and returns the results of the kernel

        `public` takes a color as one tuple, and so does `kernel`, for the kernels with more arguments.
        """
        kernel = kernel or getattr(kernels, name)
        results = [kernel(color) for color in colors]
        for color, result in zip(colors, results):
            expected = public(color)
            if not all_close(result, expected, TOLERANCE):
                self.fail(f"{name}({color}): the kernel gives {result} and the public function {expected}")
        return results

    def test_ICC_conversion(self):
        """Test the prepared conversions with ICC profiles, in both directions"""
        arguments = (ICCRenderingIntent.RELATIVE_COLORIMETRIC, True, MatrixSource.CALCULATED_XY_WHITE)
        for profile in (DEFAULT_CMYK_PROFILE, make_press_profile()):
            to_inks = kernels.get_ICC_conversion(ColorSpace.SRGB, profile, *arguments)
            inks = self.compare("get_ICC_conversion", partial(
                cu.RGB_to_CMYK, profile=profile, output=ScaleOut.NORMALIZED), RGB_COLORS, to_inks)
            from_inks = kernels.get_ICC_conversion(profile, ColorSpace.SRGB, *arguments)
            self.compare("get_ICC_conversion", partial(cu.CMYK_to_RGB, profile=profile, output=RGBOut.NORMALIZED),
                         inks, lambda CMYK, kernel=from_inks: kernels.clip_RGB(kernel(CMYK)))

    def test_exports(self):
        """Test that the module exports exactly the functions that the tests below compare, with their input and \
            output described"""
        pairs = (("RGB", "HSL"), ("RGB", "HLS"), ("RGB", "HSV"), ("RGB", "HSI"), ("RGB", "HSP"), ("HSV", "HSL"),
                 ("RGB", "HCL"), ("RGB", "IHLS"), ("RGB", "YCbCr"), ("RGB", "XYZ"), ("XYZ", "Lab"),
                 ("Lab", "LChab"), ("XYZ", "Luv"), ("Luv", "LChuv"), ("XYZ", "Yxy"), ("XYZ", "Oklab"), ("Oklab", "OkLCh"))
        names = {name for first, second in pairs for name in (f"{first}_to_{second}", f"{second}_to_{first}")}
        self.assertEqual(set(kernels.__all__), names | {
            "RGB_to_CMYK_approx", "CMYK_to_RGB_approx", "get_ICC_conversion", "get_hue", "apply_matrix", "clip_RGB"})
        for name in kernels.__all__:
            with self.subTest(function=name):
                self.assertIn("### Args:", getattr(kernels, name).__doc__)
                self.assertIn("### Returns:", getattr(kernels, name).__doc__)

    def test_hue_models(self):
        """Test the kernels of the hue models, with the hue in turns"""
        for model in ("HSL", "HLS", "HSV", "HSI", "HSP"):
            to_model, from_model = f"RGB_to_{model}", f"{model}_to_RGB"
            values = self.compare(to_model, partial(getattr(cu, to_model), output=HueOut.NORMALIZED), RGB_COLORS)
            self.compare(from_model, partial(getattr(cu, from_model), output=RGBOut.NORMALIZED), values)
        for source, target in (("HSV", "HSL"), ("HSL", "HSV")):
            name = f"{source}_to_{target}"
            values = [getattr(kernels, f"RGB_to_{source}")(color) for color in RGB_COLORS]
            self.compare(name, partial(getattr(cu, name), output=HueOut.NORMALIZED), values)

    def test_get_hue(self):
        """Test the kernel of the hue, which returns a single number"""
        for color in RGB_COLORS:
            self.assertAlmostEqual(kernels.get_hue(color), cu.get_hue(color, output=ScaleOut.NORMALIZED), delta=TOLERANCE)

    def test_research_models(self):
        """Test the kernels of HCL and IHLS, with the hue in radians"""
        def to_turns(kernel):
            """Returns the kernel with its hue in turns, as the `NORMALIZED` output of the public functions"""
            def convert(color):
                hue, *others = kernel(color)
                return (degrees(hue) % 360) / 360, *others
            return convert

        for gamma, Y0 in ((3, 100), (30, 10)):
            options = {"gamma": gamma, "Y0": Y0}
            kernel = partial(kernels.RGB_to_HCL, **options)
            self.compare("RGB_to_HCL", partial(research_models.RGB_to_HCL, **options, output=HueOut.NORMALIZED), RGB_COLORS,
                         to_turns(kernel))
            HCL = [kernel(color) for color in RGB_COLORS]
            self.assertTrue(all(-pi < H <= pi for H, _, _ in HCL))
            for exact in (True, False):
                public = partial(research_models.HCL_to_RGB, **options, exact=exact, big_float=False,
                                 output=RGBOut.NORMALIZED)
                kernel = partial(kernels.HCL_to_RGB, **options, exact=exact)
                self.compare("HCL_to_RGB", lambda HCL, public=public: public(HCL[0] / (2 * pi), *map(float, HCL[1:])), HCL,
                             lambda HCL, kernel=kernel: kernels.clip_RGB(kernel(HCL)))

        self.compare("RGB_to_IHLS", partial(research_models.RGB_to_IHLS, output=HueOut.NORMALIZED), RGB_COLORS,
                     to_turns(kernels.RGB_to_IHLS))
        IHLS = [kernels.RGB_to_IHLS(color) for color in RGB_COLORS]
        self.assertTrue(all(0 <= H < 2 * pi for H, _, _ in IHLS))
        self.compare("IHLS_to_RGB", lambda HYS: research_models.IHLS_to_RGB(
            HYS[0] / (2 * pi), *HYS[1:], gamut=Gamut.KEEP, output=RGBOut.NORMALIZED), IHLS)

    def test_cmyk_and_ycbcr(self):
        """Test the kernels that take an option: the formula of CMYK and the standard of Y'CbCr"""
        for formula in CMYKFormula:
            options = {"formula": formula}
            values = self.compare(
                "RGB_to_CMYK_approx", partial(cu.RGB_to_CMYK_approx, **options, output=ScaleOut.NORMALIZED), RGB_COLORS,
                partial(kernels.RGB_to_CMYK_approx, **options))
            self.compare("CMYK_to_RGB_approx", partial(cu.CMYK_to_RGB_approx, **options, output=RGBOut.NORMALIZED), values,
                         partial(kernels.CMYK_to_RGB_approx, **options))
        for standard in YCbCrStandard:
            options = {"standard": standard}
            values = self.compare("RGB_to_YCbCr", partial(video.RGB_to_YCbCr, **options, output=ScaleOut.NORMALIZED),
                                  RGB_COLORS, partial(kernels.RGB_to_YCbCr, **options))
            self.compare("YCbCr_to_RGB", partial(video.YCbCr_to_RGB, **options, output=RGBOut.NORMALIZED), values,
                         partial(kernels.YCbCr_to_RGB, **options))

    def test_cie(self):
        """Test the kernels of the CIE color spaces"""
        XYZ = [colorimetry.RGB_to_XYZ(color, white=Illuminant.D50, output=ScaleOut.NORMALIZED) for color in RGB_COLORS]
        for space, polar in (("Lab", "LChab"), ("Luv", "LChuv")):
            whites = {"xyz_white": Illuminant.D50, f"{space.lower()}_white": Illuminant.D50}
            values = self.compare(f"XYZ_to_{space}", partial(getattr(colorimetry, f"XYZ_to_{space}"), big_float=False, **whites),
                                  XYZ, partial(getattr(kernels, f"XYZ_to_{space}"), white=D50))
            self.compare(f"{space}_to_XYZ", partial(getattr(colorimetry, f"{space}_to_XYZ"), **whites, output=ScaleOut.NORMALIZED),
                         values, partial(getattr(kernels, f"{space}_to_XYZ"), white=D50))
            polar_values = self.compare(
                f"{space}_to_{polar}", partial(getattr(colorimetry, f"{space}_to_{polar}"), output=LStarOut.DIRECT), values)
            self.compare(f"{polar}_to_{space}", partial(getattr(colorimetry, f"{polar}_to_{space}"), output=LStarOut.DIRECT),
                         polar_values)

        values = self.compare(
            "XYZ_to_Yxy", partial(colorimetry.XYZ_to_Yxy, big_float=False, white=Illuminant.D50, output=ScaleOut.NORMALIZED),
            XYZ, partial(kernels.XYZ_to_Yxy, white=D50))
        self.compare("Yxy_to_XYZ", partial(colorimetry.Yxy_to_XYZ, big_float=False, output=ScaleOut.NORMALIZED), values)

    def test_oklab(self):
        """Test the kernels of Oklab and OkLCh"""
        XYZ = [colorimetry.RGB_to_XYZ(color, white=Illuminant.CSS_D65, output=ScaleOut.NORMALIZED) for color in RGB_COLORS]
        values = self.compare(
            "XYZ_to_Oklab", partial(colorimetry.XYZ_to_Oklab, big_float=False, xyz_white=Illuminant.CSS_D65), XYZ)
        self.compare("Oklab_to_XYZ", partial(colorimetry.Oklab_to_XYZ, xyz_white=Illuminant.CSS_D65,
                                             output=ScaleOut.NORMALIZED), values)
        polar_values = self.compare("Oklab_to_OkLCh", colorimetry.Oklab_to_OkLCh, values)
        self.compare("OkLCh_to_Oklab", colorimetry.OkLCh_to_Oklab, polar_values)

    def test_rgb_and_xyz(self):
        """Test the kernels between RGB and XYZ, with an illuminant, a white given as X, Y, Z and the options of a \
            transfer function"""
        white_values = (0.97, 1.0, 0.85)
        for color_space, white, observer, options in (
                (ColorSpace.SRGB, Illuminant.D65, Observer.DEG_2, {}), (ColorSpace.ADOBE_RGB, white_values, Observer.DEG_2, {}),
                (ColorSpace.REC_2020, Illuminant.D50, Observer.DEG_10, {}),
                (ColorSpace.ARRI_WIDE_GAMUT_3, Illuminant.D50, Observer.DEG_2, {"EI": 1600})):
            arguments = {"color_space": color_space, "white": white, "observer": observer, "adaptation": Adaptation.CAT02}
            source = {"matrix_source": MatrixSource.CALCULATED_XY_WHITE}
            values = self.compare(
                "RGB_to_XYZ", partial(colorimetry.RGB_to_XYZ, **arguments, options=options, output=ScaleOut.NORMALIZED),
                RGB_COLORS, partial(kernels.RGB_to_XYZ, **arguments, **source, **options))
            # Some of the second ones are outside the gamut
            values += itertools.product((0.05, 0.4, 0.8), repeat=3)
            for gamut in Gamut:
                gamut_options = {"gamut": gamut, "mapping": GamutMapping.BINARY_SEARCH}
                kernel = partial(kernels.XYZ_to_RGB, **arguments, **gamut_options, **source, **options)
                self.compare(
                    "XYZ_to_RGB", partial(colorimetry.XYZ_to_RGB, **arguments, **gamut_options, options=options, big_float=False,
                                          output=RGBOut.NORMALIZED), values,
                    kernel if gamut != Gamut.CLIP else lambda XYZ, kernel=kernel: kernels.clip_RGB(kernel(XYZ)))

    def test_matrix_route(self):
        """Test the conversions between RGB and XYZ, made of a transfer kernel, a matrix and the clipping"""
        for color_space in (ColorSpace.SRGB, ColorSpace.ADOBE_RGB, ColorSpace.REC_2020):
            transfer = COLOR_SPACES[color_space].transfer_kernel
            to_XYZ = colorimetry.get_working_space_matrix(color_space, Illuminant.D50)
            to_RGB = colorimetry.get_working_space_matrix(color_space, Illuminant.D50, to_xyz=False)
            options = {"color_space": color_space, "white": Illuminant.D50}
            for color in RGB_COLORS:
                XYZ = kernels.apply_matrix(to_XYZ, transfer(color, decode=True))
                expected = colorimetry.RGB_to_XYZ(color, **options, output=ScaleOut.NORMALIZED)
                self.assertTrue(all_close(XYZ, expected, TOLERANCE), (color_space, color, XYZ, expected))

            # Some of these are outside the gamut
            for XYZ in itertools.product((0.05, 0.4, 0.8), repeat=3):
                RGB = transfer(kernels.clip_RGB(kernels.apply_matrix(to_RGB, XYZ)))
                expected = colorimetry.XYZ_to_RGB(XYZ, **options, big_float=False, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(RGB, expected, TOLERANCE), (color_space, XYZ, RGB, expected))

    def test_docstring_example(self):
        """Test that the example in the docstring of the module runs and gives the values of `RGB_to_Lab`"""
        namespace: dict = {}
        example = doctest.DocTestParser().get_doctest(kernels.__doc__, namespace, "kernels", None, None)
        result = doctest.DocTestRunner(verbose=False).run(example, clear_globs=False)
        self.assertEqual(result.failed, 0)
        for color, Lab in zip(example.globs["colors"], example.globs["Lab"]):
            self.assertTrue(all_close(Lab, cu.RGB_to_Lab(color, white=Illuminant.D50), TOLERANCE))


if __name__ == "__main__":
    unittest.main()
