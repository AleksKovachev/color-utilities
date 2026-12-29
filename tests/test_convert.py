"""Tests for the `convert` module"""
# pylint: disable=invalid-name
import inspect
import math
import unittest
from collections.abc import Callable
from itertools import product

import color_utilities as cu
from color_utilities import (Adaptation, CMYKFormula, ColorModel, ColorSpace, Gamut, GamutMapping, HueOut, Illuminant,
                             IndependentSpace, LStarOut, MatrixSource, Observer, RGBOut, ScaleOut, YCbCrStandard,
                             colorimetry, convert, research_models, settings, video)
from color_utilities.convert import _MODEL_OPTIONS

# The color forms by the names the functions have for them. RGB is sRGB, the default of the functions.
FORMS = {
    "RGB": ColorSpace.SRGB, "HSL": ColorModel.HSL, "HLS": ColorModel.HLS, "HSV": ColorModel.HSV,
    "HSI": ColorModel.HSI, "HSP": ColorModel.HSP, "IHLS": ColorModel.IHLS, "HCL": ColorModel.HCL,
    "CMYK": ColorModel.CMYK, "YCbCr": ColorModel.YCBCR, "XYZ": IndependentSpace.XYZ, "Yxy": IndependentSpace.YXY,
    "Lab": IndependentSpace.LAB, "LChab": IndependentSpace.LCHAB, "Luv": IndependentSpace.LUV,
    "LChuv": IndependentSpace.LCHUV, "Oklab": IndependentSpace.OKLAB, "OkLCh": IndependentSpace.OKLCH}
HUE_COLORS = ((0, 0, 0), (20, 100, 62), (200, 0, 50), (400, 30, 90), (0.6, 0.4, 0.3), (120, 0.5, 0.25))
LAB_COLORS = ((0, 0, 0), (100, 0, 0), (50, 20, -30), (50.5, 100, -100))
LCH_COLORS = ((0, 0, 0), (100, 0, 0), (50, 40, 250), (50.5, 150, 320))
# Colors of each form: the ends of the ranges, grays, ints and floats, and colors outside the sRGB gamut
COLORS = {
    "RGB": (("ff8040",), (0, 0, 0), (255, 255, 255), (128, 128, 128), (13, 200, 77), (0.2, 0.5, 0.9)),
    **{name: HUE_COLORS for name in ("HSL", "HLS", "HSV", "HSI", "HSP", "IHLS", "HCL")},
    "CMYK": ((0, 0, 0, 0), (0, 0, 0, 100), (10, 20, 30, 40), (0.0, 0.5, 0.75, 0.1)),
    "YCbCr": ((16, 128, 128), (235, 128, 128), (81, 90, 240), (0.5, 0.1, -0.2)),
    "XYZ": ((0, 0, 0), (20, 30, 40), (41.24, 21.26, 1.93), (10.0, 5.0, 90.0)),
    "Yxy": ((0, 0.3127, 0.329), (100, 0.3127, 0.329), (20, 0.64, 0.33), (50.0, 0.2, 0.1)),
    "Lab": LAB_COLORS, "Luv": LAB_COLORS, "LChab": LCH_COLORS, "LChuv": LCH_COLORS,
    "Oklab": ((0, 0, 0), (1, 0, 0), (0.6, 0.1, -0.1), (0.7, 0.3, 0.3)),
    "OkLCh": ((0, 0, 0), (1, 0, 0), (0.6, 0.15, 250), (0.7, 0.4, 30))}
# Unrounded output formats that convert reads back with big_float=False
UNROUNDED = {RGBOut: RGBOut.NORMALIZED, HueOut: HueOut.NORMALIZED, ScaleOut: ScaleOut.NORMALIZED,
             LStarOut: LStarOut.DIRECT}


def get_named_functions() -> dict[tuple[str, str], Callable]:
    """Returns the library's functions that convert between two forms of `FORMS`, by the names of the forms"""
    functions = {}
    for module in (cu, colorimetry, video, research_models):
        for name in module.__all__:
            source, _, target = name.partition("_to_")
            if source in FORMS and target in FORMS and (source, target) != ("RGB", "RGB"):
                functions[source, target] = getattr(module, name)
    return functions


NAMED_FUNCTIONS = get_named_functions()


def get_output_type(form) -> type | None:
    """Returns the enum of the output formats of a color form, or None for the forms without them"""
    if isinstance(form, ColorSpace):
        return RGBOut
    if form in (IndependentSpace.OKLAB, IndependentSpace.OKLCH):
        return None
    if form in (ColorModel.CMYK, ColorModel.YCBCR, IndependentSpace.XYZ, IndependentSpace.YXY):
        return ScaleOut
    return HueOut if isinstance(form, ColorModel) else LStarOut


def convert_unrounded(color, source, target, **kwargs):
    """Converts between two forms with unrounded values on both sides"""
    if ColorModel in (type(source), type(target)):
        kwargs.setdefault("color_space", ColorSpace.SRGB)
    return convert(color, source=source, target=target, big_float=False,
                   output=UNROUNDED.get(get_output_type(target)), **kwargs)


class TestConvert(unittest.TestCase):
    """Tests for convert"""

    def assert_same(self, result, expected):
        """Checks that two results have the same types, equal ints and strings, and floats that match within 1e-12"""
        self.assertEqual(type(result), type(expected))
        if isinstance(expected, str):
            self.assertEqual(result, expected)
            return
        self.assertEqual([type(i) for i in result], [type(i) for i in expected])
        for value, other in zip(result, expected):
            if isinstance(other, int):
                self.assertEqual(result, expected)
            else:
                self.assertTrue(math.isclose(value, other, rel_tol=1e-12, abs_tol=1e-12), f"{result} != {expected}")

    def compare(self, source: str, target: str, color: tuple, named_options: dict, options: dict) -> None:
        """Checks that convert gives the results of a named function, or raises the same type of error"""
        function = NAMED_FUNCTIONS[source, target]
        with self.subTest(function=function.__name__, color=color, options=named_options):
            try:
                expected = function(*color, **named_options)
            except (TypeError, ValueError) as error:
                with self.assertRaises(type(error)):
                    convert(*color, source=FORMS[source], target=FORMS[target], **options)
                return
            self.assert_same(convert(*color, source=FORMS[source], target=FORMS[target], **options), expected)

    def test_named_functions(self):
        """Test that convert gives the results of every named function, in every output format"""
        self.assertGreaterEqual(len(NAMED_FUNCTIONS), 50)
        for source, target in NAMED_FUNCTIONS:
            for color in COLORS[source]:
                self.compare(source, target, color, {}, {})
                for output in get_output_type(FORMS[target]) or ():
                    self.compare(source, target, color, {"output": output}, {"output": output})

    def test_named_defaults(self):
        """Test that the options of the color models have the defaults of the named functions"""
        for name in ("HCL", "CMYK", "YCbCr"):
            defaults = {}
            for pair in (("RGB", name), (name, "RGB")):
                parameters = inspect.signature(NAMED_FUNCTIONS[pair]).parameters
                defaults |= {option: parameters[option].default for option in _MODEL_OPTIONS[FORMS[name]]
                             if option in parameters}
            self.assertEqual(defaults, _MODEL_OPTIONS[FORMS[name]])

    def test_named_settings(self):
        """Test the results of the named functions with other whites, observers, adaptations, depths and gamuts"""
        for source, target in NAMED_FUNCTIONS:
            parameters = inspect.signature(NAMED_FUNCTIONS[source, target]).parameters
            for color in COLORS[source]:
                for name, value in (("adaptation", Adaptation.CAT16), ("observer", Observer.DEG_10),
                                    ("gamut", Gamut.KEEP), ("gamut", Gamut.MAP), ("big_float", False)):
                    if name in parameters:
                        self.compare(source, target, color, {name: value}, {name: value})
                if "gamut" in parameters:
                    options = {"gamut": Gamut.MAP, "mapping": GamutMapping.RAY_TRACE}
                    self.compare(source, target, color, options, options)
                if "depth" in parameters and color != ("ff8040",):
                    self.compare(source, target, color, {"depth": 10}, {"depth": 10})
                if "illuminant" in parameters:
                    side = "source" if isinstance(FORMS[source], IndependentSpace) else "target"
                    self.compare(source, target, color, {"illuminant": Illuminant.D75},
                                 {f"{side}_illuminant": Illuminant.D75})
                for name in parameters.keys() & {"xyz_illuminant", "lab_illuminant", "luv_illuminant"}:
                    side = "source" if source.lower() == name.partition("_")[0] else "target"
                    self.compare(source, target, color, {name: Illuminant.A}, {f"{side}_illuminant": Illuminant.A})

    def test_named_model_options(self):
        """Test the results of the named functions with the options of the color models"""
        for name, options in (("HCL", {"gamma": 10, "Y0": 50}), ("CMYK", {"formula": CMYKFormula.POSTSCRIPT}),
                              ("YCbCr", {"standard": YCbCrStandard.BT_2020, "legal": False})):
            for color in COLORS["RGB"]:
                self.compare("RGB", name, color, options, {"target_options": options})
            for color in COLORS[name]:
                self.compare(name, "RGB", color, options, {"source_options": options})
        options = {"exact": False}
        self.compare("HCL", "RGB", (20, 100, 62), options, {"source_options": options})

    def test_imaginary_colors(self):
        """Test that the XYZ values on the way are refused where the named functions refuse them"""
        with settings(allow_imaginary_colors=False):
            for source, target in NAMED_FUNCTIONS:
                for color in COLORS[source]:
                    self.compare(source, target, color, {}, {})
            # The green of ACES2065-1 has a negative X and Z, which only XYZ output can have
            green = {"source": ColorSpace.ACES2065_1, "target_illuminant": Illuminant.D65}
            with self.assertRaises(ValueError):
                convert(0, 255, 0, target=IndependentSpace.LAB, **green)
            with self.assertRaises(ValueError):
                convert(50, -300, 0, source=IndependentSpace.LAB, target=IndependentSpace.LUV)
            self.assertLess(min(convert(0, 255, 0, target=IndependentSpace.XYZ, **green)), 0)
            # The polar form of a space needs no XYZ
            self.assertEqual(convert(50, -300, 0, source=IndependentSpace.LAB, target=IndependentSpace.LCHAB),
                             (50.0, 300.0, 180.0))

    def test_ycbcr_codes(self):
        """Test that Y'CbCr codes are those of RGB_to_YCbCr, which calculates them in integers"""
        for depth, target_depth in ((8, 8), (8, 10), (10, 8), (12, 12), (16, 16)):
            step = (2 ** depth - 1) // 5
            for RGB in product(range(0, 2 ** depth, step), repeat=3):
                for standard, legal in product(YCbCrStandard, (True, False)):
                    expected = video.RGB_to_YCbCr(RGB, standard=standard, depth=depth, target_depth=target_depth,
                                                  legal=legal)
                    result = convert(RGB, source=ColorSpace.SRGB, target=ColorModel.YCBCR, depth=depth,
                                     target_depth=target_depth, target_options={"standard": standard, "legal": legal})
                    self.assertEqual(result, expected)

    def test_rgb_color_spaces(self):
        """Test that two RGB color spaces give the results of RGB_to_RGB, with their options and depths"""
        for source, target in product((ColorSpace.SRGB, ColorSpace.PROPHOTO, ColorSpace.REC_2020), ColorSpace):
            for kwargs in ({}, {"gamut": Gamut.MAP}, {"output": RGBOut.DIRECT}, {"depth": 10, "target_depth": 12},
                           {"adaptation": Adaptation.CAT02}):
                with self.subTest(source=source, target=target, kwargs=kwargs):
                    try:
                        expected = colorimetry.RGB_to_RGB(200, 20, 250, source=source, target=target, **kwargs)
                    except (TypeError, ValueError) as error:
                        with self.assertRaises(type(error)):
                            convert(200, 20, 250, source=source, target=target, **kwargs)
                        continue
                    self.assertEqual(convert(200, 20, 250, source=source, target=target, **kwargs), expected)
        for options in ({"pure_gamma": True}, {"negatives": cu.Negatives.CLAMP}):
            pair = {"source": ColorSpace.SRGB, "target": ColorSpace.DISPLAY_P3, "output": RGBOut.DIRECT}
            self.assertEqual(convert("ff8040", **pair, source_options=options),
                             colorimetry.RGB_to_RGB("ff8040", **pair, source_options=options))

    def test_round_trips(self):
        """Test that every pair of forms round-trips

        The default matrices have the xy white of each RGB color space, which is a little off its illuminant in the \
            table. ProPhoto RGB has another illuminant (D50) than the others (D65), so with them these colors come \
            back up to 5e-5 off."""
        forms = [*FORMS.values(), ColorSpace.DISPLAY_P3, ColorSpace.REC_2020, ColorSpace.PROPHOTO]
        for matrix_source, color in product((MatrixSource.CALCULATED_XY_WHITE, MatrixSource.CALCULATED_TABLE_WHITE),
                                            ((200, 120, 90), (60, 90, 180))):
            with settings(matrix_source=matrix_source):
                colors = {form: convert_unrounded(color, ColorSpace.SRGB, form) for form in forms}
                for source, target in product(forms, repeat=2):
                    there = convert_unrounded(colors[source], source, target)
                    back = convert_unrounded(there, target, source)
                    exact = matrix_source is MatrixSource.CALCULATED_TABLE_WHITE or ColorSpace.PROPHOTO not in (
                        source, target)
                    with self.subTest(matrix_source=matrix_source, color=color, source=source, target=target):
                        for value, expected in zip(back, colors[source], strict=True):
                            self.assertAlmostEqual(value, expected, delta=1e-9 if exact else 6e-5)

    def test_chains(self):
        """Test pairs without a named function against the chain of the named functions between them"""
        N = RGBOut.NORMALIZED
        self.assert_same(convert(20, 100, 62, source=ColorModel.HSL, target=IndependentSpace.LAB),
                         cu.RGB_to_Lab(cu.HSL_to_RGB(20, 100, 62, output=N)))
        self.assert_same(convert(50, 20, -30, source=IndependentSpace.LAB, target=ColorModel.CMYK),
                         cu.RGB_to_CMYK(cu.Lab_to_RGB(50, 20, -30, output=N)))
        self.assert_same(convert(50, 40, 250, source=IndependentSpace.LCHAB, target=IndependentSpace.OKLCH),
                         colorimetry.Oklab_to_OkLCh(colorimetry.XYZ_to_Oklab(colorimetry.Lab_to_XYZ(
                             colorimetry.LChab_to_Lab(50, 40, 250), xyz_illuminant=Illuminant.CSS_D65),
                             xyz_illuminant=Illuminant.CSS_D65)))
        self.assert_same(convert(0, 50, 75, 10, source=ColorModel.CMYK, target=ColorModel.HSV),
                         cu.RGB_to_HSV(cu.CMYK_to_RGB(0, 50, 75, 10, output=N)))

    def test_model_color_space(self):
        """Test which RGB color space a color model describes"""
        P3 = ColorSpace.DISPLAY_P3
        N = RGBOut.NORMALIZED
        # The one of the other side
        self.assertEqual(convert(20, 100, 62, source=ColorModel.HSL, target=P3), cu.HSL_to_RGB(20, 100, 62))
        self.assertEqual(convert("ff8040", source=P3, target=ColorModel.HSL), cu.RGB_to_HSL("ff8040"))
        # sRGB without one
        self.assertEqual(convert(20, 100, 62, source=ColorModel.HSL, target=IndependentSpace.XYZ),
                         convert(20, 100, 62, source=ColorModel.HSL, target=IndependentSpace.XYZ,
                                 color_space=ColorSpace.SRGB))
        # The given one
        expected = colorimetry.RGB_to_RGB(cu.HSL_to_RGB(20, 100, 62, output=N), source=ColorSpace.SRGB, target=P3)
        self.assertEqual(convert(20, 100, 62, source=ColorModel.HSL, target=P3, color_space=ColorSpace.SRGB), expected)
        expected = cu.RGB_to_Lab(cu.HSL_to_RGB(20, 100, 62, output=N), color_space=P3)
        self.assert_same(convert(20, 100, 62, source=ColorModel.HSL, target=IndependentSpace.LAB, color_space=P3),
                         expected)
        with self.assertRaisesRegex(TypeError, "color_space"):
            convert("ff8040", source=ColorSpace.SRGB, target=IndependentSpace.LAB, color_space=P3)

    def test_illuminants(self):
        """Test that a polar form, its space and Yxy keep the white of the source, and the others get their default"""
        A = Illuminant.A
        S = IndependentSpace
        Lab = (50.0, 20.0, -30.0)
        self.assert_same(convert(Lab, source=S.LAB, target=S.LCHAB, source_illuminant=A), colorimetry.Lab_to_LChab(Lab))
        self.assertEqual(convert(Lab, source=S.LAB, target=S.LAB, source_illuminant=A), Lab)
        self.assert_same(convert(20, 30, 40, source=S.XYZ, target=S.YXY, source_illuminant=A),
                         colorimetry.XYZ_to_Yxy(20, 30, 40))
        self.assertEqual(convert(0, 0, 0, source=S.XYZ, target=S.YXY, source_illuminant=A),
                         colorimetry.XYZ_to_Yxy(0, 0, 0, illuminant=A))
        self.assert_same(convert(20, 30, 40, source=S.XYZ, target=S.LAB, source_illuminant=A),
                         colorimetry.XYZ_to_Lab(20, 30, 40, xyz_illuminant=A))
        # Another white for the same space adapts the color
        self.assert_same(convert(20, 30, 40, source=S.XYZ, target=S.XYZ, target_illuminant=A), tuple(
            float(i) for i in colorimetry.apply_chromatic_adaptation((20, 30, 40), Illuminant.D65, A)))
        # The white of a space stays the white
        for i, j in zip(convert(100, 0, 0, source=S.LCHAB, target=S.LAB, target_illuminant=A), (100, 0, 0)):
            self.assertAlmostEqual(i, j, delta=1e-9)

        for kwargs, error in (({"source": ColorSpace.SRGB, "target": S.LAB, "source_illuminant": A}, TypeError),
                              ({"source": ColorSpace.SRGB, "target": S.OKLAB, "target_illuminant": A}, ValueError),
                              ({"source": S.OKLCH, "target": S.OKLAB, "observer": Observer.DEG_10}, ValueError),
                              ({"source": S.LAB, "target": ColorModel.HSL, "target_illuminant": A}, TypeError)):
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                convert(0.5, 0.1, 0.1, **kwargs)

    def test_same_form(self):
        """Test that a color that stays in its form only changes its output format"""
        M = ColorModel
        self.assertEqual(convert(400, 30, 90, source=M.HSL, target=M.HSL), (40, 30, 90))
        # Outside the RGB range, so R, G and B would change it
        self.assertEqual(convert(0, 100, 90, source=M.HSI, target=M.HSI), (0, 100, 90))
        self.assertEqual(convert(50.0, 40.0, 400.0, source=IndependentSpace.LCHUV, target=IndependentSpace.LCHUV),
                         (50.0, 40.0, 40.0))
        self.assertEqual(convert(235, 128, 128, source=M.YCBCR, target=M.YCBCR, target_options={"legal": False}),
                         (255, 128, 128))
        self.assertEqual(convert(235, 128, 128, source=M.YCBCR, target=M.YCBCR, depth=8, target_depth=10),
                         (940, 512, 512))
        # Another standard needs R, G, B
        self.assertEqual(
            convert(81, 90, 240, source=M.YCBCR, target=M.YCBCR, target_options={"standard": YCbCrStandard.BT_709}),
            video.RGB_to_YCbCr(video.YCbCr_to_RGB(81, 90, 240, output=RGBOut.NORMALIZED), standard=YCbCrStandard.BT_709))

    def test_gray_hues(self):
        """Test that HSL, HSV and HLS keep the hue of a gray between them"""
        models = (ColorModel.HSL, ColorModel.HSV, ColorModel.HLS)
        for source, target in product(models, repeat=2):
            color = (200, 50, 0) if source is ColorModel.HLS else (200, 0, 50)
            expected = (200, 50, 0) if target is ColorModel.HLS else (200, 0, 50)
            with self.subTest(source=source, target=target):
                self.assertEqual(convert(color, source=source, target=target), expected)

    def test_gamut(self):
        """Test what the R, G, B values of a color model outside the range get"""
        # An intensity too high for its hue and saturation: R is 2.7
        HSI = (0, 1.0, 0.9)
        pair = {"source": ColorModel.HSI, "target": IndependentSpace.XYZ}
        self.assert_same(convert(HSI, **pair), colorimetry.RGB_to_XYZ("ff0000"))
        self.assert_same(convert(HSI, **pair, gamut=Gamut.KEEP), colorimetry.RGB_to_XYZ(2.7, 0.0, 0.0))
        self.assert_same(convert(HSI, **pair, gamut=Gamut.MAP), colorimetry.RGB_to_XYZ(
            cu.HSI_to_RGB(HSI, gamut=Gamut.MAP, output=RGBOut.NORMALIZED)))
        with self.assertRaisesRegex(ValueError, "HSL"):
            convert(HSI, source=ColorModel.HSI, target=ColorModel.HSL, gamut=Gamut.KEEP)
        # A D65 white has G a hair above 1 in sRGB, which rounds to the code 255
        self.assertEqual(convert(95.047, 100.0, 108.883, source=IndependentSpace.XYZ, target=ColorModel.HSV,
                                 gamut=Gamut.KEEP)[2], 100)
        with self.assertRaises(ValueError):
            convert(1.2, 0.5, 0.1, source=ColorSpace.SRGB, target=ColorModel.HSL)

    def test_errors(self):
        """Test the errors of arguments that aren't members of their enums or don't fit the color forms"""
        sRGB, HSL, LAB = ColorSpace.SRGB, ColorModel.HSL, IndependentSpace.LAB
        for kwargs in ({"source": "sRGB", "target": LAB}, {"source": sRGB, "target": None},
                       {"source": ColorModel.RGB, "target": LAB}, {"source": sRGB, "target": ColorModel.RGB},
                       {"source": sRGB, "target": LAB, "output": RGBOut.HEX},
                       {"source": sRGB, "target": IndependentSpace.OKLAB, "output": LStarOut.ROUND},
                       {"source": sRGB, "target": HSL, "output": "hex"},
                       {"source": sRGB, "target": HSL, "gamut": "clip"}, {"source": sRGB, "target": HSL, "mapping": 1},
                       {"source": sRGB, "target": HSL, "adaptation": "Bradford"},
                       {"source": sRGB, "target": HSL, "color_space": "sRGB"},
                       {"source": sRGB, "target": HSL, "target_options": {"gamma": 3}},
                       {"source": sRGB, "target": HSL, "source_options": {"pure_gamma": True}},
                       {"source": sRGB, "target": LAB, "source_options": {"wrong": True}},
                       {"source": sRGB, "target": LAB, "target_options": {"gamma": 3}},
                       {"source": sRGB, "target": ColorModel.CMYK, "target_options": {"formula": "simple"}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                convert("ff8040", **kwargs)
        with self.assertRaises(ValueError):
            convert("ff8040", source=sRGB, target=ColorModel.HCL, target_options={"Y0": 0})
        with self.assertRaises(TypeError):
            convert("ff8040", source=HSL, target=sRGB)

    def test_inputs_stay(self):
        """Test that the dictionaries of options keep their contents"""
        source_options, target_options = {"pure_gamma": True}, {"legal": False}
        convert("ff8040", source=ColorSpace.SRGB, target=ColorModel.YCBCR, color_space=ColorSpace.REC_709, depth=8,
                source_options=source_options, target_options=target_options)
        self.assertEqual((source_options, target_options), ({"pure_gamma": True}, {"legal": False}))


if __name__ == "__main__":
    unittest.main()
