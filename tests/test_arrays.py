"""Tests for the public functions with numpy arrays of many colors

Every function that takes them is compared with itself, called with one color at a time.
"""
# pylint: disable=invalid-name
import ast
import inspect
import itertools
import unittest
import warnings
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import numpy

import color_utilities as cu
from color_utilities import (Adaptation, ColorModel, ColorSpace, Gamut, GamutMapping, Hex_to_RGB, HSI_to_RGB,
                             HSL_to_RGB, HueOut, ICCRenderingIntent, Illuminant, Negatives, Observer, RGB_to_Hex,
                             RGB_to_HSL, RGBOut, convert, convert_bit_depth, convert_range, settings)
from color_utilities import colorimetry as cm
from color_utilities import research_models, video
from color_utilities import transfer_functions as tf
from color_utilities.data.constants import DEFAULT_CMYK_PROFILE
from color_utilities._internal import arrays
from color_utilities._kernels import gamut as gamut_kernels
from color_utilities._kernels.transfer_functions.checks import SUPPORTED_DEPTHS

from .icc_profiles import make_link_profile, make_press_profile
from .test_convert import FORMS, UNROUNDED, get_output_type

# Colors at the edges of the formulas: black, white, grays, the corners between the regions of the hue, two and three
# equal values, and a hue that rounds to 360. The random ones come after them.
EDGES = ((0, 0, 0), (1, 1, 1), (0.5, 0.5, 0.5), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 1),
         (0.2, 0.2, 0.7), (0.7, 0.2, 0.2), (0.3, 0.9, 0.3), (1, 1, 0.999999), (0.5, 1, 1), (0.25, 1, 0.5), (1e-9, 0, 0),
         (1, 0, 0.005))
OUTPUTS = {"HexOrTuple": tuple(RGBOut), "HueTriplet": tuple(HueOut)}
RGB_OPTIONS = {"depth": (8, 10)}
RGB_DEPTHS = ({}, {"depth": 10})
GAMUT_OPTIONS = {"depth": (8, 10), "gamut": (Gamut.CLIP, Gamut.MAP), "mapping": tuple(GamutMapping)}
# The columns of the hue and of the chroma or the saturation, in the color forms with a hue
HUE_COLUMNS = {"HSL": (0, 1), "HLS": (0, 2), "HSV": (0, 1), "HSI": (0, 1), "HSP": (0, 1), "HCL": (0, 1),
               "IHLS": (0, 2), "LCHAB": (2, 1), "LCHUV": (2, 1), "OKLCH": (2, 1)}


def replace_hue(colors: numpy.ndarray, form: str, output) -> numpy.ndarray:
    """Returns colors with the point that the hue and the chroma make in the place of the hue and the chroma or the
    saturation. Noise moves it only a little, while it can give a gray any hue, and white or black any saturation."""
    hue, chroma = HUE_COLUMNS[form]
    colors = colors.astype(float)
    angles = colors[:, hue] * (2 * numpy.pi / (1 if output is HueOut.NORMALIZED else 360))
    radii = colors[:, chroma]
    if form in ("HSL", "HLS", "HSV", "HSI", "HSP"):
        # The saturation is relative to the largest chroma that the lightness or the value allows
        lightness = colors[:, 3 - chroma] / (1 if output in (HueOut.NORMALIZED, HueOut.HALF_NORMALIZED) else 100)
        radii = radii * (1 - abs(2 * lightness - 1) if form in ("HSL", "HLS") else lightness)
    colors[:, hue], colors[:, chroma] = radii * numpy.cos(angles), radii * numpy.sin(angles)
    return colors


def make_colors() -> tuple[numpy.ndarray, numpy.ndarray]:
    """Returns colors as floats in range 0-1, in the shape (6, 10, 3), and as ints in range 0-100"""
    colors = numpy.concatenate([EDGES, numpy.random.default_rng(7).random((60 - len(EDGES), 3))])
    colors = numpy.reshape(colors, (6, 10, 3))
    return colors, numpy.round(colors * 100).astype(numpy.uint8)


# The options of each function that takes arrays, with the values to test, besides its output formats
FUNCTIONS: dict[Callable, dict[str, tuple]] = {
    cu.RGB_to_WebSafe: {}, cu.RGB_to_Hex: {"depth": (8, 10), "pound": (True, False)},
    cu.convert_bit_depth: {"base_depth": (8, 10), "target_depth": (8, 16)},
    cu.RGB_to_HSL: RGB_OPTIONS, cu.HSL_to_RGB: RGB_OPTIONS, cu.RGB_to_HLS: RGB_OPTIONS, cu.HLS_to_RGB: RGB_OPTIONS,
    cu.RGB_to_HSV: RGB_OPTIONS, cu.HSV_to_RGB: RGB_OPTIONS, cu.HSV_to_HSL: {}, cu.HSL_to_HSV: {},
    cu.RGB_to_HSI: RGB_OPTIONS, cu.HSI_to_RGB: GAMUT_OPTIONS, cu.RGB_to_HSP: RGB_OPTIONS, cu.HSP_to_RGB: GAMUT_OPTIONS,
    cu.HSV_to_HSI: {}, cu.HSV_to_HSP: {}, cu.HSL_to_HSI: {}, cu.HSL_to_HSP: {}, cu.HSI_to_HSV: {}, cu.HSI_to_HSL: {},
    cu.HSI_to_HSP: {}, cu.HSP_to_HSV: {}, cu.HSP_to_HSL: {}, cu.HSP_to_HSI: {}}
# The functions whose arrays hold single values instead of colors, which have tests of their own
SINGLE_VALUES = (cu.Hex_to_RGB, cu.convert_range)

# The sets of options to test for each transfer function, besides the direction, the depth and the output format
NEGATIVES = tuple({"negatives": member} for member in Negatives)
BT1886 = (*NEGATIVES, *({"bt1886": True, **i} for i in NEGATIVES), {"bt1886": True, "LW": 100, "LB": 0.1})
CAMERA = tuple({"reflection": i, "norm_range": j} for i in (True, False) for j in (True, False))
TRANSFER_FUNCTIONS: dict[Callable, tuple[dict, ...]] = {
    tf.sRGB: tuple({"pure_gamma": i, **j} for i in (False, True) for j in NEGATIVES), tf.Rec709: BT1886,
    tf.Rec2020: BT1886, tf.SMPTE_240M: NEGATIVES, tf.linear: ({},), tf.scRGB: ({},),
    tf.gamma_function: tuple({"gamma": i, **j} for i in (1.8, 2) for j in NEGATIVES),
    tf.PQ: NEGATIVES, tf.HLG: NEGATIVES, tf.DCDM: ({},), tf.ROMM: NEGATIVES, tf.ECI: NEGATIVES,
    tf.RIMM: ({}, {"exposure": 0.5}), tf.ERIMM: ({}, {"exp_min": 0.01, "exp_max": 2}),
    tf.ACEScc: ({},), tf.ACEScct: ({},), tf.ACESproxy: ({},),
    tf.BlackmagicFilmGen5: ({},), tf.DaVinciIntermediate: ({},), tf.SLog: CAMERA, tf.SLog2: CAMERA, tf.SLog3: CAMERA,
    tf.VLog: CAMERA, tf.FLog: CAMERA, tf.NLog: CAMERA, tf.DJI_DLog: ({},),
    tf.FilmLight_TLog: ({}, {"w": 64, "g": 8, "o": 0.1}),
    tf.ARRI_LogC3: ({}, {"firmware": 2, "linear": False, "EI": 400}), tf.ARRI_LogC4: ({},),
    tf.REDlog: ({}, {"black_offset": 0.02}), tf.REDlogFilm: ({}, {"black_offset": 0.02}),
    tf.Log3G10: tuple({"method": i} for i in (1, 2, 3)), tf.Log3G12: ({},), tf.Protune: ({},)}
# The values where one segment of a curve meets the next
BREAKPOINTS = (
    0, 0.04045, 0.0031308, 0.018, 0.08124794403514046, 0.018053968510807, 0.0812428582986352, 0.0913, 0.0228, 1 / 512,
    16 / 512, 216 / 24389, 0.08, 0.5, 1 / 12, 0.001 * numpy.e, 2 ** -15, (9.72 - 15) / 17.52, 0.155251141552511,
    0.0078125, 2 ** -9.72, 0.005, 8.283605932402494 * 0.005 + 0.09246575342465753, 0.00262409, 0.02740668,
    0.030001222851889303, 171.2102946929 / 1023, 0.01125, 0.181, 0.01, 0.100537775223865, 0.00089, 452 / 1023, 0.328,
    0.0078, 0.14, 0.075, 0.010591, 5.367655 * 0.010591 + 0.092809, -0.018, 95 / 1023, -0.01, -0.0075,
    (numpy.log2(65504) + 9.72) / 17.52)

# The sets of options to test for each conversion of `colorimetry`, besides the output formats. The names of the
# functions tell which colors they take.
WHITE = (1.1, 1, 0.9)
FROM_RGB = ({}, {"color_space": ColorSpace.ACESCCT, "depth": 10},
            {"color_space": ColorSpace.REC_709, "adaptation": Adaptation.CAT02, "options": {"bt1886": True}})
TO_RGB = (*({"gamut": Gamut.KEEP, **i} for i in FROM_RGB), {}, {"color_space": ColorSpace.ACESCCT, "depth": 10},
          *({"gamut": Gamut.MAP, "mapping": i} for i in GamutMapping))
ONE_WHITE = ({"white": WHITE}, {"white": Illuminant.A, "observer": Observer.DEG_10})
XYZ_LAB = ({}, {"xyz_white": WHITE, "lab_white": Illuminant.D50, "adaptation": Adaptation.CAT16},
           {"xyz_white": Illuminant.D65, "lab_white": Illuminant.D65, "observer": Observer.DEG_10})
XYZ_LUV = tuple({i.replace("lab", "luv"): j for i, j in options.items()} for options in XYZ_LAB)
BIG_FLOAT = ({}, {"big_float": False})
COLORIMETRY: dict[Callable, tuple[dict, ...]] = {
    cm.RGB_to_XYZ: (*FROM_RGB, *ONE_WHITE), cm.XYZ_to_RGB: (*TO_RGB, *ONE_WHITE, *BIG_FLOAT),
    cm.RGB_to_RGB: tuple({"source": ColorSpace.SRGB, "target": ColorSpace.DISPLAY_P3, **i} for i in (
        {}, {"gamut": Gamut.KEEP, "depth": 10, "target_depth": 8}, {"gamut": Gamut.MAP},
        {"target": ColorSpace.REC_709, "source_options": {"pure_gamma": True}, "target_options": {"bt1886": True}})),
    cm.XYZ_to_Lab: (*XYZ_LAB, *BIG_FLOAT), cm.Lab_to_XYZ: XYZ_LAB, cm.Lab_to_LChab: ({},), cm.LChab_to_Lab: ({},),
    cm.XYZ_to_Luv: (*XYZ_LUV, *BIG_FLOAT), cm.Luv_to_XYZ: XYZ_LUV, cm.Luv_to_LChuv: ({},), cm.LChuv_to_Luv: ({},),
    cm.get_Luv_saturation: ({},), cm.XYZ_to_Yxy: (*BIG_FLOAT, *ONE_WHITE), cm.Yxy_to_XYZ: BIG_FLOAT,
    cm.XYZ_to_Oklab: (*BIG_FLOAT, {"xyz_white": WHITE}), cm.Oklab_to_XYZ: ({}, {"xyz_white": WHITE}),
    cm.Oklab_to_OkLCh: ({},), cm.OkLCh_to_Oklab: ({},), cm.RGB_to_Oklab: FROM_RGB, cm.Oklab_to_RGB: TO_RGB,
    cm.RGB_to_OkLCh: FROM_RGB, cm.OkLCh_to_RGB: TO_RGB,
    **dict.fromkeys((cm.RGB_to_Lab, cm.RGB_to_LChab, cm.RGB_to_Luv, cm.RGB_to_LChuv, cm.RGB_to_Yxy),
                    (*FROM_RGB, *ONE_WHITE)),
    **dict.fromkeys((cm.Lab_to_RGB, cm.LChab_to_RGB, cm.Luv_to_RGB, cm.LChuv_to_RGB), (*TO_RGB, *ONE_WHITE)),
    cm.Yxy_to_RGB: (*TO_RGB, *ONE_WHITE, *BIG_FLOAT)}

# The same for the conversions with CMYK and with ICC profiles, and the color space that each one takes
PRESS, LINK = make_press_profile(), make_link_profile()
INTENTS = ({}, *({"profile": PRESS, "intent": i, "black_point_compensation": j} for i, j in zip(
    ICCRenderingIntent, (True, False, False, True))))
GAMUTS = ({"gamut": Gamut.KEEP}, *({"gamut": Gamut.MAP, "mapping": i} for i in GamutMapping))
SPACES = FROM_RGB[1:2] + ({"color_space": ColorSpace.REC_709, "options": {"bt1886": True}},)
APPROX = tuple({"formula": i} for i in cu.CMYKFormula)
WITH_PROFILES: dict[Callable, tuple[str, tuple[dict, ...]]] = {
    cu.RGB_to_CMYK: ("RGB", (*INTENTS, *SPACES)), cu.CMYK_to_RGB: ("CMYK", (*INTENTS, *GAMUTS, *SPACES)),
    cu.RGB_to_CMYK_approx: ("RGB", APPROX), cu.CMYK_to_RGB_approx: ("CMYK", (*APPROX, {"depth": 10})),
    cm.Lab_to_CMYK: ("Lab", INTENTS), cm.CMYK_to_Lab: ("CMYK", INTENTS),
    cm.simulate_print: ("RGB", (*INTENTS, *GAMUTS, *SPACES, {"simulate_paper_color": True}, {"simulate_black_ink": False})),
    cm.is_printable: ("RGB", ({}, {"profile": PRESS, "tolerance": 0.5}, *SPACES)),
    cm.convert_with_device_link: ("RGB", ({"profile": LINK},)),
    cm.convert_with_profiles: ("CMYK", tuple({"source": PRESS, **i} for i in (
        {"target": cu.IndependentSpace.LAB}, {"target": DEFAULT_CMYK_PROFILE, "intent": ICCRenderingIntent.PERCEPTUAL},
        {"target": ColorSpace.DISPLAY_P3, "target_depth": 10},
        *({"target": ColorSpace.SRGB, "output": RGBOut.NORMALIZED, **i} for i in GAMUTS))))}

# The same for the other functions of one color, and what the values of each one are
HUE_MODES = tuple({"mode": i} for i in (ColorModel.RGB, ColorModel.HSL, ColorModel.HSV, ColorModel.HSP, ColorModel.HSI))
SATURATION = (*HUE_MODES, *({"mode": ColorModel.HSP, "value": i} for i in (-100, 300)), {"value": 1000},
              *({"mode": ColorModel.HSI, "value": i} for i in (-3.5, 40)))
BRIGHTNESS = tuple({"operation": i, "value": j, **mode} for i in cu.BrightnessChange for j in (5, 60) for mode in HUE_MODES)
CODES = tuple({"standard": i, "legal": j} for i in cu.YCbCrStandard for j in (True, False))
DEPTHS = tuple({"depth": i, "target_depth": j, "legal": k} for i, j in ((8, 10), (10, 8), (8, 6)) for k in (True, False))
OTHERS: dict[Callable, tuple[str, tuple[dict, ...]]] = {
    cu.change_color_brightness: ("RGB", (*BRIGHTNESS, {"depth": 10})), cu.saturate: ("RGB", (*SATURATION, {"depth": 10})),
    cu.desaturate: ("RGB", (*HUE_MODES, {"value": 30})),
    cu.halve_color: ("RGB", (*({"operation": i} for i in cu.BrightnessChange), {"depth": 10})),
    cu.get_color_brightness: ("RGB", (*({"method": i} for i in cu.BrightnessMethod), {"depth": 10})),
    cu.get_hue: ("RGB", RGB_DEPTHS), cu.get_complementary_color: ("RGB", RGB_DEPTHS),
    research_models.RGB_to_HCL: ("RGB", ({}, {"gamma": 30, "Y0": 50, "depth": 10})),
    research_models.HCL_to_RGB: ("HCL", ({}, {"exact": False}, {"gamma": 30, "depth": 10}, *GAMUTS)),
    research_models.RGB_to_IHLS: ("RGB", RGB_DEPTHS), research_models.IHLS_to_RGB: ("IHLS", ({}, {"depth": 10}, *GAMUTS)),
    video.XYZ_to_DCDM: ("XYZ", ({}, {"depth": 10})), video.DCDM_to_XYZ: ("RGB", ({}, {"absolute": True, "depth": 10})),
    video.RGB_to_YCbCr: ("RGB", (*CODES, *DEPTHS)), video.YCbCr_to_RGB: ("YCbCr", (*CODES, *DEPTHS, *GAMUTS))}


def make_independent_colors(space: str) -> numpy.ndarray:
    """Returns colors of the space that a name in `colorimetry` starts with: many inside and a few outside sRGB, black, \
        white, grays and, where the space has them, imaginary colors"""
    colors = numpy.concatenate([EDGES, numpy.random.default_rng(5).random((37, 3)) * 1.3 - 0.15, [(1.5, 1.4, 1.6)]])
    if space == "RGB":
        return colors
    if space == "XYZ":
        return colors * 100
    # Calculated one at a time, with black and very dark colors, and hues outside 0-360
    function = getattr(cm, f"RGB_to_{space}", cm.RGB_to_Lab)
    colors = numpy.array([function(tuple(color)) for color in colors.tolist()])
    colors[20:24] *= 0.02
    if "LCh" in space:
        colors[30:40, 2] += numpy.linspace(-700, 700, 10)
        colors[40, 1] = 1e-7
    return colors


class TestArrays(unittest.TestCase):
    """Tests for arrays of many colors"""

    def setUp(self) -> None:
        # The formulas avoid the divisions by 0 that numpy only warns about
        catcher = warnings.catch_warnings()
        catcher.__enter__()     # pylint: disable=unnecessary-dunder-call
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.simplefilter("error")

    def assert_same(self, result: numpy.ndarray, function: Callable, colors: numpy.ndarray, options: dict,
                    tolerance: float = 1e-11) -> None:
        """Checks that the result of an array has the values that the function gives for each of its colors

        On some processors, the powers of numpy differ from the ones of Python in the last digits. In two cases that
        makes larger differences, which mean nothing: in the hue and the saturation of a color that is nearly gray, and
        in a value that is nearly 0 before a curve without a linear segment encodes it.
        """
        expected = numpy.array([function(color, **options) for color in colors.reshape(-1, colors.shape[-1])])
        self.assertEqual(result.shape, colors.shape[:-1] + expected.shape[1:])
        result = result.reshape(expected.shape)
        form = options["target"].name if function is convert else function.__name__.rpartition("_to_")[2].upper()
        if form in HUE_COLUMNS:
            hues = result[:, HUE_COLUMNS[form][0]]
            self.assertTrue(((hues >= 0) & (hues < (1 if options.get("output") is HueOut.NORMALIZED else 360))).all())
            result, expected = (replace_hue(i, form, options.get("output")) for i in (result, expected))
        if result.dtype.kind != "f":
            self.assertEqual(result.tolist(), expected.tolist())
            return
        depth = options.get("target_depth") or options.get("depth") or 8
        scale = (2 ** depth) - 1 if options.get("output") is RGBOut.DIRECT else 1
        if any(isinstance(i, dict) and i.get("bt1886") for i in options.values()):
            # This curve is a power of 1 / 2.4 without a linear segment
            limit = tolerance ** (1 / 2.4) * scale
            is_black = (abs(result) < limit) & (abs(expected) < limit)
            result, expected = numpy.where(is_black, 0, result), numpy.where(is_black, 0, expected)
        numpy.testing.assert_allclose(result, expected, rtol=tolerance, atol=tolerance * scale)

    def test_every_function(self):
        """Test every function with every output format and option, for arrays of floats and of ints"""
        for function, options in FUNCTIONS.items():
            output = inspect.signature(function).return_annotation
            if "output" in inspect.signature(function).parameters:
                name = "HueTriplet" if output == cu.types.HueTriplet | numpy.ndarray else "HexOrTuple"
                options = {**options, "output": OUTPUTS[name]}
            for values in itertools.product(*options.values()):
                chosen = dict(zip(options, values))
                # The mapping is only used by Gamut.MAP, where three sizes of output are enough
                if chosen.get("gamut") is Gamut.CLIP and chosen["mapping"] is not GamutMapping.BINARY_SEARCH or \
                        chosen.get("gamut") is Gamut.MAP and chosen["output"] is not RGBOut.NORMALIZED:
                    continue
                for colors in make_colors():
                    with self.subTest(function=function.__name__, type=colors.dtype, **chosen):
                        self.assert_same(function(colors, **chosen), function, colors, chosen)

    def test_all_covered(self):
        """Test that the tests cover every function that takes arrays, and that each one passes all its arguments on"""
        covered = {function.__name__ for function in (*FUNCTIONS, *SINGLE_VALUES, *TRANSFER_FUNCTIONS, *COLORIMETRY)}
        covered |= {function.__name__ for function in (*WITH_PROFILES, *OTHERS)} - {"desaturate"}   # It calls saturate
        covered |= {"convert", *cm.difference.__all__, "interpolate_color", "interpolate_color_with_alpha",
                    "composite_colors"}
        covered |= {"apply_chromatic_adaptation", "is_in_gamut", "map_into_gamut", "get_max_chroma"}
        covered |= {"apply_LUT"}    # In test_lut.py
        found = set()
        package = Path(cu.__file__).parent
        for path in package.rglob("*.py"):
            if path.relative_to(package).parts[0].startswith("_"):
                continue
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                calls = [i for i in ast.walk(node) if isinstance(i, ast.Call) and isinstance(i.func, ast.Attribute)
                         and i.func.attr == "convert_array"]
                # get_mean_color gives one color for the whole array
                if not calls or node.name == "get_mean_color":
                    continue
                found.add(node.name)
                with self.subTest(function=node.name):
                    call, = calls
                    # get_max_chroma takes two arrays and gets their blocks as one value
                    is_pair = node.name == "get_max_chroma"
                    expected = f"partial({node.name}, h=None)" if is_pair else node.name
                    self.assertEqual(ast.unparse(call.args[0]), expected)
                    first = 0 if node.args.vararg else 2 if is_pair else len(call.args) - 1
                    arguments = [i.arg for i in (*node.args.args[first:], *node.args.kwonlyargs)]
                    expected = {i: i for i in arguments}
                    if node.args.kwarg:     # **kwargs is a keyword without a name
                        expected[None] = node.args.kwarg.arg
                    self.assertEqual({i.arg: ast.unparse(i.value) for i in call.keywords}, expected)
        self.assertEqual(found, covered)

    def test_transfer_functions(self):
        """Test every transfer function in both directions with every option, around the ends of its segments"""
        points = [numpy.nextafter(i, end) for i in BREAKPOINTS for end in (-1, 2)]
        points += [i * factor for i in BREAKPOINTS for factor in (0.9995, 1.0005)]
        values = numpy.array([*BREAKPOINTS, *points, *numpy.linspace(-0.3, 1.5, 120)])
        values = numpy.append(values, numpy.zeros(-len(values) % 3)).reshape(-1, 3)
        codes = numpy.arange(256, dtype=numpy.uint8).repeat(3).reshape(16, 16, 3)
        for function, option_sets in TRANSFER_FUNCTIONS.items():
            depths = SUPPORTED_DEPTHS.get(function.__name__, (8, 10))
            # These two have no values for some of the input
            colors = numpy.abs(values) if function is tf.DCDM else values
            for options, decode, depth in itertools.product(option_sets, (False, True), depths):
                inputs = numpy.clip(colors, 0, 1) if function is tf.RIMM and decode else colors
                options = {**options, "decode": decode, "depth": depth}
                with self.subTest(function=function.__name__, **options):
                    for output in (RGBOut.NORMALIZED, RGBOut.DIRECT):
                        chosen = {**options, "output": output}
                        self.assert_same(function(inputs, **chosen), function, inputs, chosen)
                    self.assert_same(function(codes, **options), function, codes, options)

    def test_rounded_transfer_functions(self):
        """Test the rounded outputs: a value outside the range of the depth raises an error, as hex does"""
        colors = make_colors()[0]
        for output in (RGBOut.ROUND, RGBOut.HEX, RGBOut.HEXP):
            for depth in (8, 10):
                options = {"output": output, "depth": depth}
                self.assert_same(tf.sRGB(colors, **options), tf.sRGB, colors, options)
            for value in (1.01, -0.01):
                wrong = colors.copy()
                wrong[2, 3, 1] = value
                with self.assertRaisesRegex(ValueError, r"outside the 8-bit range 0-255.*\(2, 3\)"):
                    tf.sRGB(wrong, output=output)

    def test_wrong_transfer_values(self):
        """Test that values without a result raise an error for an array, as they do for a single color"""
        for function, value, options in (
                (tf.DCDM, -0.1, {}), (tf.DCDM, -0.1, {"decode": True}), (tf.RIMM, 1.1, {"decode": True}),
                (tf.RIMM, -0.1, {"decode": True}), (tf.PQ, 2, {"decode": True}), (tf.PQ, -2, {"decode": True}),
                *((i, 1e6, {"decode": True}) for i in (
                    tf.HLG, tf.ERIMM, tf.ACEScct, tf.ACESproxy, tf.BlackmagicFilmGen5, tf.DaVinciIntermediate, tf.SLog,
                    tf.SLog2, tf.SLog3, tf.VLog, tf.FLog, tf.NLog, tf.DJI_DLog, tf.FilmLight_TLog, tf.ARRI_LogC3,
                    tf.ARRI_LogC4, tf.REDlog, tf.REDlogFilm, tf.Log3G10, tf.Log3G12, tf.Protune)),
                (tf.sRGB, 1e200, {"decode": True}), (tf.gamma_function, 1e200, {"decode": True, "gamma": 2.2})):
            with self.subTest(function=function.__name__, value=value, **options):
                colors = numpy.full((2, 4, 3), 0.5)
                colors[1, 2, 0] = value
                with self.assertRaises(ValueError):
                    function(colors[1, 2], **options)
                with self.assertRaisesRegex(ValueError, r"\(1, 2\)"):
                    function(colors, **options)
        # ACEScc has a highest linear value
        self.assertEqual(tf.ACEScc(numpy.full((2, 3), 1e6), decode=True).tolist(), [[65504.0] * 3] * 2)
        with self.assertRaises(ValueError):
            tf.Rec2020(numpy.zeros((2, 3)), depth=8)
        with self.assertRaises(TypeError):
            tf.Rec709(numpy.zeros((2, 3)), LW=100)

    def test_colorimetry(self):
        """Test every conversion of `colorimetry` with every output format, for arrays of floats and of ints"""
        for function, option_sets in COLORIMETRY.items():
            source = function.__name__.split("_to_")[0].replace("get_Luv_saturation", "Luv")
            floats = make_independent_colors(source)
            ints = numpy.round(numpy.clip(floats, 0, 1) * 255 if source == "RGB" else floats).astype(int)
            output = inspect.signature(function).parameters.get("output")
            outputs = [{}] if output is None else [{"output": i} for i in type(output.default)]
            for options, chosen in itertools.product(option_sets, outputs):
                options = {**options, **chosen}
                gamut, format_ = options.get("gamut"), chosen.get("output")
                # KEEP raises for the rounded outputs, and MAP needs no more than one output to be compared
                if gamut is Gamut.KEEP and format_ not in (RGBOut.NORMALIZED, RGBOut.DIRECT) or \
                        gamut is Gamut.MAP and format_ is not RGBOut.NORMALIZED:
                    continue
                for colors in (floats, ints):
                    if options.get("big_float") is False and colors is floats and source in ("XYZ", "Yxy"):
                        colors = colors / (100, *((100, 100) if source == "XYZ" else (1, 1)))
                    if source == "Yxy" and colors is ints:
                        # Whole numbers give few chromaticities, and y = 0 only works for black
                        colors = numpy.array([(0, 0, 0), (50, 0, 1), (20, 1, 1)])
                    with self.subTest(function=function.__name__, type=colors.dtype, **options):
                        result = function(colors.reshape(5, -1, 3) if len(colors) == 55 else colors, **options)
                        self.assert_same(result.reshape(len(colors), *result.shape[1 + (len(colors) == 55):]),
                                         function, colors, options)

    def test_profiles(self):
        """Test every conversion with CMYK and with ICC profiles, for arrays of floats and of ints"""
        CMYK = numpy.concatenate([list(itertools.product((0, 1), repeat=4)), numpy.random.default_rng(8).random((24, 4))])
        for function, (space, option_sets) in WITH_PROFILES.items():
            floats = CMYK if space == "CMYK" else make_independent_colors(space)
            if function in (cu.RGB_to_CMYK_approx, cm.convert_with_device_link):    # No colors outside 0-1
                floats = numpy.clip(floats, 0, 1)
            scale = {"CMYK": 100, "RGB": 255, "Lab": 1}[space]
            ints = numpy.round((numpy.clip(floats, 0, 1) if scale > 1 else floats) * scale).astype(int)
            output = inspect.signature(function).parameters.get("output")
            outputs = [{}] if output is None or output.default is None else [
                {"output": i} for i in type(output.default)]
            for options, chosen in itertools.product(option_sets, outputs):
                options = {**options, **chosen}
                # KEEP raises for the rounded outputs, and MAP needs no more than one output to be compared
                if "gamut" in options and options["output"] is not RGBOut.NORMALIZED:
                    continue
                for colors in (floats, ints):
                    name = {i: j if i not in ("profile", "source") else len(j) for i, j in options.items()}
                    with self.subTest(function=function.__name__, type=colors.dtype, **name):
                        self.assert_same(function(colors, **options), function, colors, options)

    def test_other_functions(self):
        """Test the changes and the brightness of colors, the research models and the video functions, with every output \
            format and for arrays of floats and of ints"""
        RGB, RGB_codes = make_colors()
        floats = {"RGB": RGB, "XYZ": RGB * 100, "IHLS": RGB[:, ::-1],
                  "HCL": research_models.RGB_to_HCL(RGB, output=HueOut.DIRECT) + (400, 20, 10),
                  "YCbCr": video.RGB_to_YCbCr(RGB, output=cu.ScaleOut.NORMALIZED) * (1, 0.99, 0.99)}
        floats["HCL"][0, :2, 1:] = 0
        ints = {i: numpy.round(j).astype(int) for i, j in floats.items()}
        ints |= {"RGB": RGB_codes, "IHLS": RGB_codes, "YCbCr": RGB_codes}
        for function, (space, option_sets) in OTHERS.items():
            outputs = type(inspect.signature(function).parameters["output"].default)
            for options, output in itertools.product(option_sets, outputs):
                options = {**options, "output": output}
                # KEEP raises for the rounded outputs, and MAP needs no more than one output to be compared
                if "gamut" in options and output is not RGBOut.NORMALIZED:
                    continue
                for colors in (floats[space], ints[space]):
                    # The highest code of 6 bits is 63
                    with self.subTest(function=function.__name__, type=colors.dtype, **options):
                        self.assert_same(function(colors, **options), function, colors, options)
        for options in ({"big_float": False}, {"absolute": True}):
            self.assert_same(video.XYZ_to_DCDM(RGB, **options), video.XYZ_to_DCDM, RGB, options)
        options = {"big_float": False, "output": RGBOut.NORMALIZED}
        self.assert_same(research_models.HCL_to_RGB(RGB, **options), research_models.HCL_to_RGB, RGB, options)
        # The codes that are exactly halves need whole numbers
        codes = numpy.array(list(itertools.product(range(0, 256, 15), repeat=3)))
        for options in ({"legal": True}, {"legal": False, "target_depth": 12}):
            self.assert_same(video.RGB_to_YCbCr(codes, **options), video.RGB_to_YCbCr, codes, options)
        codes = numpy.array([(0, 2 ** 23, 2 ** 23 - 1), (2 ** 24 - 1, 0, 1), (1, 2 ** 24 - 1, 5), (2 ** 24 - 1,) * 3])
        for legal in (True, False):
            options = {"depth": 24, "target_depth": 23, "legal": legal}
            self.assert_same(video.RGB_to_YCbCr(codes, **options), video.RGB_to_YCbCr, codes, options)
        with self.assertRaisesRegex(ValueError, "47 bits"):
            video.RGB_to_YCbCr(codes, depth=24)

    def test_hues(self):
        """Test hues of any angle and the ones around the ends of the sectors, in the functions that take a hue"""
        ends = [i + j for i in range(-420, 800, 60) for j in (-0.5, 0, 0.5)]
        degrees = numpy.array([(hue, 30, 60) for hue in (*ends, *range(-400, 800, 37))], float)
        for function in (HSL_to_RGB, HSI_to_RGB, cu.HSP_to_RGB, cu.HSV_to_HSL, research_models.IHLS_to_RGB):
            for colors in (degrees / (360, 100, 100), degrees.astype(int)):
                options = {"output": type(inspect.signature(function).parameters["output"].default).NORMALIZED}
                with self.subTest(function=function.__name__, type=colors.dtype):
                    self.assert_same(function(colors, **options), function, colors, options)
        for colors in (degrees, degrees.astype(int)):
            options = {"output": RGBOut.NORMALIZED, "gamut": Gamut.KEEP}
            result = research_models.HCL_to_RGB(colors, **options)
            self.assert_same(result, research_models.HCL_to_RGB, colors, options)

    def test_convert(self):
        """Test convert between every two color forms, with the default outputs and unrounded ones"""
        RGB = numpy.concatenate([EDGES, numpy.random.default_rng(17).random((9, 3)), [(1, 0.5, 0.2)]])
        colors = {form: convert(RGB, source=ColorSpace.SRGB, target=form, output=UNROUNDED.get(get_output_type(form)))
                  for form in FORMS.values()} | {ColorSpace.PROPHOTO: RGB}
        for source, target in itertools.product(colors, repeat=2):
            floats = colors[source]
            # Ints on the scales of each form: code values, percentages and degrees
            scale = {ColorModel.YCBCR: 1, cu.IndependentSpace.XYZ: 100, cu.IndependentSpace.YXY: (100, 1, 1)}.get(source, (
                255 if isinstance(source, ColorSpace) else 100 if isinstance(source, ColorModel) else 1))
            ints = RGB * 219 + 16 if source is ColorModel.YCBCR else floats * scale
            if source is cu.IndependentSpace.YXY:
                ints = numpy.array([(0, 0, 0), (50, 0, 1), (20, 1, 1)])
            options = {"source": source, "target": target}
            for values, chosen in ((floats, {"big_float": False, "output": UNROUNDED.get(get_output_type(target))}),
                                   (floats, {"big_float": False}), (numpy.round(ints).astype(int), {})):
                with self.subTest(source=source, target=target, type=values.dtype, **chosen):
                    self.assert_same(convert(values, **options, **chosen), convert, values, {**options, **chosen})

    def test_convert_options(self):
        """Test the options of convert with arrays"""
        LAB, XYZ, OKLCH = cu.IndependentSpace.LAB, cu.IndependentSpace.XYZ, cu.IndependentSpace.OKLCH
        RGB = make_colors()[0]
        wide = {"target": ColorSpace.REC_709, "output": RGBOut.NORMALIZED}
        for options in (
                {"source": ColorSpace.SRGB, "target": LAB, "target_white": WHITE, "adaptation": Adaptation.CAT16},
                {"source": ColorSpace.ACESCCT, "target": XYZ, "depth": 10, "observer": Observer.DEG_10},
                {"source": ColorSpace.REC_709, "target": ColorModel.YCBCR, "target_options": {"legal": False}, "target_depth": 10},
                {"source": ColorSpace.SRGB, "target": ColorModel.CMYK, "target_options": {"profile": PRESS},
                 "intent": ICCRenderingIntent.PERCEPTUAL, "black_point_compensation": False},
                {"source": ColorModel.HSI, "target": ColorModel.HSV, "gamut": Gamut.MAP, "mapping": GamutMapping.RAY_TRACE},
                {"source": ColorModel.HSP, "target": OKLCH, "color_space": ColorSpace.DISPLAY_P3, "gamut": Gamut.KEEP},
                {"source": ColorSpace.PROPHOTO, "gamut": Gamut.MAP, **wide},
                {"source": ColorSpace.PROPHOTO, "gamut": Gamut.KEEP, "target_options": {"bt1886": True}, **wide}):
            with self.subTest(**{i: j for i, j in options.items() if "options" not in i}):
                self.assert_same(convert(RGB, **options), convert, RGB, options)
        # A hue that comes back in the same space, and ints that come back as floats
        colors = numpy.array([(50, 20, -30), (40, 30, 400), (0, 0, 360)])
        for space in (OKLCH, cu.IndependentSpace.LCHAB):
            self.assert_same(convert(colors, source=space, target=space), convert, colors,
                             {"source": space, "target": space})
        self.assertEqual(convert(colors, source=OKLCH, target=OKLCH).dtype, "float64")

    def test_wrong_convert_values(self):
        """Test the errors of convert with the position of the color"""
        LAB = cu.IndependentSpace.LAB
        colors = numpy.zeros((2, 3, 3))
        colors[1, 2] = (50, 120, 90)
        options = {"source": LAB, "target": ColorModel.HSL, "gamut": Gamut.KEEP}
        with self.assertRaisesRegex(ValueError, r"^\(1\.\d+, .*which HSL can't describe.*\(1, 2\)"):
            convert(colors, **options)
        self.assertEqual(convert(colors[:1], **options).shape, (1, 3, 3))
        colors[1, 2] = (1, 90, 120)
        for target in (ColorSpace.SRGB, ColorModel.CMYK, cu.IndependentSpace.LUV):
            options = {"source": LAB, "target": target}
            self.assert_same(convert(colors, **options), convert, colors, options)
            with settings(allow_imaginary_colors=False), self.assertRaisesRegex(ValueError, r"\(1, 2\)"):
                convert(colors, **options)
        with self.assertRaises(TypeError):
            convert(colors, source=LAB, target="Lab")
        with self.assertRaises(ValueError):
            convert(colors, source=ColorModel.CMYK, target=LAB)

    def test_wrong_other_values(self):
        """Test the errors of these functions, with the position of the color"""
        for function, value, options in (
                (video.XYZ_to_DCDM, 120.0, {}), (video.XYZ_to_DCDM, -1, {"absolute": True}), (video.DCDM_to_XYZ, 1.5, {}),
                (video.YCbCr_to_RGB, 0.6, {}), (video.YCbCr_to_RGB, 300, {}), (cu.saturate, -0.5, {}),
                (research_models.RGB_to_HCL, 1.0, {"gamma": 800, "Y0": 1}),
                (research_models.HCL_to_RGB, 100.0, {"gamma": 1e5, "Y0": 1})):
            with self.subTest(function=function.__name__, value=value):
                colors = numpy.zeros((2, 3, 3), type(value))
                colors[1, 2] = (value if function is research_models.RGB_to_HCL else 0, value, value)
                with self.assertRaises(ValueError):
                    function(tuple(colors[1, 2].tolist()), **options)
                with self.assertRaisesRegex(ValueError, r"\(1, 2\)"):
                    function(colors, **options)

    def test_two_colors(self):
        """Test the functions of two colors with two arrays and with an array and a single color in every form"""
        RGB, RGB_codes = make_colors()
        alpha = numpy.reshape(numpy.linspace(0, 1, 60), (6, 10, 1))
        alpha[1, :5] = 0
        RGBA, RGBA_codes = numpy.dstack([RGB, alpha]), numpy.dstack([RGB_codes, numpy.round(alpha * 255).astype(int)])
        LAB, OKLAB = cm.RGB_to_Lab(RGB), cm.RGB_to_Oklab(RGB)
        singles = ("c08040", "#FF0000", (10, 20, 30), (0.5, 0.25, 1.0), numpy.array([10, 20, 30]), [0.0, 0.0, 0.0])
        mixes = tuple({"space": i, "factor": j, "output": RGBOut.NORMALIZED} for i in cu.MixSpace for j in (0.5, 0.2))
        mixes += tuple({"space": i, "hue_method": j, "gamut": Gamut.KEEP, "output": RGBOut.NORMALIZED}
                       for i in (cu.MixSpace.LCHAB, cu.MixSpace.OKLCH) for j in cu.HueInterpolation)
        mixes += tuple({"space": cu.MixSpace.OKLCH, "gamut": Gamut.MAP, "mapping": i, "output": RGBOut.NORMALIZED}
                       for i in GamutMapping)
        with_alpha = (*singles, (0.5, 0.25, 1.0, 0.0), (10, 20, 30, 51), "c0804080")
        rounded = tuple({"output": i, "depth": 8} for i in RGBOut)
        for function, colors, others, option_sets in (
                (cm.get_DeltaE2000, (LAB, LAB.round().astype(int)), ((50, 10, -10), (0.0, 0.0, 0.0)),
                 ({}, {"kL": 2, "kC": 0.5, "kH": 3})),
                (cm.get_DeltaE1994, (LAB, LAB.round().astype(int)), ((50, 10, -10), (0.0, 0.0, 0.0)),
                 ({}, {"kL": 2, "kC": 0.5, "kH": 3})),
                (cm.get_DeltaE_CMC, (LAB, LAB.round().astype(int)), ((50, 10, -10), (0.0, 0.0, 0.0)),
                 tuple({"weights": i} for i in cu.CMCWeights)),
                (cm.get_DeltaE1976, (LAB, LAB.round().astype(int)), ((50, 10, -10), (0.0, 0.0, 0.0)), ({},)),
                (cm.get_DeltaE_OK, (OKLAB,), ((0.5, 0.1, -0.1), (1, 0, 0)), ({},)),
                (cu.interpolate_color, (RGB, RGB_codes), singles, (*mixes, *rounded)),
                (cu.composite_colors, (RGB, RGB_codes, RGBA, RGBA_codes), with_alpha, rounded),
                (cu.interpolate_color_with_alpha, (RGB, RGB_codes, RGBA, RGBA_codes), with_alpha,
                 (*rounded, {"factor": 0.2, "output": RGBOut.DIRECT}))):
            for options in option_sets:
                pairs = [(i, j[::-1]) for i, j in itertools.product(colors, colors)]
                pairs += [pair for i, j in itertools.product(colors, others) for pair in ((i, j), (j, i))]
                for first, second in pairs:
                    with self.subTest(function=function.__name__, **options):
                        result = function(first, second, **options)
                        expected = []
                        for index in numpy.ndindex(6, 10):
                            pair = [i[index] if isinstance(i, numpy.ndarray) and i.ndim > 1 else i for i in (first, second)]
                            expected.append(function(*pair, **options))
                        self.assertEqual(result.shape, (6, 10) + numpy.shape(expected[0]))
                        result = result.reshape(-1, *result.shape[2:])
                        if result.dtype.kind == "f":
                            numpy.testing.assert_allclose(result, expected, rtol=1e-11, atol=1e-12)
                        else:
                            self.assertEqual(result.tolist(), numpy.array(expected).tolist())

    def test_pairs_of_arrays(self):
        """Test the errors, the types and the blocks of functions that take two arrays"""
        RGB, codes = make_colors()
        expected = cu.interpolate_color(RGB, codes)
        for size, threads in itertools.product((1, 7, 60), (1, 3)):
            with mock.patch.object(arrays, "BLOCK_SIZE", size), settings(threads=threads):
                self.assertEqual(cu.interpolate_color(RGB, codes).tolist(), expected.tolist())
        self.assertEqual(cu.interpolate_color(codes[0, 0], codes[0, 1]),
                         cu.interpolate_color(tuple(codes[0, 0].tolist()), tuple(codes[0, 1].tolist())))
        with self.assertRaisesRegex(ValueError, "the same shape"):
            cu.interpolate_color(RGB, RGB[:, :5])
        for wrong in ("xyz", (0.5, 0.5), (300, 0, 0)):
            with self.assertRaises(ValueError):
                cu.composite_colors(codes, wrong)
        single = RGB.astype("float32")
        for pair, type_ in (((single, single), "float32"), ((single, "ff0000"), "float32"), ((single, RGB), "float64"),
                            ((single, codes), "float64")):
            self.assertEqual(cu.interpolate_color(*pair, output=RGBOut.NORMALIZED).dtype, type_)
        self.assertEqual(cu.composite_colors(codes, "ff0000", output=RGBOut.ROUND).dtype, "uint8")
        other = RGB.copy()
        RGB[1, 2, 0] = other[3, 4, 1] = numpy.nan
        with self.assertRaisesRegex(ValueError, r"NaN.*\(1, 2\)"):
            cu.interpolate_color(RGB, codes)
        with settings(allow_nan=True):
            result = cu.interpolate_color(RGB, other, output=RGBOut.NORMALIZED)
        self.assertEqual(numpy.argwhere(numpy.isnan(result[..., 0])).tolist(), [[1, 2], [3, 4]])
        RGB[1, 2, 0], RGB[5, 6] = 0, (0, 0, 2)
        with self.assertRaisesRegex(ValueError, r"B = 2.0 is outside 0-1!.*\(5, 6\)"):
            cu.interpolate_color("000000", RGB)

    def test_mean_color(self):
        """Test get_mean_color: one color for all colors of an array, which count as much as separate ones"""
        for colors in make_colors():
            separate = [tuple(color) for color in colors.reshape(-1, 3).tolist()]
            for space, more in itertools.product(cu.MixSpace, ((), ("ff8000", (1.0, 0.0, 0.0)))):
                options = {"space": space, "output": RGBOut.NORMALIZED}
                with self.subTest(type=colors.dtype, more=more, space=space):
                    expected = cu.get_mean_color(*separate, *more, **options)
                    result = cu.get_mean_color(colors, *more, **options)
                    self.assertIsInstance(result[0], float)
                    numpy.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
                    numpy.testing.assert_allclose(cu.get_mean_color(colors[:2], *more, colors[2:], **options), expected,
                                                  rtol=1e-12, atol=1e-12)
            self.assertEqual(cu.get_mean_color(colors), cu.get_mean_color(*separate))
        # The values of a float32 array aren't rounded again on the way
        single = numpy.full((1, 2, 3), 0.1, "float32")
        self.assertEqual(cu.get_mean_color(single, output=RGBOut.NORMALIZED)[0], cu.get_mean_color(
            tuple(single[0, 0].tolist()), output=RGBOut.NORMALIZED)[0])
        for wrong in (numpy.zeros((0, 3)), numpy.full((2, 3), 1.5), numpy.full((2, 3), numpy.nan), numpy.zeros((2, 4))):
            with self.assertRaises(ValueError):
                cu.get_mean_color(wrong)

    def test_printable_colors(self):
        """Test is_printable with colors for which the last steps of the search and its details decide"""
        colors = numpy.array([(122, 101, 2), (103, 18, 43), (166, 18, 133), (121, 84, 13), (96, 15, 53), (120, 141, 11),
                              (50, 151, 221), (49, 158, 224), (200, 219, 51), (234, 40, 26), (238, 50, 21), (53, 199, 247)])
        result = cm.is_printable(colors)
        self.assert_same(result, cm.is_printable, colors, {})
        self.assertEqual((result.any(), result.all()), (True, False))

    def test_wrong_profile_values(self):
        """Test the errors for inks and colors that can't be converted, with their position"""
        for function in (cu.CMYK_to_RGB, cu.CMYK_to_RGB_approx, cm.CMYK_to_Lab):
            for value, type_ in ((1.01, float), (-0.01, float), (101, int), (-1, int)):
                CMYK = numpy.zeros((2, 3, 4), type_)
                CMYK[1, 2, 3] = value
                with self.subTest(function=function.__name__, value=value), \
                        self.assertRaisesRegex(ValueError, r"CMYK values must be in range.*\(1, 2\)"):
                    function(CMYK)
            with self.assertRaises(ValueError):
                function(numpy.zeros((2, 3)))
        colors = numpy.full((2, 3, 3), 0.25)
        colors[1, 2] = (-2, 0, 0)
        for function, options in ((cu.RGB_to_CMYK, {}), (cm.simulate_print, {}), (cm.is_printable, {}),
                                  (cm.convert_with_profiles, {"source": ColorSpace.SRGB, "target": PRESS}),
                                  (cm.Lab_to_CMYK, {})):
            with self.subTest(function=function.__name__):
                function(colors, **options)
                with settings(allow_imaginary_colors=False), self.assertRaisesRegex(ValueError, r"\(1, 2\)"):
                    function(colors, **options)
        colors[0, 1, 1] = numpy.nan
        with settings(allow_nan=True):
            result = cu.RGB_to_CMYK(colors, output=cu.ScaleOut.NORMALIZED)
        self.assertEqual(numpy.argwhere(numpy.isnan(result[..., 0])).tolist(), [[0, 1]])

    def test_adaptation(self):
        """Test apply_chromatic_adaptation, which takes the colors as its first of several arguments"""
        colors = make_independent_colors("XYZ")
        for source, target in ((Illuminant.D65, Illuminant.D50), (WHITE, Illuminant.A), (WHITE, WHITE)):
            for values in (colors, colors.astype(int)):
                options = {"white_src": source, "white_dst": target, "adaptation": Adaptation.CAT02}
                result = cm.apply_chromatic_adaptation(values, **options)
                self.assertEqual(result.dtype, "float64")
                self.assert_same(result, cm.apply_chromatic_adaptation, values, options)

    def test_gamut_mapping(self):
        """Test the three algorithms of the gamut mapping with colors far outside, at the edge of and inside the gamut, \
            in color spaces with different cubes"""
        colors = numpy.random.default_rng(11).random((300, 3)) * 2.5 - 0.75
        # Above white, below black, rays along an axis, and just inside and outside the tolerance of the edge
        edges = ((1.5, 1.5, 1.5), (3, 2, -0.1), (-0.1, -0.1, -0.1), (-0.5, 0.1, -0.5), (2, 0.5, 0.5), (0.5, 0.5, -1),
                 (1 + 5e-13, 0.5, 0), (1 + 2e-12, 0.5, 0), (1, 1, 1 + 2e-12), (0, -5e-13, 0), (0, -2e-12, 0.5), (1, 0, 0))
        colors = numpy.reshape(numpy.concatenate([colors, edges]), (3, 104, 3))
        for space, options in ((ColorSpace.SRGB, {}), (ColorSpace.SRGB_LINEAR, {}), (ColorSpace.SCRGB, {}),
                               (ColorSpace.PROPHOTO, {}), (ColorSpace.ACESCCT, {"depth": 10}),
                               (ColorSpace.REC_709, {"options": {"bt1886": True}})):
            for mapping in GamutMapping:
                if space is ColorSpace.PROPHOTO and mapping is GamutMapping.EDGE_SEEKER:
                    # Every array raises, also one without a color to map
                    with self.assertRaisesRegex(ValueError, "can't map into PROPHOTO"):
                        cm.map_into_gamut(numpy.full((2, 3), 0.5), color_space=space, mapping=mapping)
                    continue
                with self.subTest(space=space, mapping=mapping):
                    chosen = {"color_space": space, "mapping": mapping, "output": RGBOut.NORMALIZED, **options}
                    result = cm.map_into_gamut(colors, **chosen)
                    # At the edge, the steps of the algorithms enlarge a difference in the last digits
                    self.assert_same(result, cm.map_into_gamut, colors, chosen, tolerance=1e-9)
                    self.assertTrue(((result >= 0) & (result <= 1)).all())
        for output in RGBOut:
            self.assert_same(cm.map_into_gamut(colors[:, :20], output=output), cm.map_into_gamut, colors[:, :20],
                             {"output": output})
        with self.assertRaises(TypeError):
            cm.map_into_gamut(numpy.zeros((2, 3), int))
        # The sum of the matrix product is above the largest float
        colors[2, 5] = 1.7e308
        for mapping in GamutMapping:
            with self.assertRaisesRegex(ValueError, r"too large.*\(2, 5\)"):
                cm.map_into_gamut(colors, color_space=ColorSpace.SRGB_LINEAR, mapping=mapping)

        # The hue models give encoded values, and the ones inside the gamut stay exact
        HSI = cu.RGB_to_HSI(make_colors()[0], output=HueOut.NORMALIZED) * (1, 0.5, 0.5)
        kept, mapped = (HSI_to_RGB(HSI, gamut=i, output=RGBOut.NORMALIZED) for i in (Gamut.KEEP, Gamut.MAP))
        self.assertTrue(((kept >= 0) & (kept <= 1)).all())
        self.assertEqual(mapped.tolist(), kept.tolist())

    def test_edge_seeker_table(self):
        """Test find_max_chroma with hues exactly at the cusps of the table and lightnesses at and outside its ends"""
        space = gamut_kernels.get_RGB_gamut(ColorSpace.SRGB, Adaptation.BRADFORD, (), settings.matrix_source)
        lut, white = space.edge_seeker_lut, space.white_lightness
        cusps = [(cusp[0], hue) for cusp, hue in zip(*lut)][::100]
        pairs = [*cusps, *((i, j) for i in (-0.1, 0.0, 0.3, 0.7, white, 1.2) for j in (0.0, 360.0, -90.0, 29.2, 400.0))]
        L, hues = numpy.array(pairs).T
        result = gamut_kernels.find_max_chroma(lut, L, hues, white)
        expected = [gamut_kernels.find_max_chroma(lut, *pair, white) for pair in pairs]
        numpy.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

    def test_rays(self):
        """Test intersect_rays_with_cube with rays along the axes, and ones that miss the cube or are too short"""
        points = ((0.5, 0.5, 0.5), (0.5, 0.5, 2), (2, 0.5, 0.5), (-1, 0.5, 0.2), (0.5, 1.5, 0.5), (0.5, 1.5, 2), (1, 1, 1),
                  (0, 0, 0), (0.5, 0.5, 0.5 + 1e-13), (0, 0.5, 0), (1.5, 1.5, 0.5), (2, 3, 4), (0.2, -0.1, 0.5), (0.5, -1, 2))
        pairs = list(itertools.product(points, points))
        start, end = numpy.array(pairs, float).transpose(1, 2, 0)
        result, is_hit = gamut_kernels.intersect_rays_with_cube(start, end, 0.0, 1.0)
        for pair, intersection, hit in zip(pairs, numpy.transpose(result).tolist(), is_hit.tolist()):
            with self.subTest(pair=pair):
                expected = gamut_kernels.intersect_ray_with_cube(*pair, 0.0, 1.0)
                self.assertEqual(hit, expected is not None)
                self.assertEqual(tuple(intersection), pair[0] if expected is None else expected)

    def test_is_in_gamut(self):
        """Test is_in_gamut, which gives one bool for each color"""
        colors = make_independent_colors("XYZ")
        for options in (*FROM_RGB, *ONE_WHITE, {"color_space": ColorSpace.SCRGB}):
            options = {i: j for i, j in options.items() if i != "depth"}
            for values, chosen in ((colors, options), (colors.astype(int), options),
                                   (colors / 100, {**options, "big_float": False})):
                with self.subTest(type=values.dtype, **chosen):
                    result = cm.is_in_gamut(numpy.reshape(values, (5, 11, 3)), **chosen)
                    self.assertEqual((result.dtype, result.shape), (bool, (5, 11)))
                    expected = [cm.is_in_gamut(tuple(color), **chosen) for color in values.tolist()]
                    self.assertEqual(result.ravel().tolist(), expected)
        # The tolerance at both ends of the range
        linear = {"color_space": ColorSpace.SRGB_LINEAR}
        for colors in ([(1, 1, 1 + i) for i in (0, 5e-13, 2e-12)], [(0, 0, -i) for i in (0, 5e-13, 2e-12)]):
            XYZ = cm.RGB_to_XYZ(numpy.array(colors), output=cu.ScaleOut.NORMALIZED, **linear)
            self.assertEqual(cm.is_in_gamut(XYZ, big_float=False, **linear).tolist(), [True, True, False])

    def test_max_chroma(self):
        """Test get_max_chroma with two arrays, with an array and a number, and with shapes that are broadcast"""
        random = numpy.random.default_rng(13)
        # The first hue has chromas outside the gamut below its largest one
        L = numpy.array([0.407, 0.0, 1.0, -0.1, 1.5, *random.random(55)]).reshape(3, 20)
        H = numpy.array([264.0708, 30, 30, 30, 30, *random.random(55) * 1000 - 500]).reshape(3, 20)
        for options in ({}, {"color_space": ColorSpace.PROPHOTO, "adaptation": Adaptation.CAT16},
                        {"color_space": ColorSpace.ARRI_WIDE_GAMUT_3, "options": {"EI": 400}}):
            with self.subTest(**options):
                expected = [cm.get_max_chroma(i, j, **options) for i, j in zip(L.ravel().tolist(), H.ravel().tolist())]
                result = cm.get_max_chroma(L, H, **options)
                self.assertEqual(result.shape, L.shape)
                numpy.testing.assert_allclose(result.ravel(), expected, rtol=1e-12, atol=1e-12)
        for lightness, hue in ((L, 40), (0.6, H), (L[:, :1], H[0])):
            result = cm.get_max_chroma(lightness, hue)
            pairs = numpy.broadcast_arrays(lightness, hue)
            self.assertEqual(result.tolist(), cm.get_max_chroma(*pairs).tolist())
            self.assertEqual(result.shape, (3, 20))
        self.assertEqual(cm.get_max_chroma(L.astype("float32"), 40.5).dtype, "float32")
        numpy.testing.assert_allclose(cm.get_max_chroma(numpy.array([0, 1]), 40), 0, atol=1e-12)
        self.assertEqual(cm.get_max_chroma(numpy.empty(0), 40).shape, (0,))
        H[1, 2] = numpy.inf
        with self.assertRaisesRegex(ValueError, r"infinite.*\(1, 2\)"):
            cm.get_max_chroma(L, H)
        with self.assertRaises(ValueError):
            cm.get_max_chroma(L, H[:, :3])
        with self.assertRaises(TypeError):
            cm.get_max_chroma(L, "30")

    def test_wrong_colorimetry_values(self):
        """Test the errors for colors that can't be converted, in an array and alone"""
        for function, wrong, options in (
                # v' = v* / (13 * L*) + the v' of the white, which is exactly 0.5 for this one
                (cm.Luv_to_XYZ, (1, 0, -6.5), {"luv_white": (1.5, 1, 0.5)}), (cm.XYZ_to_Yxy, (50, -100, 50), {}),
                (cm.Yxy_to_XYZ, (50, 0.3, 0), {}), (cm.Yxy_to_RGB, (50, 0.3, 0), {}),
                (cm.LChab_to_Lab, (50, -1, 0), {}), (cm.LChuv_to_RGB, (50, -1, 0), {}), (cm.OkLCh_to_Oklab, (1, -1, 0), {}),
                (cm.Lab_to_RGB, (50, 120, 0), {"gamut": Gamut.KEEP})):
            with self.subTest(function=function.__name__):
                colors = numpy.full((2, 3, 3), 0.5)
                colors[..., 0] = 0.0 if function is cm.Yxy_to_XYZ else 0.5
                colors[1, 2] = wrong
                with self.assertRaises(ValueError):
                    function(tuple(colors[1, 2].tolist()), **options)
                with self.assertRaisesRegex(ValueError, r"\(1, 2\)"):
                    function(colors, **options)

    def test_imaginary_colors(self):
        """Test settings.allow_imaginary_colors=False, which refuses the same colors in an array as alone"""
        with settings(allow_imaginary_colors=False):
            for function, wrong in (
                    (cm.XYZ_to_Lab, (20, -1, 20)), (cm.Lab_to_XYZ, (-1, 0, 0)), (cm.Lab_to_RGB, (1, 90, 120)),
                    (cm.LChab_to_Lab, (-1, 0, 0)), (cm.Luv_to_RGB, (-1, 0, 0)), (cm.LChuv_to_Luv, (-1, 0, 0)),
                    (cm.get_Luv_saturation, (-1, 0, 0)), (cm.Yxy_to_XYZ, (50, 0.6, 0.6)), (cm.Yxy_to_XYZ, (50, -0.1, 0.5)),
                    (cm.Yxy_to_XYZ, (50, 0.5, -0.1)), (cm.Yxy_to_XYZ, (50, 1.1, -0.2)), (cm.Yxy_to_XYZ, (50, -0.2, 1.1)),
                    (cm.Yxy_to_XYZ, (-5, 0.3, 0.3)), (cm.Oklab_to_RGB, (-0.1, 0, 0)), (cm.OkLCh_to_RGB, (0.2, 0.5, 30)),
                    (cm.RGB_to_Lab, (-2, 0, 0)), (cm.RGB_to_Oklab, (-2, 0, 0)), (cm.RGB_to_Yxy, (-2, 0, 0))):
                with self.subTest(function=function.__name__, wrong=wrong):
                    # A gray in every space
                    is_lightness_first = not function.__name__.startswith(("RGB", "XYZ", "Yxy"))
                    colors = numpy.tile([0.25, 0.0, 0.0] if is_lightness_first else [0.25] * 3, (2, 3, 1))
                    self.assert_same(function(colors), function, colors, {})
                    colors[1, 2] = wrong
                    with self.assertRaises(ValueError):
                        function(tuple(colors[1, 2].tolist()))
                    with self.assertRaisesRegex(ValueError, r"\(1, 2\)"):
                        function(colors)

    def test_too_large(self):
        """Test that values that are too large for the calculation raise an error, in the rounded outputs too"""
        colors = numpy.full((2, 3, 3), 0.5)
        colors[1, 2, 0] = 1e200
        for function, options in (
                (cm.Lab_to_XYZ, {}), (cm.Lab_to_RGB, {"gamut": Gamut.KEEP, "output": RGBOut.DIRECT}),
                (cm.Oklab_to_XYZ, {}), (cm.XYZ_to_Lab, {"output": cu.LStarOut.ROUND}),
                (cm.Lab_to_LChab, {"output": cu.LStarOut.ROUND})):
            with self.subTest(function=function.__name__), self.assertRaisesRegex(ValueError, r"too large.*\(1, 2\)"):
                function(colors, **options)

    def test_keep_gamut(self):
        """Test Gamut.KEEP: values outside 0-1 in the float outputs, and an error for the rounded ones"""
        HSI = numpy.array([[[0.1, 0.5, 0.2], [0.0, 1.0, 0.9]], [[0.3, 0.2, 0.3], [0.6, 1.0, 0.95]]])
        for output in (RGBOut.NORMALIZED, RGBOut.DIRECT):
            options = {"gamut": Gamut.KEEP, "output": output}
            self.assert_same(HSI_to_RGB(HSI, **options), HSI_to_RGB, HSI, options)
        for output in (RGBOut.ROUND, RGBOut.HEX, RGBOut.HEXP):
            with self.assertRaisesRegex(ValueError, r"outside the RGB range.*position .* is \(0, 1\)"):
                HSI_to_RGB(HSI, gamut=Gamut.KEEP, output=output)
            options = {"gamut": Gamut.KEEP, "output": output}
            self.assert_same(HSI_to_RGB(HSI[:, :1], **options), HSI_to_RGB, HSI[:, :1], options)
        # A value that rounds to a code inside the range is clipped, and a half rounds up
        for value, is_inside in ((255.49, True), (255.5, False), (-0.49, True), (-0.51, False)):
            linear = numpy.full((2, 3), 0.5)
            linear[1, 2] = value / 255
            options = {"source": ColorSpace.SRGB_LINEAR, "target": ColorSpace.SRGB_LINEAR, "gamut": Gamut.KEEP}
            with self.subTest(value=value):
                if is_inside:
                    self.assert_same(cm.RGB_to_RGB(linear, **options), cm.RGB_to_RGB, linear, options)
                else:
                    for color in (linear, tuple(linear[1].tolist())):
                        with self.assertRaises(ValueError):
                            cm.RGB_to_RGB(color, **options)

    def test_types(self):
        """Test the types of the results"""
        floats, ints = make_colors()
        for depth, expected in ((8, "uint8"), (10, "uint16"), (16, "uint16"), (24, "uint32"), (40, "uint64")):
            self.assertEqual(HSL_to_RGB(floats, depth=depth).dtype, expected)
        self.assertEqual(RGB_to_HSL(ints).dtype, "int64")
        for output in (HueOut.NORMALIZED, HueOut.HALF_NORMALIZED, HueOut.DIRECT):
            self.assertEqual(RGB_to_HSL(ints, output=output).dtype, "float64")
            for type_, expected in (("float16", "float64"), ("float32", "float32"), (">f8", "float64")):
                self.assertEqual(RGB_to_HSL(floats.astype(type_), output=output).dtype, expected)
        # float32 colors are calculated in float64, and only the results are rounded to float32
        single = floats.astype("float32")
        exact = RGB_to_HSL(single.astype("float64"), output=HueOut.DIRECT)
        self.assertEqual(RGB_to_HSL(single, output=HueOut.DIRECT).tolist(), exact.astype("float32").tolist())

    def test_shapes(self):
        """Test arrays of any number of dimensions, empty ones and views, and that a 1-D array is a single color"""
        colors = make_colors()[1]
        expected = RGB_to_HSL(colors)
        self.assertEqual(RGB_to_HSL(colors.reshape(2, 3, 5, 2, 3)).tolist(), expected.reshape(2, 3, 5, 2, 3).tolist())
        self.assertEqual(RGB_to_HSL(colors[::-2, ::3]).tolist(), expected[::-2, ::3].tolist())
        self.assertEqual(RGB_to_HSL(numpy.dstack([colors, colors])[..., :3]).tolist(), expected.tolist())
        self.assertEqual(RGB_to_HSL(colors[0, 3]), (0, 100, 20))
        self.assertIsInstance(RGB_to_HSL(colors[0, 3])[0], int)
        for shape in ((0, 3), (4, 0, 3)):
            self.assertEqual(RGB_to_HSL(numpy.empty(shape)).shape, shape)
            self.assertEqual(RGB_to_Hex(numpy.empty(shape)).shape, shape[:-1])
            self.assertEqual(HSI_to_RGB(numpy.empty(shape), gamut=Gamut.MAP).shape, shape)
        # The input stays as it is
        self.assertEqual(colors.tolist(), make_colors()[1].tolist())

    def test_blocks(self):
        """Test that blocks and threads don't change the results, and that the threads use the settings of the call"""
        colors = make_colors()[0]
        for function, options in ((RGB_to_HSL, {"output": HueOut.DIRECT}), (RGB_to_Hex, {}), (HSI_to_RGB, {})):
            expected = function(colors, **options).tolist()
            for size, threads in itertools.product((1, 7, 59, 60, 61), (1, 3)):
                with (self.subTest(function=function.__name__, size=size, threads=threads),
                      mock.patch.object(arrays, "BLOCK_SIZE", size), settings(threads=threads)):
                    self.assertEqual(function(colors, **options).tolist(), expected)

        colors[4, 2, 1] = numpy.nan
        with mock.patch.object(arrays, "BLOCK_SIZE", 7), settings(threads=3, allow_nan=True):
            result = RGB_to_HSL(colors, output=HueOut.DIRECT)
        self.assertEqual(numpy.argwhere(numpy.isnan(result)).tolist(), [[4, 2, 0], [4, 2, 1], [4, 2, 2]])

    def test_wrong_values(self):
        """Test that a wrong value raises an error with the position of the first color that has one"""
        for threads in (1, 3):
            for value, message in ((1.5, "G = 1.5 is outside 0-1!"), (numpy.nan, "NaN"), (numpy.inf, "infinite")):
                colors = make_colors()[0]
                colors[3, 4, 1] = colors[5, 0, 0] = value
                with (self.subTest(value=value, threads=threads), mock.patch.object(arrays, "BLOCK_SIZE", 7),
                      settings(threads=threads), self.assertRaisesRegex(ValueError, rf"{message}.*\(3, 4\)")):
                    RGB_to_HSL(colors)
        with self.assertRaisesRegex(ValueError, r"R = 256 is outside 0-255!.*\(1,\)"):
            RGB_to_HSL(numpy.array([[0, 255, 0], [256, 0, 0], [0, 300, 0]]))
        with self.assertRaisesRegex(ValueError, r"S = 101 is outside 0-100!.*\(0,\)"):
            HSL_to_RGB(numpy.array([[0, 101, 0], [0, 0, 101]]))
        with self.assertRaisesRegex(ValueError, r"W = 1.1 is outside 0-1!.*\(1,\)"):
            HSL_to_RGB(numpy.array([[0, 1, 1], [0, 0, 1.1]]))

    def test_wrong_arrays(self):
        """Test the errors for arrays that don't hold colors"""
        for error, colors in ((ValueError, numpy.zeros((5, 4))), (ValueError, numpy.zeros((5, 1))),
                              (ValueError, numpy.zeros((5, 0))), (TypeError, numpy.zeros((5, 3), bool)),
                              (TypeError, numpy.zeros((5, 3), complex)), (TypeError, numpy.full((5, 3), "ff0000")),
                              (TypeError, numpy.zeros((5, 3), object))):
            with self.subTest(shape=colors.shape, type=colors.dtype), self.assertRaises(error):
                RGB_to_HSL(colors)
        with self.assertRaises(ValueError):
            RGB_to_HSL(numpy.zeros((5, 3), int), depth=54)
        with self.assertRaises(ValueError):
            HSL_to_RGB(numpy.zeros((5, 3)), depth=54)
        for options in ({"depth": 0}, {"output": "ROUND"}):
            with self.assertRaises((TypeError, ValueError)):
                RGB_to_HSL(numpy.zeros((5, 3)), **options)
        # Arrays as separate values, and a function that takes only single colors
        for call in (lambda: RGB_to_HSL(*numpy.zeros((3, 5))), lambda: RGB_to_HSL(numpy.zeros((5, 3)), 1),
                     lambda: cu.make_triadic_scheme(numpy.zeros((5, 3))),
                     lambda: cu.Color(numpy.zeros((5, 3)), space=ColorSpace.SRGB)):
            with self.assertRaises((TypeError, ValueError)):
                call()

    def test_nan(self):
        """Test settings.allow_nan: a color with a NaN gets only NaN, and the others their usual values"""
        colors = make_colors()[0]
        expected = HSL_to_RGB(colors, output=RGBOut.NORMALIZED)
        colors[2, 5, 0] = colors[0, 1, 2] = numpy.nan
        expected[2, 5] = expected[0, 1] = numpy.nan
        with settings(allow_nan=True):
            numpy.testing.assert_array_equal(HSL_to_RGB(colors, output=RGBOut.NORMALIZED), expected)
            for output in (RGBOut.ROUND, RGBOut.HEX):
                with self.assertRaisesRegex(ValueError, r"NaN needs an output of floats!.*\(0, 1\)"):
                    HSL_to_RGB(colors, output=output)
            with self.assertRaisesRegex(ValueError, "infinite"):
                HSL_to_RGB(numpy.where(numpy.isnan(colors), numpy.inf, colors))
            # A single color can't hold NaN
            with self.assertRaises(ValueError):
                HSL_to_RGB(float("nan"), 0.5, 0.5)

    def test_hex(self):
        """Test arrays of hex colors, in every form that a single one can have"""
        for depth in (4, 8, 10, 16, 53):
            codes = numpy.random.default_rng(depth).integers(0, 2 ** depth, (4, 5, 3))
            for pound in (True, False):
                hexes = RGB_to_Hex(codes, depth=depth, pound=pound)
                self.assertEqual(hexes[1, 2], RGB_to_Hex(codes[1, 2], depth=depth, pound=pound))
                self.assertEqual(Hex_to_RGB(hexes, depth=depth).tolist(), codes.tolist())
                self.assertEqual(Hex_to_RGB(hexes[0], depth=depth).tolist(), codes[0].tolist())
        mixed = numpy.array(["#Ff8000", " 00ff7F ", "# 010203", "abcdef#"])
        for output in RGBOut:
            expected = [Hex_to_RGB(str(color), output=output) for color in mixed]
            self.assertEqual(Hex_to_RGB(mixed, output=output).tolist(), numpy.array(expected).tolist())
        self.assertEqual(Hex_to_RGB(numpy.empty((0, 2), "U6")).shape, (0, 2, 3))
        for wrong in ("ff80", "ff80000", "gg0000", "+10000", "1_0000", "\u0661\u0661\u0661\u0661\u0661\u0661"):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, r"\(1,\)"):
                Hex_to_RGB(numpy.array(["ff0000", wrong, "00ff00"]))
        for wrong in (numpy.zeros(3), numpy.array([b"ff0000"])):
            with self.assertRaises(TypeError):
                Hex_to_RGB(wrong)

    def test_bit_depths(self):
        """Test that ints of more than 32 bits stay exact, and the largest depths"""
        codes = numpy.array([[0, 1, 2 ** 44 - 1], [2 ** 43, 12345678901, 2 ** 44 - 2]])
        for target in (1, 8, 16):
            options = {"base_depth": 44, "target_depth": target}
            self.assert_same(convert_bit_depth(codes, **options), convert_bit_depth, codes, options)
            options = {"base_depth": target, "target_depth": 44}
            small = codes % 2 ** target
            self.assert_same(convert_bit_depth(small, **options), convert_bit_depth, small, options)
        with self.assertRaisesRegex(ValueError, "60 bits"):
            convert_bit_depth(codes, base_depth=44, target_depth=17)

    def test_ranges(self):
        """Test convert_range with arrays of numbers, whose shape has no axis for the values of a color"""
        for values in (numpy.arange(12).reshape(3, 4), numpy.linspace(-5, 5, 7), numpy.array([[1.5]])):
            result = convert_range(values, (0, 100), (1, -3))
            expected = [convert_range(value, (0, 100), (1, -3)) for value in values.ravel().tolist()]
            self.assertEqual(result.shape, values.shape)
            numpy.testing.assert_allclose(result.ravel(), expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(convert_range(numpy.array(50), (0, 100), (0, 1)), 0.5)
        with self.assertRaises(ValueError):
            convert_range(numpy.arange(3), (1, 1), (0, 1))


if __name__ == "__main__":
    unittest.main()
