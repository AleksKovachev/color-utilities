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
from color_utilities import (ColorSpace, Gamut, GamutMapping, Hex_to_RGB, HSI_to_RGB, HSL_to_RGB, HueOut, Negatives,
                             RGB_to_Hex, RGB_to_HSL, RGBOut, convert_bit_depth, convert_range, settings)
from color_utilities import transfer_functions as tf
from color_utilities._internal import arrays
from color_utilities._kernels.transfer_functions.checks import SUPPORTED_DEPTHS
from color_utilities.colorimetry import RGB_to_Lab

# Colors at the edges of the formulas: black, white, grays, the corners between the regions of the hue, and two and
# three equal values. The random ones come after them.
EDGES = ((0, 0, 0), (1, 1, 1), (0.5, 0.5, 0.5), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 1),
         (0.2, 0.2, 0.7), (0.7, 0.2, 0.2), (0.3, 0.9, 0.3), (1, 1, 0.999999), (0.5, 1, 1), (0.25, 1, 0.5), (1e-9, 0, 0))
OUTPUTS = {"HexOrTuple": tuple(RGBOut), "HueTriplet": tuple(HueOut)}
RGB_OPTIONS = {"depth": (8, 10)}
GAMUT_OPTIONS = {"depth": (8, 10), "gamut": (Gamut.CLIP, Gamut.MAP), "mapping": tuple(GamutMapping)}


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


class TestArrays(unittest.TestCase):
    """Tests for arrays of many colors"""

    def setUp(self) -> None:
        # The formulas avoid the divisions by 0 that numpy only warns about
        catcher = warnings.catch_warnings()
        catcher.__enter__()     # pylint: disable=unnecessary-dunder-call
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.simplefilter("error")

    def assert_same(self, result: numpy.ndarray, function: Callable, colors: numpy.ndarray, options: dict) -> None:
        """Checks that the result of an array has the values that the function gives for each of its colors"""
        expected = [function(color, **options) for color in colors.reshape(-1, colors.shape[-1])]
        self.assertEqual(result.shape, colors.shape[:-1] + numpy.shape(expected[0]))
        result = result.reshape(-1, *result.shape[len(colors.shape) - 1:])
        if result.dtype.kind == "f":
            numpy.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
        else:
            self.assertEqual(result.tolist(), numpy.array(expected).tolist())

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
        covered = {function.__name__ for function in (*FUNCTIONS, *SINGLE_VALUES, *TRANSFER_FUNCTIONS)}
        found = set()
        package = Path(cu.__file__).parent
        for path in package.rglob("*.py"):
            if path.relative_to(package).parts[0].startswith("_"):
                continue
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                calls = [i for i in ast.walk(node) if isinstance(i, ast.Call) and isinstance(i.func, ast.Attribute)
                         and i.func.attr == "convert_array"]
                if not calls:
                    continue
                found.add(node.name)
                with self.subTest(function=node.name):
                    call, = calls
                    self.assertEqual(ast.unparse(call.args[0]), node.name)
                    arguments = [i.arg for i in (*node.args.args[0 if node.args.vararg else 1:], *node.args.kwonlyargs)]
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
                     lambda: RGB_to_Lab(numpy.zeros((5, 3))), lambda: cu.make_triadic_scheme(numpy.zeros((5, 3))),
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
