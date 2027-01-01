"""Tests for the kernels of the conversions with ICC profiles, with profiles built by `tests.icc_profiles`"""
# pylint: disable=invalid-name
import random
import struct
import unittest
from array import array
from collections.abc import Callable, Sequence
from itertools import product
from math import log10, nextafter, prod

import numpy

from color_utilities import ICCRenderingIntent, MatrixSource
from color_utilities._internal.icc_profiles import (CLUT, FormulaSegment, ICCProfile, ParametricCurve, SampledCurve,
                                                    SampledSegment, SegmentedCurve, read_ICC_profile)
from color_utilities._kernels import icc
from color_utilities._kernels.icc_conversions import make_ICC_conversion
from color_utilities._kernels.cie import Lab_to_XYZ, XYZ_to_Lab
from color_utilities._kernels.difference import get_DeltaE2000

from .icc_profiles import (make_curve, make_element, make_floats, make_lut, make_lut_with_offsets,
                           make_multi_process_elements, make_named_colors, make_parametric_curve, make_profile,
                           make_xyz)

LINE = (0, 65535)
PERCEPTUAL, RELATIVE, SATURATION, ABSOLUTE = ICCRenderingIntent
# Only the color spaces of the library use it, not the profiles
MATRIX_SOURCE = MatrixSource.CALCULATED_XY_WHITE
# sRGB's curve and its colorants for D50, rounded
SRGB_CURVE = (2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045)
MONITOR = {"rTRC": make_parametric_curve(3, *SRGB_CURVE), "gTRC": make_curve(563), "bTRC": make_curve(0, 9000, 65535),
           "rXYZ": make_xyz(0.4361, 0.2225, 0.0139), "gXYZ": make_xyz(0.3851, 0.7169, 0.0971),
           "bXYZ": make_xyz(0.1430, 0.0606, 0.7139)}


def read(tags: dict[str, bytes], *arguments, **options) -> ICCProfile:
    """Builds a profile and reads it"""
    return read_ICC_profile(make_profile(tags, *arguments, **options))


def make_constant_lut(inputs: int, *codes: int) -> bytes:
    """Builds a lut16Type tag that gives the same codes for every color"""
    return make_lut(2, 2, [LINE] * inputs, codes * 2 ** inputs, [LINE] * len(codes))


def make_constant_elements(inputs: int, *values: float) -> bytes:
    """Builds a multiProcessElementsType tag that gives the same values for every color"""
    channels = (inputs, len(values))
    matrix = make_element("matf", channels, make_floats(*[0] * (inputs * len(values)), *values))
    return make_multi_process_elements(channels, matrix)


def make_gray_tags(black: float, get_gray: Callable[[float], float]) -> dict[str, bytes]:
    """Builds the tags of a gray printer whose darkest color has the L* `black`. `get_gray` gives the gray of an L*."""
    codes = [round(min(max(get_gray(i / 10.24), 0), 1) * 65535) for i in range(1025)]
    identity = make_curve()
    # The table copies the gray, which is the first of its inputs
    to_gray = make_lut_with_offsets("mBA ", (3, 1), [make_curve(*codes), identity, identity],
                                    table=(2, (2, 2, 2), [0] * 4 + [65535] * 4), a_curves=[identity])
    # The gray 0 has a color of its own, which a black point doesn't have
    from_gray = make_lut_with_offsets("mAB ", (1, 3), [identity] * 3, a_curves=[identity], table=(
        2, (2,), (round(black * 655.35), 0x9090, 0x7070, 0xFFFF, 0x8080, 0x8080)))
    return {f"{direction}{i}": tag for direction, tag in (("B2A", to_gray), ("A2B", from_gray)) for i in range(3)}


class TestICCKernels(unittest.TestCase):
    """Tests for the curves, the tables, and the conversions of every kind of profile"""

    def assert_color(self, color: Sequence[float], expected: Sequence[float], delta: float = 1e-9) -> None:
        """Checks that a color has the expected values"""
        self.assertEqual(len(color), len(expected))
        for value, wanted in zip(color, expected):
            self.assertAlmostEqual(value, wanted, delta=delta)

    def assert_arrays(self, convert: icc.Conversion, colors: Sequence[Sequence[float]]) -> None:
        """Checks that a conversion gives the same results for one array of each channel as for single colors"""
        # The formulas avoid the divisions by 0 that numpy only warns about
        with numpy.errstate(all="raise", under="ignore", over="ignore"):
            result = numpy.transpose(convert(tuple(numpy.transpose(colors))))
        expected = [convert(tuple(color)) for color in numpy.asarray(colors, float).tolist()]
        numpy.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

    def test_arrays_in_curves(self):
        """Test that every kind of curve and its inverse give the same for an array as for single values"""
        parametric = [(0, (2.2,)), (1, (2.0, 1.25, -0.25)), (2, (2.0, 1.0, -0.25, 0.125)), (3, SRGB_CURVE),
                      (4, (3.0, 0.75, 0.125, 0.25, 0.25, 0.0625, 0.0)), (2, (1.0, 1.0, 0.0, 0.5)),
                      (4, (3.0, 0.75, 0.125, 0.25, 0.25, 0.0625, 0.03)),
                      (3, (2.5, 1.0, -0.5, 1.0, 0.125)), (3, (1.0, -1.0, 1.0, 0.0, 0.0)),
                      (3, (1.0, 0.5, 0.5, 0.5, 0.5)), (3, (1.0, 1.0, 0.0, 0.0, 0.5)), (0, (-1.0,)), (0, (0.0,))]
        samples = ((0, 100, 400), (400, 300, 0), (50, 60, 390), (40, 40, 200, 400, 400), (0, 200, 100, 400), (7, 7, 7))
        segmented = [
            SegmentedCurve((0, 1, 2), (FormulaSegment(0, (1, 2, 0, 1)), SampledSegment((2, 5)),
                                       FormulaSegment(1, (2, 3, 4, 5, 6)), FormulaSegment(2, (2, 3, 0.5, 1, -4)))),
            SegmentedCurve((), (FormulaSegment(0, (2.5, 1, 0, 0.25)),)),
            *(SegmentedCurve((), (FormulaSegment(1, (1, 1, 1, c, 0.5)),)) for c in (-5, -0.25)),
            SegmentedCurve((0.5,), (FormulaSegment(2, (2, -3, 0.5, 1, -4)), FormulaSegment(0, (0.5, 2, -1.5, 1))))]
        curves = [ParametricCurve(*curve) for curve in parametric] + [SampledCurve(values, 400) for values in samples]
        curves += [SampledCurve(bytes((0, 30, 255)), 255), *segmented]
        points = {0, 1, 0.1, 0.25, 0.5, 2, *(i / 400 for values in samples for i in values), 0.04045, 0.04045 / 12.92}
        values = [float(i) for point in points for i in (point, nextafter(point, -1), nextafter(point, 9))]
        values += [i / 97 - 0.5 for i in range(300)]
        for curve in curves:
            with self.subTest(curve=curve):
                self.assert_arrays(lambda color, function=icc.make_curve(curve): (function(color[0]),),
                                   [(value,) for value in values])
                if not isinstance(curve, SegmentedCurve):
                    self.assert_arrays(lambda color, function=icc.invert_curve(curve): (function(color[0]),),
                                       [(value,) for value in values])

    def test_arrays_in_tables(self):
        """Test that tables with every number of inputs and every type of values give the same for arrays"""
        generator = numpy.random.default_rng(3)
        for inputs in range(1, 7):
            grid_points = tuple(2 + i % 3 for i in range(inputs))
            codes = generator.integers(0, 256, 3 * prod(grid_points)).tolist()
            colors = numpy.concatenate([generator.random((50, inputs)) * 1.2 - 0.1,
                                        list(product((0, 1), repeat=inputs)), [[0.5] * inputs]])
            for values, maximum in ((bytes(codes), 255), (array("H", [i * 257 for i in codes]), 65535),
                                    (tuple(i / 255 for i in codes), 1)):
                with self.subTest(inputs=inputs, type=type(values)):
                    table = CLUT(grid_points, 3, values, maximum)
                    self.assert_arrays(icc._make_CLUT(table), colors)   # pylint: disable=protected-access

    def test_arrays_in_profiles(self):
        """Test that profiles of every kind convert arrays as they convert single colors, in both directions"""
        # The first color has the largest codes, which a lut16Type clips for L*a*b*
        codes = [65535] * 3 + numpy.random.default_rng(4).integers(0, 65536, 3 * 7).tolist()
        line_8 = [range(256)] * 3
        luts = {"lut8Type": make_lut(1, 2, line_8, [i // 257 for i in codes], line_8),
                "lut16Type": make_lut(2, 2, [LINE] * 3, codes, [LINE] * 3),
                "mpet": make_multi_process_elements((3, 3), make_element("matf", (3, 3), make_floats(
                    1, 0.25, 0, -0.5, 1, 0, 0, 0.25, 1, 0.125, 0, -0.25)))}
        profiles = [read(MONITOR, "mntr", "RGB", "XYZ"), read(make_gray_tags(20, lambda L: L / 100), "prtr", "GRAY"),
                    *(read({"kTRC": make_curve(563)}, "mntr", "GRAY", space) for space in ("XYZ", "Lab"))]
        for (name, lut), space, version in product(luts.items(), ("Lab", "XYZ"), ((2, 1), (4, 3))):
            if name == "lut8Type" and space == "XYZ":   # It can't hold XYZ values
                continue
            # Tables with floats serve only their own intent
            signatures = [f"{i}{j}" for i in ("D2B", "B2D") for j in range(4)] if name == "mpet" else ["A2B0", "B2A0"]
            tags = {**dict.fromkeys(signatures, lut), "wtpt": make_xyz(0.8, 0.85, 0.65)}
            profiles.append(read(tags, "prtr", "RGB", space, version=version))
        generator = numpy.random.default_rng(5)
        XYZ = [*(generator.random((40, 3)) * 1.2 - 0.1), (0, 0, 0), icc.D50, (1, 1, 1)]
        for index, (profile, intent) in enumerate(product(profiles, ICCRenderingIntent)):
            with self.subTest(index=index // 4, intent=intent):
                channels = 1 if profile.color_space == "GRAY" else 3
                colors = [*generator.random((40, channels)), (0,) * channels, (1,) * channels]
                self.assert_arrays(icc.make_device_to_XYZ(profile, intent), colors)
                self.assert_arrays(icc.make_XYZ_to_device(profile, intent), XYZ)

    def test_arrays_in_differences(self):
        """Test the CIEDE2000 difference of many colors, with every case of the hues, and of many colors from one"""
        generator = numpy.random.default_rng(6)
        LAB1, LAB2 = (generator.random((3, 400)) * 100 - ((0,), (50,), (50,)) for _ in range(2))
        # Grays, equal colors, and opposite hues
        LAB1[1:, :20] = LAB2[1:, 10:30] = 0
        LAB2[:, 30:40] = LAB1[:, 30:40]
        LAB2[1:, 40:50] = -LAB1[1:, 40:50]
        pairs = [(tuple(i), tuple(j)) for i, j in zip(LAB1.T.tolist(), LAB2.T.tolist())]
        for weights in ((1, 1, 1), (2, 0.5, 3)):
            expected = [get_DeltaE2000(*pair, *weights) for pair in pairs]
            numpy.testing.assert_allclose(get_DeltaE2000(LAB1, LAB2, *weights), expected, rtol=1e-11, atol=1e-7)
            expected = [get_DeltaE2000(color, pairs[50][1], *weights) for color, _ in pairs]
            result = get_DeltaE2000(LAB1, pairs[50][1], *weights)
            numpy.testing.assert_allclose(result, expected, rtol=1e-11, atol=1e-7)

    def test_parametric_curves(self):
        """Test every function type of the parametric curves against its formula, and the inverses"""
        formulas: tuple[tuple[tuple[float, ...], Callable[[float], float]], ...] = (
            ((2.2,), lambda X: X ** 2.2),
            ((2.0, 1.25, -0.25), lambda X: (1.25 * X - 0.25) ** 2 if X >= 0.2 else 0),
            ((2.0, 1.0, -0.25, 0.125), lambda X: (X - 0.25) ** 2 + 0.125 if X >= 0.25 else 0.125),
            (SRGB_CURVE, lambda X: ((X + 0.055) / 1.055) ** 2.4 if X >= 0.04045 else X / 12.92),
            ((3.0, 0.75, 0.125, 0.25, 0.25, 0.0625, 0.0),
             lambda X: (0.75 * X + 0.125) ** 3 + 0.0625 if X >= 0.25 else 0.25 * X))
        for function_type, (parameters, formula) in enumerate(formulas):
            curve = ParametricCurve(function_type, parameters)
            function, inverse = icc.make_curve(curve), icc.invert_curve(curve)
            for i in range(101):
                with self.subTest(function_type=function_type, i=i):
                    value = function(i / 100)
                    self.assertAlmostEqual(value, formula(i / 100), delta=1e-12)
                    self.assertAlmostEqual(function(inverse(value)), value, delta=1e-9)
            # Inputs outside 0-1 count as 0 or 1
            self.assertEqual((function(-0.5), function(1.5)), (function(0), function(1)))
            self.assertEqual((inverse(-0.5), inverse(1.5)), (0, 1))
        # Results are clipped to 0-1, and a negative base, whose power isn't defined, counts as 0
        self.assertEqual(icc.make_curve(ParametricCurve(2, (1.0, 1.0, 0.0, 0.5)))(0.75), 1)
        self.assertEqual(icc.make_curve(ParametricCurve(3, (2.5, 1.0, -0.5, 1.0, 0.125)))(0.25), 0)

    def test_parametric_curves_without_formula(self):
        """Test the inverse of the parametric curves that fall, which has no formula"""
        curve = ParametricCurve(3, (1.0, -1.0, 1.0, 0.0, 0.0))
        inverse = icc.invert_curve(curve)
        for value in (0, 0.123, 0.5, 1):
            self.assertAlmostEqual(inverse(value), 1 - value, delta=1e-9)
        # Values in the gap between the two parts of a curve, and in its flat part, get the input where the power starts
        for parameters, value in (((1.0, 0.5, 0.5, 0.5, 0.5), 0.5), ((1.0, 1.0, 0.0, 0.0, 0.5), 0.25)):
            self.assertEqual(icc.invert_curve(ParametricCurve(3, parameters))(value), 0.5)

    def test_sampled_curves(self):
        """Test the straight lines between the samples, and the inverses of rising, falling and flat curves"""
        function = icc.make_curve(SampledCurve((0, 100, 400), 400))
        for value, expected in ((0, 0), (0.25, 0.125), (0.5, 0.25), (0.75, 0.625), (1, 1), (-1, 0), (2, 1)):
            self.assertAlmostEqual(function(value), expected, delta=1e-12)
        for values in ((0, 100, 400), (400, 300, 0), (50, 60, 390)):
            curve = SampledCurve(values, 400)
            function, inverse = icc.make_curve(curve), icc.invert_curve(curve)
            for i in range(21):
                with self.subTest(values=values, i=i):
                    self.assertAlmostEqual(inverse(function(i / 20)), i / 20, delta=1e-12)
        # The ends of a flat start and of a flat end stay black and white
        inverse = icc.invert_curve(SampledCurve((40, 40, 200, 400, 400), 400))
        self.assertEqual([inverse(value) for value in (0, 0.1, 0.5, 1)], [0, 0, 0.5, 1])
        # A part that turns back is skipped, and a constant curve doesn't raise an error
        inverse = icc.invert_curve(SampledCurve((0, 200, 100, 400), 400))
        self.assertAlmostEqual(inverse(0.75), 2.5 / 3, delta=1e-12)
        self.assertEqual(icc.invert_curve(SampledCurve((7, 7, 7), 400))(0), 0)

    def test_segmented_curves(self):
        """Test the three formulas of the segments, the samples between them and the inputs outside 0-1"""
        segments = (FormulaSegment(0, (1, 2, 0, 1)), SampledSegment((2, 5)), FormulaSegment(1, (2, 3, 4, 5, 6)),
                    FormulaSegment(2, (2, 3, 0.5, 1, -4)))
        function = icc.make_curve(SegmentedCurve((0, 1, 2), segments))
        # The first sample is the value of the first segment at 0. A break point belongs to the segment before it.
        for value, expected in ((-3, -5), (0, 1), (0.25, 1.5), (0.5, 2), (0.75, 3.5), (1, 5),
                                (1.5, 3 * log10(4 * 1.5 ** 2 + 5) + 6), (2, 3 * log10(21) + 6), (4, 2 * 3 ** 3 - 4)):
            with self.subTest(value=value):
                self.assertAlmostEqual(function(value), expected, delta=1e-12)
        # A power of a negative base and a logarithm of a negative number aren't defined: only the constant is left
        self.assertEqual(icc.make_curve(SegmentedCurve((), (FormulaSegment(0, (2.5, 1, 0, 0.25)),)))(-1), 0.25)
        self.assertEqual(icc.make_curve(SegmentedCurve((), (FormulaSegment(1, (1, 1, 1, -5, 0.5)),)))(2), 0.5)

    def test_interpolation_of_planes(self):
        """Test that tables with every number of inputs are exact for values that change evenly in each channel"""
        generator = random.Random(1)
        for inputs in range(1, 7):
            grid_points = tuple(2 + i % 3 for i in range(inputs))
            factors = [tuple(generator.uniform(-1, 1) for _ in range(inputs)) for _ in range(2)]

            def evaluate(color: Sequence[float], factors: Sequence[Sequence[float]] = tuple(factors)) -> list[float]:
                return [sum(i * j for i, j in zip(row, color)) for row in factors]

            axes = [[i / (points - 1) for i in range(points)] for points in grid_points]
            values = [value for color in product(*axes) for value in evaluate(color)]
            look_up = icc._make_CLUT(CLUT(grid_points, 2, values, 1))   # pylint: disable=protected-access
            colors = [[generator.random() for _ in range(inputs)] for _ in range(20)]
            for color in colors + [[0.0] * inputs, [1.0] * inputs]:
                with self.subTest(inputs=inputs, color=color):
                    self.assert_color(look_up(color), evaluate(color))
            self.assert_color(look_up([-1.0] * inputs), evaluate([0.0] * inputs))
            self.assert_color(look_up([7.0] * inputs), evaluate([1.0] * inputs))

    def test_interpolation_between_corners(self):
        """Test that the interpolation is linear in every channel, with a table whose last corner is 1 and the others 0"""
        # Linear interpolation gives the product of the inputs. Tetrahedra would give the smallest one.
        for color in ((0.25,), (0.25, 0.5), (0.25, 0.5, 0.75), (0.25, 0.5, 0.75, 0.875), (0.5, 0.25, 0.5, 0.75, 0.875)):
            with self.subTest(color=color):
                table = CLUT((2,) * len(color), 1, (0,) * (2 ** len(color) - 1) + (100,), 100)
                look_up = icc._make_CLUT(table)     # pylint: disable=protected-access
                self.assert_color(look_up(color), (prod(color),))

    def test_matrix_profiles(self):
        """Test a monitor profile: its curves, its matrix, the way back and the colors it can't show"""
        profile = read(MONITOR, "mntr", "RGB", "XYZ")
        to_XYZ, from_XYZ = icc.make_device_to_XYZ(profile, RELATIVE), icc.make_XYZ_to_device(profile, RELATIVE)
        linear = ((0.25 + 0.055) / 1.055) ** 2.4, 0.5 ** (563 / 256), 0.5 * 9000 / 65535
        expected = (0.4361 * linear[0] + 0.3851 * linear[1] + 0.1430 * linear[2],
                    0.2225 * linear[0] + 0.7169 * linear[1] + 0.0606 * linear[2],
                    0.0139 * linear[0] + 0.0971 * linear[1] + 0.7139 * linear[2])
        # The numbers of a profile have 16 bits after the binary point
        self.assert_color(to_XYZ((0.25, 0.5, 0.25)), expected, 3e-5)
        generator = random.Random(2)
        for _ in range(50):
            color = [generator.random() for _ in range(3)]
            self.assert_color(from_XYZ(to_XYZ(color)), color)
        self.assertEqual(from_XYZ((0, 0, 0)), (0, 0, 0))
        self.assertEqual(from_XYZ((2, 2, 2)), (1, 1, 1))
        self.assertEqual(from_XYZ((-1, 1, -1)), (0, 1, 0))
        same = make_ICC_conversion(profile, profile, PERCEPTUAL, False, MATRIX_SOURCE)
        self.assert_color(same((0.1, 0.6, 0.9)), (0.1, 0.6, 0.9))

    def test_gray_profiles(self):
        """Test gray profiles: the curve gives Y with the XYZ connection space, and L* with L*a*b*"""
        for connection_space, XYZ in (("XYZ", [0.25 * i for i in icc.D50]), ("Lab", Lab_to_XYZ((25, 0, 0), icc.D50))):
            with self.subTest(connection_space=connection_space):
                profile = read({"kTRC": make_curve(512)}, "prtr", "GRAY", connection_space)
                to_XYZ, from_XYZ = icc.make_device_to_XYZ(profile, RELATIVE), icc.make_XYZ_to_device(profile, RELATIVE)
                self.assert_color(to_XYZ((0.5,)), XYZ)
                self.assert_color(from_XYZ(XYZ), (0.5,))
                self.assert_color(to_XYZ((1,)), icc.D50)
                self.assertEqual(from_XYZ((0, 0, 0)), (0,))

    def test_encodings(self):
        """Test how each type of tag encodes L*a*b* and XYZ, in both directions"""
        # The codes of a* = b* = 0 are 80h in 8 bits, 8080h in 16 bits, and 8000h in the 16 bits of a lut16Type
        for connection_space, tag, expected in (
                ("Lab", make_lut(1, 2, [range(256)] * 4, (255, 128, 128) * 16, [range(256)] * 3), (100, 0, 0)),
                ("Lab", make_constant_lut(4, 0xFF00, 0x8000, 0x8000), (100, 0, 0)),
                ("Lab", make_lut_with_offsets("mAB ", (4, 3), [make_curve()] * 3,
                                              table=(2, (2,) * 4, (0xFFFF, 0x8080, 0x8080) * 16)), (100, 0, 0)),
                ("Lab", make_constant_elements(4, 100, 0, 0), (100, 0, 0)),
                ("XYZ", make_constant_lut(4, 0x8000, 0x4000, 0x2000), (1, 0.5, 0.25)),
                ("XYZ", make_constant_elements(4, 1, 0.5, 0.25), (1, 0.5, 0.25))):
            with self.subTest(connection_space=connection_space, tag=tag[:4]):
                direction = "D2B0" if tag[:4] == b"mpet" else "A2B0"
                profile = read({direction: tag}, connection_space=connection_space, version=(2, 1))
                XYZ = icc.make_device_to_XYZ(profile, PERCEPTUAL)((0.2, 0.4, 0.6, 0.8))
                self.assert_color(XYZ_to_Lab(XYZ, icc.D50) if connection_space == "Lab" else XYZ, expected)

        # The codes above FF00h in the 16 bits of a lut16Type stand for no color, and count as the largest value
        profile = read({"A2B0": make_constant_lut(4, 0xFFFF, 0x8000, 0xFFFF)}, version=(2, 1))
        self.assert_color(XYZ_to_Lab(icc.make_device_to_XYZ(profile, PERCEPTUAL)((0,) * 4), icc.D50), (100, 0, 127))
        # Backwards, a table that copies its inputs shows the codes
        corners = [value * 65535 for corner in product((0, 1), repeat=3) for value in corner]
        copy_lut = make_lut(2, 2, [LINE] * 3, corners, [LINE] * 3)
        identity = [make_curve()] * 3
        copy_lut_8 = make_lut(1, 2, [range(256)] * 3, [i // 257 for i in corners], [range(256)] * 3)
        copy_with_offsets = make_lut_with_offsets("mBA ", (3, 3), identity)
        matrix = make_element("matf", (3, 3), make_floats(0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01, 0, 0, 0))
        Lab, XYZ = (50, 22, -28), (0.25, 0.5, 0.125)
        for connection_space, signature, tag, expected in (
                ("Lab", "B2A0", copy_lut, [i * 65280 / 65535 for i in (0.5, 150 / 255, 100 / 255)]),
                ("Lab", "B2A0", copy_with_offsets, (0.5, 150 / 255, 100 / 255)),
                # The neutral color is the middle of the 8-bit tables in this direction, not their code 80h
                ("Lab", "B2A0", copy_lut_8, (0.5, 150 / 256, 100 / 256)),
                ("Lab", "B2D0", make_multi_process_elements((3, 3), matrix), (0.5, 0.22, 0)),
                ("XYZ", "B2A0", copy_lut, [i * 32768 / 65535 for i in XYZ])):
            with self.subTest(connection_space=connection_space, signature=signature, tag=tag[:4]):
                profile = read({signature: tag}, "mntr", "RGB", connection_space, version=(2, 1))
                color = Lab_to_XYZ(Lab, icc.D50) if connection_space == "Lab" else XYZ
                # float32Numbers have about 7 digits
                self.assert_color(icc.make_XYZ_to_device(profile, PERCEPTUAL)(color), expected, 1e-7)

    def test_choice_of_transforms(self):
        """Test which tag each rendering intent uses"""
        # The L* that each tag gives. The tags with floats come first, then the ones for the intent, then A2B0.
        codes = {name: make_constant_lut(4, L * 0xFF00 // 100, 0x8000, 0x8000)
                 for name, L in (("A2B0", 20), ("A2B1", 40), ("A2B2", 60))}
        floats = {f"D2B{i}": make_constant_elements(4, 15 + 20 * i, 0, 0) for i in range(4)}
        for tags, expected in (
                (codes, (20, 40, 60, 40)), ({"A2B0": codes["A2B0"]}, (20, 20, 20, 20)),
                (codes | floats, (15, 35, 55, 75)), (codes | {"D2B1": floats["D2B1"]}, (20, 35, 60, 40))):
            profile = read(tags, version=(2, 1))    # Version 4 has a black of its own, see test_reference_black
            for intent, L in zip(ICCRenderingIntent, expected):
                with self.subTest(tags=list(tags), intent=intent):
                    XYZ = icc.make_device_to_XYZ(profile, intent)((0, 0, 0, 0))
                    self.assertAlmostEqual(XYZ_to_Lab(XYZ, icc.D50)[0], L, delta=1e-9)
        tags = {f"B2A{i}": make_constant_lut(3, *(65535 * (i + 1) // 5,) * 4) for i in range(3)}
        tags |= {"B2D2": make_constant_elements(3, 0.75, 0.5, -1, 2)}
        profile = read(tags)
        for intent, color in ((PERCEPTUAL, (0.2,) * 4), (RELATIVE, (0.4,) * 4), (ABSOLUTE, (0.4,) * 4),
                              (SATURATION, (0.75, 0.5, 0, 1))):    # Float elements can give inks outside 0-1
            self.assert_color(icc.make_XYZ_to_device(profile, intent)(icc.D50), color)

    def test_reference_black(self):
        """Test that the black of version 4, L* = 3.1373 in the tables of two intents, becomes Y = 0 and back"""
        black = make_constant_lut(4, round(3.1373 / 100 * 0xFF00), 0x8000, 0x8000)
        white = make_constant_lut(4, 0xFF00, 0x8000, 0x8000)
        corners = [i * 65535 for corner in product((0, 1), repeat=3) for i in corner]
        copy = make_lut(2, 2, [LINE] * 3, corners, [LINE] * 3)
        for version in ((2, 1), (4, 2)):
            printer, paper = (read({f"A2B{i}": tag for i in range(3)}, version=version) for tag in (black, white))
            monitor = read({f"B2A{i}": copy for i in range(3)}, "mntr", "RGB", version=version)
            for intent in ICCRenderingIntent:
                with self.subTest(version=version, intent=intent):
                    has_reference = version[0] == 4 and intent in (PERCEPTUAL, SATURATION)
                    Y = icc.make_device_to_XYZ(printer, intent)((0,) * 4)[1]
                    self.assertAlmostEqual(Y, 0 if has_reference else 3.1373 / (24389 / 27), delta=1e-6)
                    self.assert_color(icc.make_device_to_XYZ(paper, intent)((0,) * 4), icc.D50)
                    to_device = icc.make_XYZ_to_device(monitor, intent)
                    codes = 0.031373 * has_reference * 65280 / 65535, 32768 / 65535, 32768 / 65535
                    self.assert_color(to_device((0, 0, 0)), codes, 1e-7)
                    self.assertAlmostEqual(to_device(icc.D50)[0], 65280 / 65535, delta=1e-7)

    def test_absolute_intent(self):
        """Test that the absolute intent keeps the color of the white, and which profiles have no own white"""
        white = (0.75, 0.8125, 0.625)
        tags = MONITOR | {"wtpt": make_xyz(*white)}
        for version, profile_class, expected in (((4, 2), "mntr", white), ((2, 1), "prtr", white),
                                                 ((2, 1), "mntr", icc.D50)):
            with self.subTest(version=version, profile_class=profile_class):
                profile = read(tags, profile_class, "RGB", "XYZ", version=version)
                self.assert_color(icc.make_device_to_XYZ(profile, ABSOLUTE)((1, 1, 1)), expected, 3e-5)
                self.assert_color(icc.make_device_to_XYZ(profile, RELATIVE)((1, 1, 1)), icc.D50, 3e-5)
                convert = icc.make_XYZ_to_device(profile, ABSOLUTE)
                self.assert_color(convert(icc.make_device_to_XYZ(profile, ABSOLUTE)((0.2, 0.5, 0.7))), (0.2, 0.5, 0.7))
        # The absolute float transforms don't use the white of the medium
        black_from_L = make_element("matf", (3, 4), make_floats(*[0] * 9, 0.01, *[0] * 6))
        tags = {"D2B3": make_constant_elements(4, 90, 0, 0),
                "B2D3": make_multi_process_elements((3, 4), black_from_L),
                "A2B1": make_constant_lut(4, 0xFF00, 0x8000, 0x8000), "wtpt": make_xyz(*white)}
        profile = read(tags)
        self.assert_color(icc.make_device_to_XYZ(profile, ABSOLUTE)((0,) * 4), Lab_to_XYZ((90, 0, 0), icc.D50))
        self.assert_color(icc.make_XYZ_to_device(profile, ABSOLUTE)(Lab_to_XYZ((90, 0, 0), icc.D50)), (0, 0, 0, 0.9), 1e-7)
        del tags["D2B3"]
        self.assert_color(icc.make_device_to_XYZ(read(tags), ABSOLUTE)((0,) * 4), white)
        profile = read(MONITOR | {"wtpt": make_xyz(0, 1, 1)}, "mntr", "RGB", "XYZ")
        icc.make_device_to_XYZ(profile, RELATIVE)
        with self.assertRaisesRegex(ValueError, "media white"):
            icc.make_device_to_XYZ(profile, ABSOLUTE)

    def test_black_point_compensation(self):
        """Test that the compensation turns one black point into another, and keeps the white and the grays gray"""
        for source, target in ((0, 20), (20, 0), (3.1373, 45), (15, 15)):
            with self.subTest(source=source, target=target):
                compensate = icc.make_black_point_compensation(source, target)
                Lab = XYZ_to_Lab(compensate(Lab_to_XYZ((source, 0, 0), icc.D50)), icc.D50)
                self.assert_color(Lab, (target, 0, 0))
                self.assert_color(compensate(icc.D50), icc.D50)
                self.assert_color(XYZ_to_Lab(compensate([i / 5 for i in icc.D50]), icc.D50)[1:], (0, 0))
        # The middle between black and white stays the middle: Y = 0.5 becomes the middle between 0.02 and 1
        L = XYZ_to_Lab([0.02 * i for i in icc.D50], icc.D50)[0]
        self.assertAlmostEqual(icc.make_black_point_compensation(0, L)((0.1, 0.5, 0.1))[1], 0.51, delta=1e-12)

    def test_source_black_points(self):
        """Test the darkest color of each kind of profile"""
        monitor = read(MONITOR, "mntr", "RGB", "XYZ")
        self.assertAlmostEqual(icc.get_source_black_point(monitor, RELATIVE), 0, delta=1e-12)
        # C, M and Y don't change the L*, and K turns the L* 80 into 40, 30 and 60 with the three intents
        tags = {f"A2B{i}": make_lut(2, 2, [LINE] * 4, (0xCC00, 0x9000, 0x9000, black * 0xFF00 // 100, 0x9000, 0x9000) * 8,
                                    [LINE] * 3) for i, black in enumerate((40, 30, 60))}
        # The perceptual table makes black of K = 80%
        tags["B2A0"], tags["B2A1"] = (make_constant_lut(3, 0, 0, 0, K) for K in (52428, 65535))
        for profile_class, B2A0, expected in (("prtr", True, (48, 40, 50)), ("scnr", True, (40, 30, 50)),
                                              ("prtr", False, (40, 30, 50))):
            profile = read({name: tag for name, tag in tags.items() if B2A0 or name[:3] != "B2A"}, profile_class,
                           version=(2, 1))
            for intent, L in zip((PERCEPTUAL, RELATIVE, SATURATION), expected):     # L* above 50 count as 50
                with self.subTest(profile_class=profile_class, B2A0=B2A0, intent=intent):
                    self.assertAlmostEqual(icc.get_source_black_point(profile, intent), L, delta=1e-9)
        self.assertAlmostEqual(icc.get_source_black_point(monitor, PERCEPTUAL), 0, delta=1e-12)
        # Inks without a known black, and a profile that can't tell the color of its inks
        inks = read({"A2B0": make_constant_lut(6, 0, 0, 0)}, color_space="6CLR", version=(2, 1))
        one_way = read({"B2A0": make_constant_lut(3, 0, 0, 0, 0)}, version=(2, 1))
        for profile in (inks, one_way):
            self.assertIsNone(icc.get_source_black_point(profile, RELATIVE))
            self.assertIsNone(icc.get_target_black_point(profile, RELATIVE))

    def test_target_black_points(self):
        """Test the black points of the tables that colors are converted with"""
        def evaluate(black: float, get_gray: Callable[[float], float], intent: ICCRenderingIntent, version: int = 2) -> float:
            profile = read(make_gray_tags(black, get_gray), "prtr", "GRAY", version=(version, 0))
            return icc.get_target_black_point(profile, intent)

        # A printer that prints every L* from its black on as it is. With the relative intent it's nearly straight, so
        # the black of the source counts, and with the others a line through the shadows ends there.
        for intent in (PERCEPTUAL, RELATIVE, SATURATION):
            for black in (12, 30):
                with self.subTest(intent=intent, black=black):
                    L = evaluate(black, lambda L, black=black: (L - black) / (100 - black), intent)
                    self.assertAlmostEqual(L, black, delta=0.01)
        # Grays that follow a parabola: it reaches the black at L* = 10, far from its vertex at L* = -10
        for intent in (PERCEPTUAL, RELATIVE):
            with self.subTest(intent=intent):
                L = evaluate(5, lambda L: (L - 10) * (L + 30) / (90 * 130) if L > 10 else 0, intent)
                self.assertAlmostEqual(L, 10, delta=0.02)
        # The grays that don't count: the darkest fifth for the straight line, and the shadows outside the fitted ones
        L = evaluate(10, lambda L: (L - 10) / 90 if L > 27 else 0.1 * (L > 10), RELATIVE)
        self.assertAlmostEqual(L, 10, delta=0.01)
        for intent, low, high in ((PERCEPTUAL, 0.03, 0.25), (RELATIVE, 0.1, 0.5)):

            def get_gray(L: float, low: float = low, high: float = high) -> float:
                gray = (L - 10) * (L - 4) / (90 * 96)
                if L < 10 or gray > high:
                    return 0 if L < 10 else 1
                return max(gray, 0.9 * low)

            with self.subTest(intent=intent, low=low, high=high):
                self.assertAlmostEqual(evaluate(5, get_gray, intent), 10, delta=0.02)
        # A parabola that never reaches the black
        self.assertEqual(evaluate(5, lambda L: ((L - 10) ** 2 + 300) / 8400 if L > 10 else 0, PERCEPTUAL), 0)
        # The noise below the black doesn't count, since the lighter grays above it are darker
        L = evaluate(30, lambda L: 0.2 if 10 < L < 15 else (L - 30) / 70, PERCEPTUAL)
        self.assertAlmostEqual(L, 30, delta=0.01)
        # Above L* = 50, no black point, a table with only one gray, and one with only black and white
        self.assertEqual(evaluate(70, lambda L: (L - 70) / 30, PERCEPTUAL), 50)
        self.assertEqual(evaluate(5, lambda L: 0.5, PERCEPTUAL), 0)
        self.assertEqual(evaluate(5, lambda L: L > 50, PERCEPTUAL), 0)
        # Version 4 has a lighter black in its tables, and the black point is measured without it
        L = XYZ_to_Lab(icc.make_black_point_compensation(3.1373, 0)(Lab_to_XYZ((12, 0, 0), icc.D50)), icc.D50)[0]
        self.assertAlmostEqual(evaluate(12, lambda L: (L - 12) / 88, PERCEPTUAL, 4), L, delta=0.3)
        self.assertAlmostEqual(evaluate(12, lambda L: (L - 12) / 88, RELATIVE, 4), 12, delta=0.01)
        # What the printer makes of the grays is always measured with the relative table
        tags = make_gray_tags(30, lambda L: (L - 30) / 70)
        profile = read(tags | {"A2B0": make_constant_lut(1, 0xFF00, 0x8000, 0x8000)}, "prtr", "GRAY", version=(2, 0))
        self.assertAlmostEqual(icc.get_target_black_point(profile, PERCEPTUAL), 30, delta=0.01)
        # A CMY printer is like the source, whose black has 100% of all inks
        corners = [(0xFF00 - 0x3300 * sum(corner), 0x8000, 0x8000) for corner in product((0, 1), repeat=3)]
        tags = {"A2B0": make_lut(2, 2, [LINE] * 3, [i for color in corners for i in color], [LINE] * 3),
                "B2A0": make_constant_lut(3, 0, 0, 0)}
        self.assertAlmostEqual(icc.get_target_black_point(read(tags, color_space="CMY", version=(2, 0)), RELATIVE),
                               40, delta=1e-9)
        # Without tables, it's also like the source
        monitor = read(MONITOR, "mntr", "RGB", "XYZ")
        self.assertAlmostEqual(icc.get_target_black_point(monitor, RELATIVE), 0, delta=1e-12)

    def test_compensated_conversions(self):
        """Test the conversions with and without the compensation, and that the absolute intent never compensates"""
        monitor = read({"kTRC": make_curve()}, "mntr", "GRAY", "XYZ")
        printer = read(make_gray_tags(20, lambda L: (L - 20) / 80), "prtr", "GRAY", version=(2, 0))
        Y = icc.make_device_to_XYZ(printer, RELATIVE)((0,))[1]
        for intent in ICCRenderingIntent:
            is_absolute = intent is ABSOLUTE
            with self.subTest(intent=intent):
                plain = make_ICC_conversion(monitor, printer, intent, False, MATRIX_SOURCE)
                compensated = make_ICC_conversion(monitor, printer, intent, True, MATRIX_SOURCE)
                # Without the compensation, a shadow darker than the printer's black is lost
                self.assertEqual((plain((0,)), plain((Y / 2,))), ((0,), (0,)))
                self.assert_color(compensated((1,)), (1,))
                self.assertEqual(compensated((Y / 2,))[0] > 0.01, not is_absolute)
                L = XYZ_to_Lab([(Y + (1 - Y) * Y / 2) * i for i in icc.D50], icc.D50)[0]
                self.assert_color(compensated((Y / 2,)), (0 if is_absolute else (L - 20) / 80,), 1e-3)
        # No color is black and green. Only the compensation keeps such values, as in Photoshop.
        corners = [i * 65535 for corner in product((0, 1), repeat=3) for i in corner]
        copy = make_lut(2, 2, [LINE] * 3, corners, [LINE] * 3)
        monitor = read({"A2B0": copy, "B2A0": copy}, "mntr", "RGB", version=(2, 0))
        green = read({"A2B0": make_constant_lut(4, 0, 0x6000, 0x8000)}, version=(2, 0))
        for has_compensation, code in ((False, 0x8000), (True, 0x6000)):
            with self.subTest(has_compensation=has_compensation):
                color = make_ICC_conversion(green, monitor, RELATIVE, has_compensation, MATRIX_SOURCE)((0,) * 4)
                self.assert_color(color, (0, code / 0xFFFF, 0x8000 / 0xFFFF), 1e-4)
        # A color space without a known black isn't compensated
        inks = read({"B2A0": make_constant_lut(3, *[0x8000] * 6)}, color_space="6CLR", version=(2, 0))
        self.assert_color(make_ICC_conversion(printer, inks, RELATIVE, True, MATRIX_SOURCE)((0,)), [0x8000 / 0xFFFF] * 6)

    def test_missing_transforms(self):
        """Test the errors for a direction that the profile has no data for"""
        printer = read({"A2B0": make_constant_lut(4, 0, 0, 0)})
        with self.assertRaisesRegex(ValueError, "to its color space, CMYK"):
            icc.make_XYZ_to_device(printer, RELATIVE)
        printer = read({"B2A0": make_constant_lut(3, 0, 0, 0, 0)})
        with self.assertRaisesRegex(ValueError, "from its color space, CMYK"):
            make_ICC_conversion(printer, printer, RELATIVE, True, MATRIX_SOURCE)
        with self.assertRaisesRegex(ValueError, "The DeviceLink profile has no transform"):
            icc.make_device_link(read({"A2B1": make_constant_lut(4, 0, 0, 0, 0)}, "link", "CMYK", "CMYK"))

    def test_device_links(self):
        """Test DeviceLink profiles, and the L*a*b* codes on both sides in versions 2 and 4"""
        tag = make_lut(2, 2, [LINE] * 1, (65535, 0, 0, 0, 13107, 26214, 39321, 65535), [LINE] * 4)
        convert = icc.make_device_link(read({"A2B0": tag}, "link", "GRAY", "CMYK"))
        self.assert_color(convert((0,)), (1, 0, 0, 0))
        self.assert_color(convert((0.5,)), (0.6, 0.2, 0.3, 0.5))
        # A device link has the codes of the specification in 8 bits too
        tag = make_lut(1, 2, [range(256)] * 3, [i * 255 for corner in product((0, 1), repeat=3) for i in corner],
                       [range(256)] * 3)
        convert = icc.make_device_link(read({"A2B0": tag}, "link", "Lab", "Lab"))
        self.assert_color(convert((40, 0, -20)), (40, 0, -20))
        # The table halves the codes. In version 4 the side of the first device has the codes of the other tags.
        half = make_lut(2, 2, [LINE] * 3, [i * 65535 for corner in product((0, 1), repeat=3) for i in corner],
                        [(0, 32768)] * 3)
        for version, scale in (((2, 1), 1.0), ((4, 4), 65535 / 65280)):
            with self.subTest(version=version):
                convert = icc.make_device_link(read({"A2B0": half}, "link", "Lab", "Lab", version=version))
                expected = 40 * scale / 2, 148 * scale / 2 - 128, 108 * scale / 2 - 128
                self.assert_color(convert((40, 20, -20)), expected, 0.002)

    def test_abstract_profiles(self):
        """Test an Abstract profile, which changes the colors between two others"""
        corners = [i * 65535 for corner in product((0, 1), repeat=3) for i in corner]
        darker = make_lut(2, 2, [LINE] * 3, corners, [(0, 32640), LINE, LINE])
        convert = icc.make_abstract_conversion(read({"A2B0": darker}, "abst", "Lab"))
        expected = 60 * 32640 / 65535, 30, -40
        self.assert_color(XYZ_to_Lab(convert(Lab_to_XYZ((60, 30, -40), icc.D50)), icc.D50), expected)
        darker = make_lut(2, 2, [LINE] * 3, corners, [LINE, (0, 32640), LINE])
        convert = icc.make_abstract_conversion(read({"A2B0": darker}, "abst", "XYZ", "XYZ"))
        self.assert_color(convert((0.25, 0.5, 0.75)), (0.25, 0.5 * 32640 / 65535, 0.75))

    def test_named_colors(self):
        """Test the colors of a NamedColor profile, with both connection spaces and the absolute intent"""
        white = make_xyz(0.75, 0.8125, 0.625)
        for connection_space, codes, XYZ in (("Lab", (0x7F80, 0x8000, 0x8000), Lab_to_XYZ((50, 0, 0), icc.D50)),
                                             ("XYZ", (0x4000, 0x2000, 0x8000), (0.5, 0.25, 1))):
            with self.subTest(connection_space=connection_space):
                tag = make_named_colors("", "", ("Test", codes, ()))
                profile = read({"ncl2": tag, "wtpt": white}, "nmcl", "CMYK", connection_space)
                color = profile.named_colors[0]
                self.assert_color(icc.get_named_color_XYZ(profile, color, RELATIVE), XYZ)
                expected = [i * j / k for i, j, k in zip(XYZ, (0.75, 0.8125, 0.625), icc.D50)]
                self.assert_color(icc.get_named_color_XYZ(profile, color, ABSOLUTE), expected)

    def test_values_of_enum(self):
        """Test that the members of `ICCRenderingIntent` have the numbers of the header field"""
        data = make_profile({"A2B0": make_constant_lut(4, 0, 0, 0)}, intent=ICCRenderingIntent.SATURATION.value)
        self.assertEqual(struct.unpack_from(">I", data, 64)[0], 2)
        self.assertIs(ICCRenderingIntent(read_ICC_profile(data).rendering_intent), SATURATION)
        self.assertEqual([intent.value for intent in ICCRenderingIntent], [0, 1, 2, 3])
