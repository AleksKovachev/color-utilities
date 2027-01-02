"""Tests for the `lut` module"""
# pylint: disable=invalid-name
import itertools
import math
import tempfile
import unittest
import warnings
from functools import partial
from pathlib import Path

import numpy

import color_utilities as cu
from color_utilities import LUT, LUTInterpolation, RGBOut, settings
from color_utilities.transfer_functions import sRGB

NORMALIZED = {"output": RGBOut.NORMALIZED}
FULL_RANGE = ((0.0,) * 3, (1.0,) * 3)
# The sample of a 3D table in Adobe's specification, annex A.4: the function (r, (3g + b) / 4, b)
ADOBE_3D = """# Created Tue 19 Mar 2013
LUT_3D_SIZE 2
0 0 0
1 0 0
0 .75 0
1 .75 0
0 .25 1
1 .25 1
0 1 1
1 1 1
"""
# A 1D table in the form of annex A.3, with another range for each channel
ADOBE_1D = """#Created by hand
TITLE "Mixed ranges"

DOMAIN_MIN 0 0 -1
DOMAIN_MAX 255 1 3
LUT_1D_SIZE 3
# Comments can be anywhere
0 0 0
1e0 +0.5 4.

2 1 8
"""


def make_colors(rows: int = 6, columns: int = 10) -> numpy.ndarray:
    """Returns an array of random colors, with black, white and grays"""
    colors = numpy.random.default_rng(8).random((rows, columns, 3))
    colors[0, :5] = numpy.linspace(0, 1, 5)[:, None]
    return colors


def mix(color: numpy.ndarray) -> numpy.ndarray:
    """A function that both kinds of interpolation give exactly: it's linear in R, G and B"""
    return color @ numpy.array(((0.7, 0.1, 0.0), (0.2, 0.8, 0.3), (0.1, 0.05, 0.5))) + (0.0, 0.05, 0.1)


class TestLUT(unittest.TestCase):
    """Tests for LUTs and .cube files"""

    def write(self, text: str | bytes) -> Path:
        """Writes a file and returns its path"""
        folder = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "test.cube"
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
        return path

    def assert_same_LUT(self, first: LUT, second: LUT) -> None:
        """Checks that two LUTs have the same tables, ranges and titles"""
        for table, other in ((first.table_1D, second.table_1D), (first.table_3D, second.table_3D)):
            self.assertEqual(table is None, other is None)
            if table is not None:
                numpy.testing.assert_allclose(table, other, rtol=1e-9, atol=1e-12)
        self.assertEqual(first[2:], second[2:])

    def test_adobe_3D(self):
        """Test the sample of a 3D table in Adobe's specification: red changes the fastest"""
        lut = cu.read_cube_file(self.write(ADOBE_3D))
        self.assertEqual((lut.table_1D, lut.table_3D.shape, lut.range_3D, lut.title), (None, (2, 2, 2, 3), FULL_RANGE, ""))
        self.assertEqual(lut.table_3D[1, 0, 0].tolist(), [1, 0, 0])
        for interpolation in LUTInterpolation:
            colors = make_colors()
            result = cu.apply_LUT(colors, lut, interpolation, **NORMALIZED)
            R, G, B = numpy.moveaxis(colors, -1, 0)
            numpy.testing.assert_allclose(result, numpy.stack((R, (3 * G + B) / 4, B), axis=-1), rtol=0, atol=1e-12)
        self.assertEqual(cu.apply_LUT((255, 0, 255), lut), (255, 64, 255))

    def test_adobe_1D(self):
        """Test a 1D table with a title, comments, empty lines and a range for each channel"""
        lut = cu.read_cube_file(self.write(ADOBE_1D))
        self.assertEqual((lut.title, lut.table_3D, lut.range_1D), ("Mixed ranges", None, ((0, 0, -1), (255, 1, 3))))
        self.assertEqual(lut.table_1D.tolist(), [[0, 0, 0], [1, 0.5, 4], [2, 1, 8]])
        for color, expected in (((63.75, 0.25, 0.0), (0.5, 0.25, 2)), ((255.0, 1.0, 3.0), (2, 1, 8)),
                                ((-5.0, 2.0, 9.0), (0, 1, 8))):
            self.assertEqual(cu.apply_LUT(color, lut, **NORMALIZED), expected)

    def test_resolve(self):
        """Test the sample of Resolve with both tables: each one inverts the color, so nothing changes"""
        curve = [f"{i / 5:.1f} " * 3 for i in range(5, -1, -1)]
        cube = [f"{1 - r / 2} {1 - g / 2} {1 - b / 2}" for b, g, r in itertools.product(range(3), repeat=3)]
        text = "\n".join(["# Both tables", "LUT_1D_SIZE 6", "LUT_1D_INPUT_RANGE 0.0 1.0", "LUT_3D_SIZE 3",
                          "LUT_3D_INPUT_RANGE 0.0 1.0", *curve, *cube])
        lut = cu.read_cube_file(self.write(text))
        self.assertEqual((lut.table_1D.shape, lut.table_3D.shape), ((6, 3), (3, 3, 3, 3)))
        colors = make_colors()
        numpy.testing.assert_allclose(cu.apply_LUT(colors, lut, **NORMALIZED), colors, rtol=0, atol=1e-12)
        # The first table alone
        numpy.testing.assert_allclose(
            cu.apply_LUT(colors, lut._replace(table_3D=None), **NORMALIZED), 1 - colors, rtol=0, atol=1e-12)
        # The 1D table gets the domain, and the 3D one the output of the 1D table
        lut = cu.read_cube_file(self.write(text.replace("LUT_1D_INPUT_RANGE 0.0 1.0", "DOMAIN_MAX 2 2 2")))
        self.assertEqual((lut.range_1D, lut.range_3D), (((0, 0, 0), (2, 2, 2)), FULL_RANGE))

    def test_forms_of_files(self):
        """Test files with other line ends, a byte order mark, other letters in comments, tabs and small keywords"""
        expected = cu.read_cube_file(self.write(ADOBE_3D))
        for text in (ADOBE_3D.replace("\n", "\r\n"), ADOBE_3D.replace("\n", "\r"), "\ufeff" + ADOBE_3D,
                     ADOBE_3D.replace("SIZE ", "SIZE\t").replace(" .75 ", "\t0.75  "),
                     ADOBE_3D.replace("LUT_3D_SIZE", "lut_3d_size"), "# caf\u00e9\n" + ADOBE_3D,
                     ("# caf\u00e9\n" + ADOBE_3D).encode("latin-1"), ADOBE_3D.replace("0 1 1\n", "  0 1 1  \n# end\n")):
            with self.subTest(text=text[:40]):
                self.assert_same_LUT(cu.read_cube_file(self.write(text)), expected)
        with self.assertWarnsRegex(UserWarning, "LUT_IN_VIDEO_RANGE") as caught:
            self.assert_same_LUT(cu.read_cube_file(self.write("LUT_IN_VIDEO_RANGE\n" + ADOBE_3D)), expected)
        self.assertEqual(Path(caught.filename).name, Path(__file__).name)

    def test_writing(self):
        """Test that a written LUT is read back the same, and that the file follows the specification"""
        table_1D = numpy.random.default_rng(1).random((5, 3)) * 3 - 1
        table_3D = numpy.random.default_rng(2).random((4, 4, 4, 3))
        limits, mixed = ((-1.0,) * 3, (12.5,) * 3), ((0.0, 0.0, -1.0), (1.0, 2.0, 3.0))
        for lut in (LUT(table_1D=table_1D), LUT(table_3D=table_3D), LUT(table_1D=table_1D, range_1D=mixed, title="A look"),
                    LUT(table_3D=table_3D, range_3D=mixed), LUT(table_1D, table_3D), LUT(table_1D, table_3D, limits, limits, "Both")):
            with self.subTest(title=lut.title, ranges=lut[2:4]):
                path = self.write("")
                cu.write_cube_file(path, lut)
                self.assert_same_LUT(cu.read_cube_file(path), lut)
                content = path.read_bytes()
                self.assertTrue(content.isascii() and b"\r" not in content and max(map(len, content.split(b"\n"))) <= 250)
        cu.write_cube_file(path, cu.read_cube_file(self.write(ADOBE_3D)))
        self.assertEqual([list(map(float, line.split())) for line in path.read_text().splitlines()[1:]],
                         [list(map(float, line.split())) for line in ADOBE_3D.splitlines()[2:]])

    def test_interpolation(self):
        """Test both kinds of interpolation against their definitions, for one color after the other"""
        table = numpy.random.default_rng(3).random((4, 4, 4, 3))
        lut = LUT(table_3D=table)

        def mix_corners(color, interpolation):
            position = [value * 3 for value in color]
            low = [min(int(value), 2) for value in position]
            parts = [value - index for value, index in zip(position, low)]
            if interpolation is LUTInterpolation.TRILINEAR:
                return sum(table[tuple(numpy.add(low, corner))] * math.prod(
                    part if i else 1 - part for i, part in zip(corner, parts)) for corner in itertools.product((0, 1), repeat=3))
            # From the lowest to the highest corner, along the axis with the largest part first
            result, corner, rest = numpy.zeros(3), list(low), 1.0
            for axis in sorted(range(3), key=lambda i: -parts[i]):
                result += table[tuple(corner)] * (rest - parts[axis])
                corner[axis] += 1
                rest = parts[axis]
            return result + table[tuple(corner)] * rest

        colors = make_colors()
        for interpolation in LUTInterpolation:
            with self.subTest(interpolation=interpolation):
                result = cu.apply_LUT(colors, lut, interpolation, **NORMALIZED)
                expected = [[mix_corners(color, interpolation) for color in row] for row in colors.tolist()]
                numpy.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
                # The points of the table themselves
                points = numpy.stack(numpy.meshgrid(*[numpy.linspace(0, 1, 4)] * 3, indexing="ij"), axis=-1)
                numpy.testing.assert_allclose(cu.apply_LUT(points, lut, interpolation, **NORMALIZED), table, rtol=0, atol=1e-12)
        # Grays only depend on the grays of the table
        grays = numpy.linspace(0, 1, 30)[:, None].repeat(3, axis=1)
        table[numpy.arange(4), numpy.arange(4), numpy.arange(4)] = numpy.array((0, 0.2, 0.7, 1))[:, None]
        result = cu.apply_LUT(grays, lut, **NORMALIZED)
        numpy.testing.assert_allclose(result, result[:, :1].repeat(3, axis=1), rtol=0, atol=1e-12)

    def test_forms_of_colors(self):
        """Test single colors, arrays, types, bit depths and threads, which all give the same colors"""
        lut = cu.make_3D_LUT(mix, 5)
        colors = make_colors()
        expected = mix(colors)
        numpy.testing.assert_allclose(cu.apply_LUT(colors, lut, **NORMALIZED), expected, rtol=0, atol=1e-12)
        for index in numpy.ndindex(2, 10):
            numpy.testing.assert_allclose(
                cu.apply_LUT(tuple(colors[index].tolist()), lut, **NORMALIZED), expected[index], rtol=0, atol=1e-12)
        codes = (colors * 255).round().astype("uint8")
        result = cu.apply_LUT(codes, lut)
        self.assertEqual((result.dtype, result.shape), ("uint8", colors.shape))
        self.assertEqual(result[2, 3].tolist(), list(cu.apply_LUT(tuple(codes[2, 3].tolist()), lut)))
        self.assertEqual(cu.apply_LUT(codes, lut, output=RGBOut.HEX)[2, 3],
                         cu.apply_LUT(cu.RGB_to_Hex(codes)[2, 3], lut, output=RGBOut.HEX))
        self.assertEqual(cu.apply_LUT((1023, 0, 512), lut, depth=10), tuple(
            math.floor(i * 1023 + 0.5) for i in mix(numpy.array((1, 0, 512 / 1023))).tolist()))
        self.assertEqual(cu.apply_LUT(colors.astype("float32"), lut, **NORMALIZED).dtype, "float32")
        image = numpy.random.default_rng(5).random((400, 300, 3))
        with settings(threads=3):
            result = cu.apply_LUT(image, lut, **NORMALIZED)
        self.assertTrue((result == cu.apply_LUT(image, lut, **NORMALIZED)).all())

    def test_ranges(self):
        """Test a LUT with another range, colors outside it, and results outside 0-1"""
        lut = cu.make_3D_LUT(lambda color: color * 2 - 1, 3, lowest=-1, highest=4, title="HDR")
        self.assertEqual((lut.range_3D, lut.title), (((-1, -1, -1), (4, 4, 4)), "HDR"))
        self.assertTrue(numpy.allclose(cu.apply_LUT((-0.5, 3.0, 0.5), lut, **NORMALIZED), (-2, 5, 0)))
        self.assertTrue(numpy.allclose(cu.apply_LUT((-9.0, 9.0, 0.5), lut, **NORMALIZED), (-3, 7, 0)))
        self.assertEqual(cu.apply_LUT((-0.5, 3.0, 0.75), lut), (0, 255, 128))
        self.assertEqual(cu.apply_LUT((-0.5, 3.0, 0.75), lut, output=RGBOut.HEX), "00ff80")

    def test_make_3D_LUT(self):
        """Test functions of the library, which take all colors at once, and functions for single colors, also ones that \
            take an array without an error and give wrong results"""
        calls = []

        def brighten(color):
            calls.append(type(color))
            R, G, B = color
            return min(1, R * 1.2), G ** 0.8, B

        for function in (partial(cu.saturate, value=20, **NORMALIZED), mix, brighten, lambda color: color[::-1],
                         lambda color: tuple(value * 0.5 for value in color), lambda color: [max(color), min(color), 0.5]):
            lut = cu.make_3D_LUT(function, 4)
            for r, g, b in itertools.product(range(4), repeat=3):
                with self.subTest(color=(r, g, b)):
                    expected = function(tuple(numpy.linspace(0, 1, 4)[[r, g, b]].tolist()))
                    numpy.testing.assert_allclose(lut.table_3D[r, g, b], expected, rtol=0, atol=1e-9)
        self.assertEqual(calls.count(numpy.ndarray), 1)
        # A LUT with many points is close to the function, here one that changes smoothly
        colors = make_colors()
        result = cu.apply_LUT(colors, cu.make_3D_LUT(lambda color: color ** 1.5), **NORMALIZED)
        numpy.testing.assert_allclose(result, colors ** 1.5, rtol=0, atol=1e-3)

    def test_make_1D_LUT(self):
        """Test a 1D LUT of a transfer function, and together with a 3D LUT"""
        colors = make_colors()
        lut = cu.make_1D_LUT(partial(sRGB, decode=True), 4096)
        self.assertEqual((lut.table_1D.shape, lut.table_3D), ((4096, 3), None))
        numpy.testing.assert_allclose(cu.apply_LUT(colors, lut, **NORMALIZED), sRGB(colors, decode=True), rtol=0, atol=1e-6)
        both = cu.make_3D_LUT(mix, 3)._replace(table_1D=lut.table_1D, range_1D=lut.range_1D)
        numpy.testing.assert_allclose(
            cu.apply_LUT(colors, both, **NORMALIZED), mix(sRGB(colors, decode=True)), rtol=0, atol=1e-6)
        self.assertEqual(cu.make_1D_LUT(lambda color: color, 2, 0, 12).range_1D, ((0, 0, 0), (12, 12, 12)))

    def test_wrong_files(self):
        """Test files that are damaged or not .cube files, and that the error names the file"""
        for text, message in (
                ("", "no LUT_1D_SIZE"), ("0 0 0\n1 1 1", "no LUT_1D_SIZE"), (ADOBE_3D[:-8], "8 lines"),
                (ADOBE_3D + "1 1 1\n", "8 lines"),
                (ADOBE_3D.replace("SIZE 2", "SIZE 1"), "2 to 256"), (ADOBE_3D.replace("SIZE 2", "SIZE 257"), "2 to 256"),
                (ADOBE_3D.replace("SIZE 2", "SIZE 2.5"), "whole number"), (ADOBE_3D.replace("SIZE 2", "SIZE two"), "numbers"),
                (ADOBE_3D.replace("SIZE 2", "SIZE"), "needs 1 numbers"), (ADOBE_3D.replace(".75", ".7x5"), "numbers"),
                (ADOBE_3D.replace(".75", "1e999"), "infinite"), ("DOMAIN_MIN 1 1 1\n" + ADOBE_3D, "lower to a higher"),
                ("DOMAIN_MIN 0 0\n" + ADOBE_3D, "needs 3 numbers"), ("LUT_1D_SIZE 1\n" + ADOBE_3D, "2 to 65536")):
            with self.subTest(message=message, text=text[:50]), self.assertRaisesRegex(ValueError, f"test.cube.*{message}"):
                cu.read_cube_file(self.write(text))
        with self.assertRaises(OSError):
            cu.read_cube_file("missing.cube")

    def test_errors(self):
        """Test wrong LUTs, options and functions"""
        table, curves = numpy.zeros((3, 3, 3, 3)), numpy.zeros((3, 3))
        path = self.write("")
        for lut, error in (
                ("film.cube", TypeError), (table, TypeError), (LUT(), ValueError), (LUT(table_3D=table.tolist()), TypeError),
                (LUT(table_3D=table[:2]), ValueError), (LUT(table_3D=curves), ValueError), (LUT(table_1D=table), ValueError),
                (LUT(table_1D=curves[:1]), ValueError), (LUT(table_1D=curves + numpy.nan), ValueError),
                (LUT(table_1D=curves, range_1D=((0, 0, 0), (1, 0, 1))), ValueError), (LUT(table_1D=numpy.array("a")), TypeError),
                (LUT(table_3D=table, range_3D=((0, 0), (1, 1))), ValueError)):
            with self.subTest(lut=str(lut)[:60]):
                with self.assertRaises(error):
                    cu.apply_LUT("ff8040", lut)
                with self.assertRaises(error):
                    cu.write_cube_file(path, lut)
        for lut in (*(LUT(table_3D=table, title=title) for title in ('A "look"', "caf\u00e9", "a" * 243, "two\nlines")),
                    LUT(curves, table, range_1D=((0, 0, 0), (1, 2, 1)))):
            with self.subTest(title=lut.title[:20]), self.assertRaises(ValueError):
                cu.write_cube_file(path, lut)
        self.assertEqual(path.read_bytes(), b"")
        with self.assertRaises(TypeError):
            cu.apply_LUT("ff8040", LUT(table_3D=table), interpolation="trilinear")
        for function, options, error in (
                ("saturate", {}, TypeError), (mix, {"steps": 1}, ValueError), (mix, {"steps": 257}, ValueError),
                (mix, {"steps": 5.0}, TypeError), (mix, {"lowest": 1}, ValueError), (cu.saturate, {"steps": 3}, ValueError),
                (partial(cu.saturate, output=RGBOut.ROUND), {"steps": 3}, ValueError),
                (lambda color: color[:2], {"steps": 3}, ValueError),
                (lambda color: numpy.asarray(color) + math.nan, {"steps": 3}, ValueError),
                (lambda color: 1 / 0, {"steps": 3}, ZeroDivisionError)):
            for make in (cu.make_3D_LUT, cu.make_1D_LUT):
                if options.get("steps") == 257 and make is cu.make_1D_LUT:
                    continue
                with self.subTest(make=make.__name__, options=options), self.assertRaises(error):
                    make(function, **options)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cu.read_cube_file(self.write(ADOBE_1D))
