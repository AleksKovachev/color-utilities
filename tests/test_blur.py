"""Tests for the `blur` module"""
# pylint: disable=invalid-name
import itertools
import math
import statistics
import unittest

import numpy

import color_utilities as cu
from color_utilities import EdgeMode, MixSpace, RGBOut, settings
from color_utilities._kernels import blur as blur_kernels

# The blurs with options that are quick and change the image
BLURS = (
    (cu.blur_box, {"rows": 3, "columns": 5}), (cu.blur_box, {"rows": 1, "columns": 5, "angle": 30}),
    (cu.blur_gaussian, {"row_sigma": 1, "column_sigma": 0.6}),
    (cu.blur_gaussian, {"row_sigma": 2, "column_sigma": 0, "angle": 20}), (cu.blur_disk, {"rows": 3, "columns": 7}),
    (cu.blur_median, {"rows": 3, "columns": 5}), (cu.blur_bilateral, {"rows": 5, "columns": 3, "tolerance": 0.2}),
    (cu.blur_kuwahara, {"rows": 5, "columns": 7}),
    (cu.blur_zoom, {"amount": 0.5}), (cu.blur_spin, {"angle": 40}))
# The spaces whose values can be averaged
SPACES = (MixSpace.SRGB, MixSpace.SRGB_LINEAR, MixSpace.LAB, MixSpace.OKLAB)
SIZES = ((1, 1), (3, 3), (3, 5), (5, 3), (1, 7), (9, 1), (5, 25))


def make_image(rows: int = 9, columns: int = 11) -> numpy.ndarray:
    """Returns an image of random colors"""
    return numpy.random.default_rng(rows * 100 + columns).random((rows, columns, 3))


def get_index(index: int, count: int, edge_mode: EdgeMode) -> int:
    """Returns the row or column that a position inside or outside an image of `count` rows or columns stands for"""
    if edge_mode is EdgeMode.DUPLICATE:
        return min(max(index, 0), count - 1)
    if edge_mode is EdgeMode.WRAP:
        return index % count
    index %= 2 * count
    return index if index < count else 2 * count - 1 - index


def get_windows(image: numpy.ndarray, size: tuple[int, int], edge_mode: EdgeMode):
    """Yields the position of each pixel and the window around it, an array of the shape (*size, 3)"""
    height, width = image.shape[:2]
    for row, column in numpy.ndindex(height, width):
        rows = [get_index(row + i - size[0] // 2, height, edge_mode) for i in range(size[0])]
        columns = [get_index(column + i - size[1] // 2, width, edge_mode) for i in range(size[1])]
        yield (row, column), image[numpy.ix_(rows, columns)]


class TestBlur(unittest.TestCase):
    """Tests for the blurs, mostly against their definitions, calculated for one pixel after the other"""

    def compare(self, function, get_color, window_size: tuple[int, int], **options) -> None:
        """Compares a blur with the colors that `get_color` gives for the windows, for every edge mode"""
        for edge_mode in EdgeMode:
            image = make_image()
            expected = numpy.empty(image.shape)
            for position, window in get_windows(image, window_size, edge_mode):
                expected[position] = get_color(window)
            with self.subTest(function=function.__name__, edge_mode=edge_mode, **options):
                result = function(image, **options, edge_mode=edge_mode, output=RGBOut.NORMALIZED)
                numpy.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)

    def test_edge_modes(self):
        """Test the pixels beyond the edges that the docstring of EdgeMode shows"""
        row = numpy.array([1, 2, 3, 4])[None, :, None]
        for edge_mode, expected in ((EdgeMode.DUPLICATE, [1, 1, 1, 1, 2, 3, 4, 4, 4, 4]),
                                    (EdgeMode.MIRROR, [3, 2, 1, 1, 2, 3, 4, 4, 3, 2]),
                                    (EdgeMode.WRAP, [2, 3, 4, 1, 2, 3, 4, 1, 2, 3])):
            # pylint: disable-next=protected-access
            result = blur_kernels._extend(row, 0, 3, edge_mode)
            self.assertEqual(result.ravel().tolist(), expected)

    def test_box(self):
        """Test the box blur: the mean of the window, also if it's larger than the image"""
        for size in SIZES:
            self.compare(cu.blur_box, lambda window: window.mean(axis=(0, 1)), size, rows=size[0],
                         columns=size[1])
        self.compare(cu.blur_box, lambda window: window.mean(axis=(0, 1)), (3, 3), rows=3)

    def test_gaussian(self):
        """Test the Gaussian blur against the formula of Filter Effects 1, with a strength for each direction"""
        for sigma in ((1, 1), (0.5, 2), (2, 0), (0, 0.75), (3.3, 0.4)):
            size = tuple(2 * math.ceil(4 * i) + 1 for i in sigma)
            weights = numpy.array([[
                math.exp(-(0 if sigma[0] == 0 else (row - size[0] // 2) ** 2 / (2 * sigma[0] ** 2))
                         - (0 if sigma[1] == 0 else (column - size[1] // 2) ** 2 / (2 * sigma[1] ** 2)))
                for column in range(size[1])] for row in range(size[0])])[..., None]
            self.compare(cu.blur_gaussian, lambda window, weights=weights: (window * weights).sum(axis=(0, 1)) / weights.sum(),
                         size, row_sigma=sigma[0], column_sigma=sigma[1])

    def test_median(self):
        """Test the median blur, and that it removes single wrong pixels"""
        for size in ((3, 3), (3, 5), (5, 1), (1, 1)):
            self.compare(cu.blur_median, lambda window: [statistics.median(window[..., i].ravel()) for i in range(3)],
                         size, rows=size[0], columns=size[1])
        image = numpy.full((9, 9, 3), (200, 100, 50), "uint8")
        noisy = image.copy()
        noisy[2, 3], noisy[6, 6], noisy[0, 0] = 255, 0, (0, 255, 0)
        self.assertEqual(cu.blur_median(noisy).tolist(), image.tolist())

    def test_bilateral(self):
        """Test the bilateral blur: the weights of the distance and of the color difference"""
        def get_color(window, tolerance):
            sigmas = [0.3 * ((i - 1) / 2 - 1) + 0.8 for i in window.shape[:2]]
            total, weight_sum = numpy.zeros(3), 0.0
            center = window[window.shape[0] // 2, window.shape[1] // 2]
            for row, column in numpy.ndindex(window.shape[:2]):
                distances = (row - window.shape[0] // 2) / sigmas[0], (column - window.shape[1] // 2) / sigmas[1]
                # As a part of the distance between black and white
                difference = math.dist(window[row, column], center) / math.sqrt(3)
                weight = math.exp(-(distances[0] ** 2 + distances[1] ** 2 + (difference / tolerance) ** 2) / 2)
                total += weight * window[row, column]
                weight_sum += weight
            return total / weight_sum

        for size, tolerance in (((3, 3), 0.1), ((3, 5), 0.3), ((5, 1), 1)):
            self.compare(cu.blur_bilateral, lambda window, tolerance=tolerance: get_color(window, tolerance), size,
                         rows=size[0], columns=size[1], tolerance=tolerance)
        # The border of two colors stays sharp, where a Gaussian blurs it
        image = numpy.zeros((5, 12, 3))
        image[:, 6:] = (1, 0.8, 0)
        for space in SPACES:
            result = cu.blur_bilateral(image, 5, space=space, output=RGBOut.NORMALIZED)
            numpy.testing.assert_allclose(result, image, rtol=0, atol=1e-4)
        self.assertGreater(abs(cu.blur_gaussian(image, 1, output=RGBOut.NORMALIZED) - image).max(), 0.2)

    def test_tolerance(self):
        """Test that the tolerance means the same for ints and floats, and is a part of the way from black to white \
            in every space"""
        image = numpy.zeros((1, 3, 3), int)
        image[0, 1] = 255
        distance_weight = math.exp(-1 / (2 * 0.8 ** 2))
        # Two black pixels beside a white one, at a difference of 1
        weight = 2 * distance_weight * math.exp(-1 / (2 * 0.5 ** 2))
        expected = 1 / (1 + weight)
        for colors in (image, image / 255):
            result = cu.blur_bilateral(colors, 1, 3, tolerance=0.5, output=RGBOut.NORMALIZED)
            self.assertAlmostEqual(result[0, 1, 0], expected, places=12)
        for space, convert in ((MixSpace.LAB, lambda color: cu.RGB_to_Lab(color, white=cu.Illuminant.CSS_D50)[0] / 100),
                               (MixSpace.OKLAB, lambda color: cu.RGB_to_Oklab(color)[0])):
            result = cu.blur_bilateral(image / 255, 1, 3, tolerance=0.5, space=space, output=RGBOut.NORMALIZED)
            self.assertAlmostEqual(convert(tuple(result[0, 1].tolist())), expected, places=4)

    def test_kuwahara(self):
        """Test the Kuwahara blur: the mean of the quarter of the window with the smallest variance"""
        def get_color(window):
            rows, columns = window.shape[0] // 2 + 1, window.shape[1] // 2 + 1
            quarters = [window[i, j] for i in (slice(rows), slice(rows - 1, None))
                        for j in (slice(columns), slice(columns - 1, None))]
            return min(quarters, key=lambda quarter: quarter.var(axis=(0, 1)).sum()).mean(axis=(0, 1))

        for size in ((3, 3), (5, 5), (3, 7), (7, 1)):
            self.compare(cu.blur_kuwahara, get_color, size, rows=size[0], columns=size[1])

    def test_disk(self):
        """Test the weights of the disk blur: the part of each pixel inside the ellipse, whose area is pi / 4 * N * M"""
        for size, angle in itertools.product(((3, 3), (9, 9), (5, 15), (31, 7)), (0, 30, 90, 135)):
            with self.subTest(size=size, angle=angle):
                half_rows, half_columns = size[0] / 2, size[1] / 2
                # pylint: disable-next=protected-access
                weights = blur_kernels._get_window(
                    size, angle, lambda u, v, a=half_columns, b=half_rows: (u / a) ** 2 + (v / b) ** 2 <= 1)
                self.assertAlmostEqual(weights.sum(), 1, places=12)
                numpy.testing.assert_allclose(weights, weights[::-1, ::-1], rtol=1e-9)
                # The pixel in the middle is completely inside, so its weight is 1 / area
                self.assertAlmostEqual(1 / weights.max() / (math.pi / 4 * size[0] * size[1]), 1, delta=0.01)
        point = numpy.zeros((11, 11, 3))
        point[5, 5] = 1
        result = cu.blur_disk(point, 7, output=RGBOut.NORMALIZED)[..., 0]
        self.assertAlmostEqual(result[5, 5], result[5, 7], places=12)
        self.assertAlmostEqual(result[2, 2], 0, places=12)

    def test_angle(self):
        """Test the angle: a quarter turn swaps the sizes, half a turn changes nothing, a turned image has a turned \
            blur, and the turn is counterclockwise"""
        image = make_image()
        for function, size in ((cu.blur_box, (3, 7)), (cu.blur_gaussian, (0.8, 2)), (cu.blur_disk, (3, 9))):
            with self.subTest(function=function.__name__):
                def blur(colors, angle, size=size, function=function):
                    return function(colors, *size, angle=angle, output=RGBOut.NORMALIZED)

                numpy.testing.assert_allclose(blur(image, 90), blur(image, 0, size[::-1]), rtol=0, atol=1e-12)
                numpy.testing.assert_allclose(blur(image, 180), blur(image, 0), rtol=0, atol=1e-12)
                numpy.testing.assert_allclose(blur(image, -60), blur(image, 120), rtol=0, atol=1e-12)
                for angle in (0, 25, 60):
                    numpy.testing.assert_allclose(
                        blur(numpy.rot90(image), angle + 90), numpy.rot90(blur(image, angle)), rtol=0, atol=1e-12)
                # Almost no turn gives almost the same
                self.assertLess(abs(blur(image, 1e-6) - blur(image, 0)).max(), 1e-3)

                point = numpy.zeros((15, 15, 3))
                point[7, 7] = 1
                result = blur(point, 30)[..., 0]
                self.assertGreater(result[5:7, 8:12].sum(), 2 * result[5:7, 3:7].sum())
        # A thin line at 45 degrees reaches the pixels on the diagonal
        result = cu.blur_box(point, 1, 9, angle=45, output=RGBOut.NORMALIZED)[..., 0]
        self.assertGreater(min(result[7 - i, 7 + i] for i in range(-2, 3)), 0.05)
        self.assertAlmostEqual(result.sum(), 1, places=12)

    def test_zoom_and_spin(self):
        """Test the zoom and the spin on images whose blur is known"""
        y, x = numpy.mgrid[-20:21, -20:21] / 50.0
        ramp = numpy.repeat((x + 0.5)[..., None], 3, axis=2)
        inside = (slice(12, 29),) * 2
        # Along a line, a value that grows evenly has the mean of its middle
        result = cu.blur_zoom(ramp, 0.6, output=RGBOut.NORMALIZED)
        numpy.testing.assert_allclose(result[inside], ramp[inside], rtol=0, atol=1e-12)
        # The mean of x along an arc of the angle t around the center is x * sin(t / 2) / (t / 2)
        for angle in (30, 90, 180):
            half = math.radians(angle) / 2
            result = cu.blur_spin(ramp, angle, output=RGBOut.NORMALIZED)[..., 0]
            numpy.testing.assert_allclose(result[inside] - 0.5, x[inside] * math.sin(half) / half, rtol=0, atol=2e-3)
        # Rings don't change when they spin
        rings = numpy.repeat((numpy.cos(numpy.hypot(x, y) * 15) / 2 + 0.5)[..., None], 3, axis=2)
        result = cu.blur_spin(rings, 60, output=RGBOut.NORMALIZED)
        self.assertLess(abs(result - rings)[inside].max(), 0.02)
        # The center stays sharp, also elsewhere
        image = make_image(21, 31)
        for center, pixel in (((0.5, 0.5), (10, 15)), ((0, 1), (0, 30)), ((0.25, 0.1), (5, 3))):
            for function in (cu.blur_zoom, cu.blur_spin):
                with self.subTest(function=function.__name__, center=center):
                    result = function(image, center_row=center[0], center_column=center[1], output=RGBOut.NORMALIZED)
                    if function is cu.blur_zoom:
                        numpy.testing.assert_allclose(result[pixel], image[pixel], rtol=0, atol=1e-12)
                    self.assertLess(abs(result[pixel] - image[pixel]).max(), 0.05)
                    self.assertGreater(abs(result - image).max(), 0.05)

    def test_edges_of_zoom_and_spin(self):
        """Test that the zoom and the spin take the pixels beyond the edges that the edge mode picks"""
        image = make_image(12, 16)
        # An image with the pixels around it gives the same as the edge mode
        for function, edge_mode in itertools.product((cu.blur_zoom, cu.blur_spin), EdgeMode):
            with self.subTest(function=function.__name__, edge_mode=edge_mode):
                # pylint: disable-next=protected-access
                extended = blur_kernels._extend(image, 12, 16, edge_mode)
                options = {"amount": 0.5} if function is cu.blur_zoom else {"angle": 30}
                expected = function(extended, **options, output=RGBOut.NORMALIZED)[12:24, 16:32]
                result = function(image, **options, edge_mode=edge_mode, output=RGBOut.NORMALIZED)
                # The number of points along a path depends on the block, which has longer paths in the larger image
                self.assertLess(abs(result - expected).max(), 0.05)

    def test_spaces(self):
        """Test the color spaces: in the middle of a window as large as the image, the box blur gives the mean color"""
        image = make_image(5, 7)
        for space in SPACES:
            for colors in (image, (image * 255).astype("uint8")):
                with self.subTest(space=space, type=colors.dtype):
                    result = cu.blur_box(colors, 5, 7, space=space, output=RGBOut.NORMALIZED)[2, 3]
                    expected = cu.get_mean_color(colors, space=space, output=RGBOut.NORMALIZED)
                    numpy.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)

    def test_one_color(self):
        """Test that an image of one color stays as it is, for every blur, space and edge mode"""
        image = numpy.full((8, 10, 3), (17, 130, 201), "uint8")
        for (function, options), space, edge_mode in itertools.product(BLURS, SPACES, EdgeMode):
            with self.subTest(function=function.__name__, space=space, edge_mode=edge_mode, **options):
                result = function(image, **options, space=space, edge_mode=edge_mode)
                self.assertEqual(result.tolist(), image.tolist())
                self.assertEqual(result.dtype, "uint8")

    def test_no_blur(self):
        """Test the options that leave the image as it is"""
        image = make_image()
        for function, options in ((cu.blur_box, {"rows": 1}), (cu.blur_gaussian, {"row_sigma": 0}), (cu.blur_disk, {"rows": 1}),
                                  (cu.blur_median, {"rows": 1}), (cu.blur_bilateral, {"rows": 1}),
                                  (cu.blur_kuwahara, {"rows": 1}), (cu.blur_zoom, {"amount": 0}), (cu.blur_spin, {"angle": 0})):
            with self.subTest(function=function.__name__):
                result = function(image, **options, output=RGBOut.NORMALIZED)
                numpy.testing.assert_allclose(result, image, rtol=0, atol=1e-14)

    def test_types(self):
        """Test the types of the images and the outputs, and that the image itself isn't changed"""
        image = make_image()
        codes = (image * 255).round().astype("uint8")
        deep = (image * 65535).round().astype("uint16")
        for function, options in BLURS:
            with self.subTest(function=function.__name__, **options):
                copies = codes.copy(), deep.copy(), image.copy()
                result = function(codes, **options)
                self.assertEqual((result.dtype, result.shape), ("uint8", image.shape))
                normalized = function(codes, **options, output=RGBOut.NORMALIZED)
                self.assertEqual(result.tolist(), cu.blur_box(normalized, 1).tolist())
                self.assertEqual(function(codes, **options, output=RGBOut.HEXP).tolist(), cu.RGB_to_Hex(result).tolist())
                result = function(deep, **options, depth=16)
                self.assertEqual(result.dtype, "uint16")
                expected = function(image, **options, output=RGBOut.NORMALIZED)
                numpy.testing.assert_allclose(result / 65535, expected, rtol=0, atol=2e-5)
                single = function(image.astype("float32"), **options, output=RGBOut.NORMALIZED)
                self.assertEqual(single.dtype, "float32")
                numpy.testing.assert_allclose(single, expected, rtol=0, atol=1e-6)
                for before, after in zip(copies, (codes, deep, image)):
                    self.assertTrue((before == after).all())

    def test_threads(self):
        """Test that several threads give the same image"""
        image = make_image(70, 130)
        for function, options in BLURS:
            with self.subTest(function=function.__name__, **options):
                expected = function(image, **options, output=RGBOut.NORMALIZED)
                with settings(threads=3):
                    result = function(image, **options, output=RGBOut.NORMALIZED)
                self.assertTrue((result == expected).all())

    def test_errors(self):
        """Test the errors for wrong images and options"""
        image = make_image()
        wrong_value, with_nan = image.copy(), image.copy()
        wrong_value[2, 3, 1], with_nan[2, 3, 1] = 1.5, math.nan
        for function, options in BLURS:
            for colors, error in ((image.tolist(), TypeError), ("ff8040", TypeError), (image[0], ValueError),
                                  (numpy.zeros((4, 4, 4)), ValueError), (numpy.zeros((0, 4, 3)), ValueError),
                                  (with_nan, ValueError)):
                with self.subTest(function=function.__name__, type=type(colors)), self.assertRaises(error):
                    function(colors, **options)
            with self.subTest(function=function.__name__), settings(allow_nan=True), self.assertRaises(ValueError):
                function(with_nan, **options)
            with self.subTest(function=function.__name__), self.assertRaisesRegex(ValueError, r"\(2, 3\)"):
                function(wrong_value, **options)
            for wrong, error in (({"space": "lab"}, TypeError), ({"space": MixSpace.LCHAB}, ValueError),
                                 ({"space": MixSpace.OKLCH}, ValueError), ({"edge_mode": "wrap"}, TypeError),
                                 ({"depth": 0}, ValueError), ({"output": "hex"}, TypeError)):
                with self.subTest(function=function.__name__, wrong=wrong), self.assertRaises(error):
                    function(image, **options, **wrong)
        for function in (cu.blur_box, cu.blur_disk, cu.blur_median, cu.blur_bilateral, cu.blur_kuwahara):
            for count, error in ((4, ValueError), (0, ValueError), (-3, ValueError), (3.0, TypeError), ("3", TypeError),
                                 (True, TypeError), ((3, 5), TypeError)):
                with self.subTest(function=function.__name__, count=count):
                    with self.assertRaises(error):
                        function(image, count)
                    with self.assertRaises(error):
                        function(image, 3, count)
            with self.subTest(function=function.__name__), self.assertRaises(TypeError):
                function(image, None)
        for function, wrong, error in (
                (cu.blur_gaussian, {"row_sigma": -1}, ValueError), (cu.blur_gaussian, {"column_sigma": math.inf}, ValueError),
                (cu.blur_gaussian, {"column_sigma": -1}, ValueError), (cu.blur_gaussian, {"row_sigma": "2"}, TypeError),
                (cu.blur_gaussian, {"row_sigma": (7, 1)}, TypeError), (cu.blur_gaussian, {"angle": "left"}, TypeError),
                (cu.blur_box, {"angle": math.nan}, ValueError), (cu.blur_disk, {"angle": None}, TypeError),
                (cu.blur_bilateral, {"tolerance": 0}, ValueError), (cu.blur_bilateral, {"tolerance": "0.1"}, TypeError),
                (cu.blur_zoom, {"amount": 1.5}, ValueError), (cu.blur_zoom, {"amount": -0.1}, ValueError),
                (cu.blur_zoom, {"center_column": 2}, ValueError), (cu.blur_zoom, {"center_row": "middle"}, TypeError),
                (cu.blur_spin, {"angle": 361}, ValueError), (cu.blur_spin, {"center_row": -0.1}, ValueError)):
            with self.subTest(function=function.__name__, wrong=wrong), self.assertRaises(error):
                function(image, **wrong)
