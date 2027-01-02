"""The math of the blurs, with no checks and no formatting

An image is an array of the shape (rows, columns, 3), with values in any color space whose values can be averaged. \
    Windows, strengths and centers are pairs of (rows, columns). An angle turns a window counterclockwise, in degrees.
"""
# pylint: disable=invalid-name
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from math import ceil, cos, hypot, radians, sin, sqrt
from typing import Final

import numpy
from numpy import ndarray

from ..options import EdgeMode

# The names that numpy.pad has for the edge modes
PAD_MODES: Final[dict[EdgeMode, str]] = {
    EdgeMode.DUPLICATE: "edge", EdgeMode.MIRROR: "symmetric", EdgeMode.WRAP: "wrap"}
# How many standard deviations a Gaussian reaches. The part left out changes an 8-bit value by less than 0.02.
GAUSSIAN_REACH: Final[int] = 4
# The weakest strength of a turned Gaussian. The centers of the pixels are too far apart for a thinner one.
MIN_TURNED_SIGMA: Final[float] = 0.5
# A pixel at the border of a window counts by the part of it that's inside, measured with this many points in each
# direction
POINTS: Final[int] = 16
# The rows of a block, for the blurs that calculate the image in blocks. Small blocks fit in the cache.
BLOCK_ROWS: Final[int] = 32
# The rows and columns of a block for `blur_zoom` and `blur_spin`, whose blocks differ in how far they move
PATH_BLOCK: Final[int] = 64


def blur_box(image: ndarray, size: tuple[int, int], angle: float, edge_mode: EdgeMode) -> ndarray:
    """### Returns the mean of the pixels in a window around each pixel

    ### Args:
        `image` (ndarray): The image
        `size` (tuple[int, int]): The rows and columns of the window, odd
        `angle` (float): How far the window is turned
        `edge_mode` (EdgeMode): The pixels beyond the edges of the image

    ### Returns:
        ndarray: The blurred image, as floats

    ### References:
        - OpenCV, boxFilter: https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html
    """
    rows, columns = size
    if angle % 90 != 0:
        half_rows, half_columns = rows / 2, columns / 2
        return _convolve(image, _get_window(
            size, angle, lambda u, v: (abs(u) <= half_columns) & (abs(v) <= half_rows)), edge_mode)
    if angle % 180 != 0:
        rows, columns = columns, rows

    # The mean of the rows and then of the columns is the mean of the window
    image = _extend(image, rows // 2, columns // 2, edge_mode)
    return _get_running_mean(_get_running_mean(image, rows, 0), columns, 1)


def blur_gaussian(image: ndarray, sigma: tuple[float, float], angle: float, edge_mode: EdgeMode) -> ndarray:
    """### Returns the mean of the pixels around each pixel, with the weights of a Gaussian curve

    ### Args:
        `image` (ndarray): The image
        `sigma` (tuple[float, float]): The standard deviations along the rows and the columns, 0 or more
        `angle` (float): How far the curve is turned
        `edge_mode` (EdgeMode): The pixels beyond the edges of the image

    ### Returns:
        ndarray: The blurred image, as floats

    ### References:
        - Filter Effects 1, feGaussianBlur: https://www.w3.org/TR/filter-effects-1/#feGaussianBlurElement
    """
    row_sigma, column_sigma = sigma
    if angle % 90 == 0:
        if angle % 180 != 0:
            row_sigma, column_sigma = column_sigma, row_sigma
        return _convolve(image, numpy.outer(_get_gaussian(row_sigma), _get_gaussian(column_sigma)), edge_mode)

    row_sigma, column_sigma = max(row_sigma, MIN_TURNED_SIGMA), max(column_sigma, MIN_TURNED_SIGMA)
    cosine, sine = cos(radians(angle)), sin(radians(angle))
    row_radius = ceil(GAUSSIAN_REACH * hypot(column_sigma * sine, row_sigma * cosine))
    column_radius = ceil(GAUSSIAN_REACH * hypot(column_sigma * cosine, row_sigma * sine))
    y = numpy.arange(-row_radius, row_radius + 1)[:, None]
    x = numpy.arange(-column_radius, column_radius + 1)
    # The distances along the turned axes: u along the columns and v along the rows
    u, v = x * cosine - y * sine, x * sine + y * cosine
    weights = numpy.exp(-((u / column_sigma) ** 2 + (v / row_sigma) ** 2) / 2)
    return _convolve(image, weights / weights.sum(), edge_mode)


def blur_disk(image: ndarray, size: tuple[int, int], angle: float, edge_mode: EdgeMode) -> ndarray:
    """### Returns the mean of the pixels in a circle or an ellipse around each pixel

    ### Args:
        `image` (ndarray): The image
        `size` (tuple[int, int]): The height and width of the ellipse, odd
        `angle` (float): How far the ellipse is turned
        `edge_mode` (EdgeMode): The pixels beyond the edges of the image

    ### Returns:
        ndarray: The blurred image, as floats

    ### References:
        - Wikipedia, Gaussian blur, the circular box blur: https://en.wikipedia.org/wiki/Gaussian_blur
    """
    half_rows, half_columns = size[0] / 2, size[1] / 2
    return _convolve(image, _get_window(
        size, angle, lambda u, v: (u / half_columns) ** 2 + (v / half_rows) ** 2 <= 1), edge_mode)


def blur_median(image: ndarray, size: tuple[int, int], edge_mode: EdgeMode, threads: int) -> ndarray:
    """### Returns the median of each of the 3 values in a window around each pixel

    ### Args:
        `image` (ndarray): The image
        `size` (tuple[int, int]): The rows and columns of the window, odd
        `edge_mode` (EdgeMode): The pixels beyond the edges of the image
        `threads` (int): How many blocks are calculated at the same time

    ### Returns:
        ndarray: The blurred image, in the type of `image`

    ### References:
        - OpenCV, medianBlur: https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html
    """
    rows, columns = size
    count = rows * columns
    extended = _extend(image, rows // 2, columns // 2, edge_mode)
    if image.dtype.kind in "iu":    # Small types are sorted much faster
        extended = extended.astype(numpy.min_scalar_type(int(extended.max())))

    def get_rows(start: int, stop: int) -> ndarray:
        windows = numpy.lib.stride_tricks.sliding_window_view(extended[start:stop + rows - 1], size, axis=(0, 1))
        windows = windows.reshape(*windows.shape[:3], count)
        return numpy.partition(windows, count // 2, axis=-1)[..., count // 2]

    return _fill_rows(numpy.empty_like(image), get_rows, threads)


def blur_bilateral(
    image: ndarray, size: tuple[int, int], tolerance: float, edge_mode: EdgeMode, threads: int) -> ndarray:
    """### Returns the mean of the pixels in a window around each pixel, where near pixels and similar colors count more

    ### Args:
        `image` (ndarray): The image
        `size` (tuple[int, int]): The rows and columns of the window, odd
        `tolerance` (float): The standard deviation of the color differences, in the units of the values, above 0
        `edge_mode` (EdgeMode): The pixels beyond the edges of the image
        `threads` (int): How many blocks are calculated at the same time

    ### Returns:
        ndarray: The blurred image, as floats

    ### References:
        - Tomasi and Manduchi, Bilateral Filtering for Gray and Color Images: \
            https://homepages.inf.ed.ac.uk/rbf/CVonline/LOCAL_COPIES/MANDUCHI1/Bilateral_Filtering.html
        - OpenCV, getGaussianKernel, the standard deviation for the size of a window: \
            https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html
    """
    rows, columns = size
    extended = _extend(image, rows // 2, columns // 2, edge_mode).astype(float)
    # The exponents of a Gaussian for the distance in each direction: d^2 / (2 * sigma^2), with OpenCV's
    # sigma = 0.3 * ((size - 1) / 2 - 1) + 0.8
    row_exponents, column_exponents = (
        [(i - count // 2) ** 2 / (2 * (0.3 * ((count - 1) / 2 - 1) + 0.8) ** 2) for i in range(count)]
        for count in size)
    width = image.shape[1]

    def get_rows(start: int, stop: int) -> ndarray:
        colors = extended[start + rows // 2:stop + rows // 2, columns // 2:columns // 2 + width]
        total, weight_sum = numpy.zeros(colors.shape), numpy.zeros((*colors.shape[:2], 1))
        for row, row_exponent in enumerate(row_exponents):
            for column, column_exponent in enumerate(column_exponents):
                neighbors = extended[start + row:stop + row, column:column + width]
                differences = neighbors - colors
                # w = exp(-(distance exponent) - (color difference)^2 / (2 * tolerance^2))
                exponents = numpy.einsum("...i,...i", differences, differences) / (2 * tolerance ** 2)
                weights = numpy.exp(-row_exponent - column_exponent - exponents)[..., None]
                total += neighbors * weights
                weight_sum += weights
        return total / weight_sum

    return _fill_rows(numpy.empty(image.shape), get_rows, threads)


def blur_kuwahara(image: ndarray, size: tuple[int, int], edge_mode: EdgeMode) -> ndarray:
    """### Returns the mean of the quarter of a window around each pixel whose colors differ the least

    The four quarters overlap in the middle row and the middle column, so the pixel itself is in each of them.

    ### Args:
        `image` (ndarray): The image
        `size` (tuple[int, int]): The rows and columns of the window, odd
        `edge_mode` (EdgeMode): The pixels beyond the edges of the image

    ### Returns:
        ndarray: The blurred image, as floats

    ### References:
        - Wikipedia, Kuwahara filter: https://en.wikipedia.org/wiki/Kuwahara_filter
    """
    height, width = image.shape[:2]
    row_radius, column_radius = size[0] // 2, size[1] // 2
    extended = _extend(image, row_radius, column_radius, edge_mode).astype(float)

    def get_means(values: ndarray) -> ndarray:
        """Returns the means of the windows of the size of a quarter"""
        return _get_running_mean(_get_running_mean(values, row_radius + 1, 0), column_radius + 1, 1)

    means = get_means(extended)
    # The sum of the variances of the 3 values: the mean of the squares minus the square of the mean
    variances = get_means((extended ** 2).sum(axis=-1, keepdims=True)) - (means ** 2).sum(axis=-1, keepdims=True)
    quarters = [(slice(row, row + height), slice(column, column + width))
                for row in (0, row_radius) for column in (0, column_radius)]
    result, lowest = means[quarters[0]], variances[quarters[0]]
    for quarter in quarters[1:]:
        is_lower = variances[quarter] < lowest
        result = numpy.where(is_lower, means[quarter], result)
        lowest = numpy.where(is_lower, variances[quarter], lowest)
    return result


def blur_zoom(
    image: ndarray, amount: float, center: tuple[float, float], edge_mode: EdgeMode, threads: int) -> ndarray:
    """### Returns the mean of the pixels along a line through each pixel toward the center

    ### Args:
        `image` (ndarray): The image
        `amount` (float): The length of the line, as a part of the distance from the center, 0 to 1
        `center` (tuple[float, float]): The center, 0 to 1 from the first row and column to the last ones
        `edge_mode` (EdgeMode): The pixels beyond the edges of the image
        `threads` (int): How many blocks are calculated at the same time

    ### Returns:
        ndarray: The blurred image, as floats
    """
    def move(y: ndarray, x: ndarray, part: float) -> tuple[ndarray, ndarray]:
        scale = 1 + part * amount
        return y * scale, x * scale

    return _blur_along_path(image, move, amount, center, edge_mode, threads)


def blur_spin(
    image: ndarray, angle: float, center: tuple[float, float], edge_mode: EdgeMode, threads: int) -> ndarray:
    """### Returns the mean of the pixels along an arc through each pixel around the center

    ### Args:
        `image` (ndarray): The image
        `angle` (float): The angle of the arc, 0 to 360
        `center` (tuple[float, float]): The center, 0 to 1 from the first row and column to the last ones
        `edge_mode` (EdgeMode): The pixels beyond the edges of the image
        `threads` (int): How many blocks are calculated at the same time

    ### Returns:
        ndarray: The blurred image, as floats
    """
    turn = radians(angle)

    def move(y: ndarray, x: ndarray, part: float) -> tuple[ndarray, ndarray]:
        cosine, sine = cos(part * turn), sin(part * turn)
        return y * cosine - x * sine, y * sine + x * cosine

    return _blur_along_path(image, move, turn, center, edge_mode, threads)


def _extend(image: ndarray, rows: int, columns: int, edge_mode: EdgeMode) -> ndarray:
    """Returns the image with more rows above and below it and more columns on both sides"""
    if not rows and not columns:
        return image
    return numpy.pad(image, ((rows, rows), (columns, columns), (0, 0)), mode=PAD_MODES[edge_mode])


def _get_running_mean(values: ndarray, count: int, axis: int) -> ndarray:
    """Returns the means of every `count` values in a row along an axis, which has `count` - 1 values less"""
    if count == 1:
        return values.astype(float)
    # The sum of a window is the difference of two running sums, so every size takes the same time
    values = numpy.moveaxis(values, axis, 0)
    sums = numpy.zeros((len(values) + 1, *values.shape[1:]))
    numpy.cumsum(values, axis=0, out=sums[1:])
    return numpy.moveaxis((sums[count:] - sums[:-count]) / count, 0, axis)


def _get_gaussian(sigma: float) -> ndarray:
    """Returns the weights of a Gaussian in one direction, whose sum is 1"""
    if sigma == 0:
        return numpy.ones(1)
    radius = ceil(GAUSSIAN_REACH * sigma)
    weights = numpy.exp(-(numpy.arange(-radius, radius + 1) / sigma) ** 2 / 2)
    return weights / weights.sum()


def _get_window(size: tuple[int, int], angle: float, is_inside: Callable[[ndarray, ndarray], ndarray]) -> ndarray:
    """### Returns the weights of a turned window, whose sum is 1: how much of each pixel is inside it

    ### Args:
        `size` (tuple[int, int]): The height and width of the window
        `angle` (float): How far the window is turned
        `is_inside` (Callable): Whether points are in the window, from their distances from its center along its width \
            and its height
    """
    cosine, sine = cos(radians(angle)), sin(radians(angle))
    half_rows, half_columns = size[0] / 2, size[1] / 2
    # The last pixel that the window can reach in each direction, whose near border is half a pixel before its center
    row_radius = ceil(half_columns * abs(sine) + half_rows * abs(cosine) - 0.5)
    column_radius = ceil(half_columns * abs(cosine) + half_rows * abs(sine) - 0.5)
    points = (numpy.arange(POINTS) + 0.5) / POINTS - 0.5
    x = (numpy.arange(-column_radius, column_radius + 1)[:, None] + points).ravel()
    weights = numpy.empty((2 * row_radius + 1, 2 * column_radius + 1))
    for index, row in enumerate(weights):
        y = (index - row_radius + points)[:, None]
        inside = is_inside(x * cosine - y * sine, x * sine + y * cosine)
        row[:] = inside.reshape(POINTS, -1, POINTS).mean(axis=(0, 2))
    return weights / weights.sum()


def _convolve(image: ndarray, weights: ndarray, edge_mode: EdgeMode) -> ndarray:
    """Returns the sum of the pixels around each pixel times their weights, which are the same in opposite directions"""
    if weights.size == 1:
        return image.astype(float)
    row_radius, column_radius = weights.shape[0] // 2, weights.shape[1] // 2
    extended = _extend(image, row_radius, column_radius, edge_mode)
    # With the Fourier transform, every size takes about the same time. Its rounding errors are as small as the ones
    # of a sum: about 15 digits stay exact.
    shape = tuple(_get_fast_length(count) for count in extended.shape[:2])
    spectrum = numpy.fft.rfft2(weights, shape)
    result = numpy.empty(image.shape)
    rows = slice(2 * row_radius, 2 * row_radius + image.shape[0])
    columns = slice(2 * column_radius, 2 * column_radius + image.shape[1])
    for channel in range(image.shape[2]):
        product = numpy.fft.rfft2(extended[..., channel], shape) * spectrum
        result[..., channel] = numpy.fft.irfft2(product, shape)[rows, columns]
    return result


def _get_fast_length(count: int) -> int:
    """Returns the next length with no prime factors above 5, which the Fourier transform is fastest with"""
    while True:
        rest = count
        for factor in (2, 3, 5):
            while rest % factor == 0:
                rest //= factor
        if rest == 1:
            return count
        count += 1


def _run_jobs(job: Callable, arguments: list[tuple], threads: int) -> None:
    """Calls a function with each of the arguments, in several threads if `threads` is above 1"""
    if threads == 1:
        for i in arguments:
            job(*i)
        return
    with ThreadPoolExecutor(threads) as pool:
        for result in [pool.submit(job, *i) for i in arguments]:
            result.result()


def _fill_rows(result: ndarray, get_rows: Callable[[int, int], ndarray], threads: int) -> ndarray:
    """Fills an array with the rows that a function gives for a first row and the row after the last one"""
    def fill(start: int, stop: int) -> None:
        result[start:stop] = get_rows(start, stop)

    count = len(result)
    _run_jobs(fill, [(i, min(i + BLOCK_ROWS, count)) for i in range(0, count, BLOCK_ROWS)], threads)
    return result


def _blur_along_path(
    image: ndarray,
    move: Callable[[ndarray, ndarray, float], tuple[ndarray, ndarray]],
    path_length: float,
    center: tuple[float, float],
    edge_mode: EdgeMode,
    threads: int) -> ndarray:
    """### Returns the mean of the colors along a path through each pixel

    ### Args:
        `image` (ndarray): The image
        `move` (Callable): Returns the positions on the paths of pixels, from the distances of the pixels from the \
            center (down and to the right) and the part of the path, -0.5 to 0.5, where 0 is the pixel itself
        `path_length` (float): The length of the path of a pixel, as a part of its distance from the center
        `center` (tuple[float, float]): The center, 0 to 1 from the first row and column to the last ones
        `edge_mode` (EdgeMode): The pixels beyond the edges of the image
        `threads` (int): How many blocks are calculated at the same time
    """
    height, width = image.shape[:2]
    center_row, center_column = center[0] * (height - 1), center[1] * (width - 1)
    farthest = hypot(max(center_row, height - 1 - center_row), max(center_column, width - 1 - center_column))
    # No point of a path is farther from its pixel than half the path, or the whole circle
    margin = ceil(farthest * min(path_length / 2, 2)) + 1
    extended = _extend(image, margin, margin, edge_mode).astype(float)
    line_length = extended.shape[1]
    pixels = extended.reshape(-1, image.shape[2])
    result = numpy.empty(image.shape)

    def fill(top: int, left: int) -> None:
        block = result[top:top + PATH_BLOCK, left:left + PATH_BLOCK]
        y = numpy.arange(top, top + block.shape[0])[:, None] - center_row
        x = numpy.arange(left, left + block.shape[1]) - center_column
        # At least one point for each pixel of the longest path in the block
        longest = path_length * sqrt(max(y[0, 0] ** 2, y[-1, 0] ** 2) + max(x[0] ** 2, x[-1] ** 2))
        count = max(1, ceil(longest))
        total = numpy.zeros(block.shape)
        for i in range(count):
            rows, columns = move(y, x, (i + 0.5) / count - 0.5)
            rows, columns = numpy.broadcast_arrays(rows + center_row + margin, columns + center_column + margin)
            first_rows, first_columns = rows.astype(int), columns.astype(int)
            row_part, column_part = (rows - first_rows)[..., None], (columns - first_columns)[..., None]
            # The color between the four pixels around the point
            index = first_rows * line_length + first_columns
            above = pixels.take(index, axis=0) * (1 - column_part) + pixels.take(index + 1, axis=0) * column_part
            index += line_length
            below = pixels.take(index, axis=0) * (1 - column_part) + pixels.take(index + 1, axis=0) * column_part
            total += above * (1 - row_part) + below * row_part
        block[...] = total / count

    _run_jobs(fill, [(top, left) for top in range(0, height, PATH_BLOCK) for left in range(0, width, PATH_BLOCK)],
              threads)
    return result
