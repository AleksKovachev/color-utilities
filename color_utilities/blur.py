"""Blurs for whole images, as numpy arrays of sRGB colors

`blur_box`, `blur_gaussian` and `blur_disk` blur everything, more in one direction if asked to. `blur_median`, \
    `blur_bilateral` and `blur_kuwahara` keep the edges of things. `blur_zoom` and `blur_spin` blur around a center.
"""
# pylint: disable=invalid-name
from collections.abc import Callable
from functools import partial
from math import inf, sqrt
from typing import Final

from numpy import ndarray

from ._internal import images, inputs
from ._kernels import blur as blur_kernels
from ._kernels import mixing as mixing_kernels
from .options import EdgeMode, Gamut, GamutMapping, MixSpace, RGBOut
from .settings import settings

__all__ = [
    "blur_box", "blur_gaussian", "blur_disk", "blur_median", "blur_bilateral", "blur_kuwahara", "blur_zoom",
    "blur_spin"]

# The distance between black and white in each space, with R, G, B in range 0-1. The spaces with a hue aren't here.
_BLACK_TO_WHITE: Final[dict[MixSpace, float]] = {
    MixSpace.SRGB: sqrt(3), MixSpace.SRGB_LINEAR: sqrt(3), MixSpace.LAB: 100, MixSpace.OKLAB: 1}


def blur_box(
    image: ndarray,
    rows: int = 5,
    columns: int | None = None,
    angle: int | float = 0,
    depth: int = 8,
    space = MixSpace.SRGB,
    edge_mode = EdgeMode.DUPLICATE,
    output = RGBOut.ROUND) -> ndarray:
    """### Blurs an image: each pixel gets the mean of the pixels in a window around it

    The simplest and fastest blur. A window that isn't square blurs more in one direction. With 1 row and 25 \
        columns, it gives the blur of a motion, and `angle` sets the direction.

    ### Args:
        `image` (ndarray): R, G, B of each pixel, an array of the shape (rows, columns, 3) with ints in range 0-255 \
            or floats in range 0-1
        `rows` (int, optional): The height of the window in pixels, odd, so it has a pixel in its middle. Defaults \
            to 5.
        `columns` (int | None, optional): The width, odd too. None makes the window square. Defaults to None.
        `angle` (int | float, optional): Turns the window counterclockwise, in degrees. Defaults to 0.
        `depth` (int): The bit depth of the image and the output, with ints in range 0-(2^depth - 1). Defaults to \
            8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the colors are averaged in, see `MixSpace`. LCHAB and OKLCH \
            aren't possible, since a hue can't be averaged like the other values. Defaults to SRGB, the \
            gamma-encoded values as they are.
        `edge_mode` (EdgeMode, optional): The pixels beyond the edges of the image, see `EdgeMode`. Defaults to \
            DUPLICATE, the nearest pixel.
        `output` (RGBOut, optional): The output format, see `RGBOut`. Defaults to ROUND.

    ### Raises:
        TypeError: If `image` isn't a numpy array, `rows` or `columns` isn't an int, `angle` isn't a number, or \
            `space` or `edge_mode` isn't a member of its enum
        ValueError: If `image` has another shape or a value outside its range, `rows` or `columns` isn't odd or is \
            below 1, or `space` has a hue

    ### Returns:
        ndarray: The blurred image, in the shape of `image`

    ### References:
        - OpenCV, boxFilter: https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html
    """
    images.check_image(image)
    size = inputs.check_window_size(rows, columns)
    angle, = inputs.check_numbers((angle,), 1, "angle")

    def blur(values: ndarray) -> ndarray:
        return blur_kernels.blur_box(values, size, angle, edge_mode)

    return _blur_image(image, blur, depth, space, edge_mode, output)


def blur_gaussian(
    image: ndarray,
    row_sigma: float = 2,
    column_sigma: float | None = None,
    angle: int | float = 0,
    depth: int = 8,
    space = MixSpace.SRGB,
    edge_mode = EdgeMode.DUPLICATE,
    output = RGBOut.ROUND) -> ndarray:
    """### Blurs an image softly: each pixel gets the mean of the pixels around it, and nearer ones count more

    The most common blur, and the one of the CSS function blur(). The weights follow a Gaussian curve, so there are \
        no hard borders as with a window.

    ### Args:
        `image` (ndarray): R, G, B of each pixel, an array of the shape (rows, columns, 3) with ints in range 0-255 \
            or floats in range 0-1
        `row_sigma` (float, optional): How strong the blur is up and down, across the rows: the standard deviation \
            of the curve in pixels, 0 or more. The blur reaches 4 times as far, and 0 leaves the direction sharp. \
            Defaults to 2.
        `column_sigma` (float | None, optional): The same sideways, across the columns. None takes `row_sigma`. \
            Defaults to None.
        `angle` (int | float, optional): Turns the curve counterclockwise, in degrees. With a turn that isn't a \
            quarter, strengths below 0.5 count as 0.5. Defaults to 0.
        `depth` (int): The bit depth of the image and the output, with ints in range 0-(2^depth - 1). Defaults to \
            8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the colors are averaged in, see `MixSpace`. LCHAB and OKLCH \
            aren't possible, since a hue can't be averaged like the other values. Defaults to SRGB, the \
            gamma-encoded values as they are.
        `edge_mode` (EdgeMode, optional): The pixels beyond the edges of the image, see `EdgeMode`. Defaults to \
            DUPLICATE, the nearest pixel.
        `output` (RGBOut, optional): The output format, see `RGBOut`. Defaults to ROUND.

    ### Raises:
        TypeError: If `image` isn't a numpy array, a strength or `angle` isn't a number, or `space` or `edge_mode` \
            isn't a member of its enum
        ValueError: If `image` has another shape or a value outside its range, a strength is below 0, or `space` has \
            a hue

    ### Returns:
        ndarray: The blurred image, in the shape of `image`

    ### References:
        - Filter Effects 1, feGaussianBlur: https://www.w3.org/TR/filter-effects-1/#feGaussianBlurElement
    """
    images.check_image(image)
    sigma = inputs.check_numbers(
        (row_sigma, row_sigma if column_sigma is None else column_sigma), 2, "row_sigma, column_sigma")
    inputs.check_limits(sigma, ((0, inf),) * 2, ("row_sigma", "column_sigma"))
    angle, = inputs.check_numbers((angle,), 1, "angle")

    def blur(values: ndarray) -> ndarray:
        return blur_kernels.blur_gaussian(values, sigma, angle, edge_mode)

    return _blur_image(image, blur, depth, space, edge_mode, output)


def blur_disk(
    image: ndarray,
    rows: int = 9,
    columns: int | None = None,
    angle: int | float = 0,
    depth: int = 8,
    space = MixSpace.SRGB,
    edge_mode = EdgeMode.DUPLICATE,
    output = RGBOut.ROUND) -> ndarray:
    """### Blurs an image like a lens that is out of focus: each pixel gets the mean of the pixels in a circle around it

    Small bright points become disks. Another width than height gives an ellipse, as some film lenses do.

    ### Args:
        `image` (ndarray): R, G, B of each pixel, an array of the shape (rows, columns, 3) with ints in range 0-255 \
            or floats in range 0-1
        `rows` (int, optional): The height of the circle in pixels, odd, so it has a pixel in its middle. Defaults \
            to 9.
        `columns` (int | None, optional): The width, odd too. None makes it as wide as high. Defaults to None.
        `angle` (int | float, optional): Turns the ellipse counterclockwise, in degrees. Defaults to 0.
        `depth` (int): The bit depth of the image and the output, with ints in range 0-(2^depth - 1). Defaults to \
            8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the colors are averaged in, see `MixSpace`. LCHAB and OKLCH \
            aren't possible, since a hue can't be averaged like the other values. Defaults to SRGB, the \
            gamma-encoded values as they are.
        `edge_mode` (EdgeMode, optional): The pixels beyond the edges of the image, see `EdgeMode`. Defaults to \
            DUPLICATE, the nearest pixel.
        `output` (RGBOut, optional): The output format, see `RGBOut`. Defaults to ROUND.

    ### Raises:
        TypeError: If `image` isn't a numpy array, `rows` or `columns` isn't an int, `angle` isn't a number, or \
            `space` or `edge_mode` isn't a member of its enum
        ValueError: If `image` has another shape or a value outside its range, `rows` or `columns` isn't odd or is \
            below 1, or `space` has a hue

    ### Returns:
        ndarray: The blurred image, in the shape of `image`

    ### References:
        - Wikipedia, Gaussian blur, the circular box blur: https://en.wikipedia.org/wiki/Gaussian_blur
    """
    images.check_image(image)
    size = inputs.check_window_size(rows, columns)
    angle, = inputs.check_numbers((angle,), 1, "angle")

    def blur(values: ndarray) -> ndarray:
        return blur_kernels.blur_disk(values, size, angle, edge_mode)

    return _blur_image(image, blur, depth, space, edge_mode, output)


def blur_median(
    image: ndarray,
    rows: int = 3,
    columns: int | None = None,
    depth: int = 8,
    space = MixSpace.SRGB,
    edge_mode = EdgeMode.DUPLICATE,
    output = RGBOut.ROUND) -> ndarray:
    """### Removes the noise of an image: each pixel gets the middle values of the pixels in a window around it

    It keeps the edges of things sharp, and removes single wrong pixels completely, where a mean would only spread \
        them. The middle value is found for each of the 3 values of a color alone, so a new color can come out. \
        Large windows take long.

    ### Args:
        `image` (ndarray): R, G, B of each pixel, an array of the shape (rows, columns, 3) with ints in range 0-255 \
            or floats in range 0-1
        `rows` (int, optional): The height of the window in pixels, odd, so it has a pixel in its middle. Defaults \
            to 3.
        `columns` (int | None, optional): The width, odd too. None makes the window square. Defaults to None.
        `depth` (int): The bit depth of the image and the output, with ints in range 0-(2^depth - 1). Defaults to \
            8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the colors are compared in, see `MixSpace`. LCHAB and OKLCH \
            aren't possible, since a hue can't be averaged like the other values. Defaults to SRGB, the \
            gamma-encoded values as they are.
        `edge_mode` (EdgeMode, optional): The pixels beyond the edges of the image, see `EdgeMode`. Defaults to \
            DUPLICATE, the nearest pixel.
        `output` (RGBOut, optional): The output format, see `RGBOut`. Defaults to ROUND.

    ### Raises:
        TypeError: If `image` isn't a numpy array, `rows` or `columns` isn't an int, or `space` or `edge_mode` isn't \
            a member of its enum
        ValueError: If `image` has another shape or a value outside its range, `rows` or `columns` isn't odd or is \
            below 1, or `space` has a hue

    ### Returns:
        ndarray: The blurred image, in the shape of `image`

    ### References:
        - OpenCV, medianBlur: https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html
    """
    images.check_image(image)
    size = inputs.check_window_size(rows, columns)

    def blur(values: ndarray) -> ndarray:
        return blur_kernels.blur_median(values, size, edge_mode, settings.threads)

    return _blur_image(image, blur, depth, space, edge_mode, output)


def blur_bilateral(
    image: ndarray,
    rows: int = 5,
    columns: int | None = None,
    tolerance: float = 0.1,
    depth: int = 8,
    space = MixSpace.SRGB,
    edge_mode = EdgeMode.DUPLICATE,
    output = RGBOut.ROUND) -> ndarray:
    """### Smooths the surfaces of an image and keeps its edges: in the mean of a window, similar colors count more

    Nearer pixels count more too, as in `blur_gaussian`. Large windows take long. For colors, the authors of the \
        blur recommend L*a*b*, whose distances are closer to the differences that are seen.

    ### Args:
        `image` (ndarray): R, G, B of each pixel, an array of the shape (rows, columns, 3) with ints in range 0-255 \
            or floats in range 0-1
        `rows` (int, optional): The height of the window in pixels, odd, so it has a pixel in its middle. Defaults \
            to 5.
        `columns` (int | None, optional): The width, odd too. None makes the window square. Defaults to None.
        `tolerance` (float, optional): How different a color can be and still count, as a part of the difference \
            between black and white, above 0. At this difference, it counts 0.6 times as much as the same color. \
            Defaults to 0.1.
        `depth` (int): The bit depth of the image and the output, with ints in range 0-(2^depth - 1). Defaults to \
            8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the colors are compared and averaged in, see `MixSpace`. LCHAB \
            and OKLCH aren't possible, since a hue can't be averaged like the other values. Defaults to SRGB, the \
            gamma-encoded values as they are.
        `edge_mode` (EdgeMode, optional): The pixels beyond the edges of the image, see `EdgeMode`. Defaults to \
            DUPLICATE, the nearest pixel.
        `output` (RGBOut, optional): The output format, see `RGBOut`. Defaults to ROUND.

    ### Raises:
        TypeError: If `image` isn't a numpy array, `rows` or `columns` isn't an int, `tolerance` isn't a number, or \
            `space` or `edge_mode` isn't a member of its enum
        ValueError: If `image` has another shape or a value outside its range, `rows` or `columns` isn't odd or is \
            below 1, `tolerance` isn't above 0, or `space` has a hue

    ### Returns:
        ndarray: The blurred image, in the shape of `image`

    ### References:
        - Tomasi and Manduchi, Bilateral Filtering for Gray and Color Images: \
            https://homepages.inf.ed.ac.uk/rbf/CVonline/LOCAL_COPIES/MANDUCHI1/Bilateral_Filtering.html
    """
    images.check_image(image)
    size = inputs.check_window_size(rows, columns)
    tolerance, = inputs.check_numbers((tolerance,), 1, "tolerance")
    if tolerance <= 0:
        raise ValueError(f"tolerance must be above 0, got {tolerance}!")

    def blur(values: ndarray) -> ndarray:
        scale = (2 ** depth) - 1 if values.dtype.kind == "i" else 1
        return blur_kernels.blur_bilateral(
            values, size, tolerance * _BLACK_TO_WHITE[space] * scale, edge_mode, settings.threads)

    return _blur_image(image, blur, depth, space, edge_mode, output)


def blur_kuwahara(
    image: ndarray,
    rows: int = 9,
    columns: int | None = None,
    depth: int = 8,
    space = MixSpace.SRGB,
    edge_mode = EdgeMode.DUPLICATE,
    output = RGBOut.ROUND) -> ndarray:
    """### Makes an image look painted: each pixel gets the mean of the most even quarter of a window around it

    Of the 4 quarters of the window, the one whose colors differ the least is used, so edges stay sharp and details \
        become patches of one color.

    ### Args:
        `image` (ndarray): R, G, B of each pixel, an array of the shape (rows, columns, 3) with ints in range 0-255 \
            or floats in range 0-1
        `rows` (int, optional): The height of the window in pixels, odd, so it has a pixel in its middle. Defaults \
            to 9.
        `columns` (int | None, optional): The width, odd too. None makes the window square. Defaults to None.
        `depth` (int): The bit depth of the image and the output, with ints in range 0-(2^depth - 1). Defaults to \
            8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the colors are compared and averaged in, see `MixSpace`. LCHAB \
            and OKLCH aren't possible, since a hue can't be averaged like the other values. Defaults to SRGB, the \
            gamma-encoded values as they are.
        `edge_mode` (EdgeMode, optional): The pixels beyond the edges of the image, see `EdgeMode`. Defaults to \
            DUPLICATE, the nearest pixel.
        `output` (RGBOut, optional): The output format, see `RGBOut`. Defaults to ROUND.

    ### Raises:
        TypeError: If `image` isn't a numpy array, `rows` or `columns` isn't an int, or `space` or `edge_mode` isn't \
            a member of its enum
        ValueError: If `image` has another shape or a value outside its range, `rows` or `columns` isn't odd or is \
            below 1, or `space` has a hue

    ### Returns:
        ndarray: The blurred image, in the shape of `image`

    ### References:
        - Wikipedia, Kuwahara filter: https://en.wikipedia.org/wiki/Kuwahara_filter
    """
    images.check_image(image)
    size = inputs.check_window_size(rows, columns)

    def blur(values: ndarray) -> ndarray:
        return blur_kernels.blur_kuwahara(values, size, edge_mode)

    return _blur_image(image, blur, depth, space, edge_mode, output)


def blur_zoom(
    image: ndarray,
    amount: float = 0.1,
    center_row: float = 0.5,
    center_column: float = 0.5,
    depth: int = 8,
    space = MixSpace.SRGB,
    edge_mode = EdgeMode.DUPLICATE,
    output = RGBOut.ROUND) -> ndarray:
    """### Blurs an image like a camera that zooms: each pixel gets the mean of a line toward the center

    The center stays sharp, and the blur grows with the distance from it. Large amounts take long.

    ### Args:
        `image` (ndarray): R, G, B of each pixel, an array of the shape (rows, columns, 3) with ints in range 0-255 \
            or floats in range 0-1
        `amount` (float, optional): The length of the line, as a part of the distance from the center, 0 to 1. \
            Defaults to 0.1.
        `center_row` (float, optional): The row of the center, from 0 at the first to 1 at the last one. Defaults to \
            0.5, the middle.
        `center_column` (float, optional): The same for the column. Defaults to 0.5, the middle.
        `depth` (int): The bit depth of the image and the output, with ints in range 0-(2^depth - 1). Defaults to \
            8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the colors are averaged in, see `MixSpace`. LCHAB and OKLCH \
            aren't possible, since a hue can't be averaged like the other values. Defaults to SRGB, the \
            gamma-encoded values as they are.
        `edge_mode` (EdgeMode, optional): The pixels beyond the edges of the image, see `EdgeMode`. Defaults to \
            DUPLICATE, the nearest pixel.
        `output` (RGBOut, optional): The output format, see `RGBOut`. Defaults to ROUND.

    ### Raises:
        TypeError: If `image` isn't a numpy array, `amount` or the center isn't a number, or `space` or `edge_mode` \
            isn't a member of its enum
        ValueError: If `image` has another shape or a value outside its range, `amount` or the center is outside \
            0-1, or `space` has a hue

    ### Returns:
        ndarray: The blurred image, in the shape of `image`
    """
    images.check_image(image)
    amount, *center = inputs.check_numbers(
        (amount, center_row, center_column), 3, "amount, center_row, center_column")
    inputs.check_limits((amount, *center), ((0, 1),) * 3, ("amount", "center_row", "center_column"))

    def blur(values: ndarray) -> ndarray:
        return blur_kernels.blur_zoom(values, amount, tuple(center), edge_mode, settings.threads)

    return _blur_image(image, blur, depth, space, edge_mode, output)


def blur_spin(
    image: ndarray,
    angle: int | float = 5,
    center_row: float = 0.5,
    center_column: float = 0.5,
    depth: int = 8,
    space = MixSpace.SRGB,
    edge_mode = EdgeMode.DUPLICATE,
    output = RGBOut.ROUND) -> ndarray:
    """### Blurs an image like a camera that turns: each pixel gets the mean of an arc around the center

    The center stays sharp, and the blur grows with the distance from it. Large angles take long.

    ### Args:
        `image` (ndarray): R, G, B of each pixel, an array of the shape (rows, columns, 3) with ints in range 0-255 \
            or floats in range 0-1
        `angle` (int | float, optional): The angle of the arc in degrees, 0 to 360. Defaults to 5.
        `center_row` (float, optional): The row of the center, from 0 at the first to 1 at the last one. Defaults to \
            0.5, the middle.
        `center_column` (float, optional): The same for the column. Defaults to 0.5, the middle.
        `depth` (int): The bit depth of the image and the output, with ints in range 0-(2^depth - 1). Defaults to \
            8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the colors are averaged in, see `MixSpace`. LCHAB and OKLCH \
            aren't possible, since a hue can't be averaged like the other values. Defaults to SRGB, the \
            gamma-encoded values as they are.
        `edge_mode` (EdgeMode, optional): The pixels beyond the edges of the image, see `EdgeMode`. Defaults to \
            DUPLICATE, the nearest pixel.
        `output` (RGBOut, optional): The output format, see `RGBOut`. Defaults to ROUND.

    ### Raises:
        TypeError: If `image` isn't a numpy array, `angle` or the center isn't a number, or `space` or `edge_mode` \
            isn't a member of its enum
        ValueError: If `image` has another shape or a value outside its range, `angle` is outside 0-360, the center \
            is outside 0-1, or `space` has a hue

    ### Returns:
        ndarray: The blurred image, in the shape of `image`
    """
    images.check_image(image)
    angle, *center = inputs.check_numbers((angle, center_row, center_column), 3, "angle, center_row, center_column")
    inputs.check_limits((angle, *center), ((0, 360), (0, 1), (0, 1)), ("angle", "center_row", "center_column"))

    def blur(values: ndarray) -> ndarray:
        return blur_kernels.blur_spin(values, angle, tuple(center), edge_mode, settings.threads)

    return _blur_image(image, blur, depth, space, edge_mode, output)


def _blur_image(
    image: ndarray,
    blur: Callable[[ndarray], ndarray],
    depth: int,
    space: MixSpace,
    edge_mode: EdgeMode,
    output: RGBOut) -> ndarray:
    """Returns an image that `blur` blurred in `space`, in the output format"""
    if not isinstance(space, MixSpace):
        raise TypeError("space must be a MixSpace member!")
    if space not in _BLACK_TO_WHITE:
        raise ValueError(f"{space.name} has a hue, which can't be averaged like the other values. Use LAB or OKLAB!")
    if not isinstance(edge_mode, EdgeMode):
        raise TypeError("edge_mode must be an EdgeMode member!")

    to_space = to_sRGB = None
    if space != MixSpace.SRGB:
        to_space = partial(mixing_kernels.sRGB_to_space, space=space, matrix_source=settings.matrix_source)
        # A mean in L*a*b* or Oklab can be a little outside the sRGB gamut, and is clipped
        to_sRGB = partial(mixing_kernels.space_to_sRGB, space=space, gamut=Gamut.CLIP,
                          mapping=GamutMapping.BINARY_SEARCH, matrix_source=settings.matrix_source)
    values = blur(images.read_image(image, depth, to_space))
    return images.format_image(values, image, depth, output, to_sRGB)
