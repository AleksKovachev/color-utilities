"""The helpers of the functions for whole images, where the place of each pixel matters"""
# pylint: disable=invalid-name
from collections.abc import Callable

import numpy
from numpy import ndarray

from . import arrays, inputs, outputs
from ..options import RGBOut
from ..types import TupleTriplet


def check_image(image: ndarray) -> None:
    """### Checks the type and the shape of an image. `read_image` checks its values.

    ### Args:
        `image` (ndarray): An array of the shape (rows, columns, 3)

    ### Raises:
        TypeError: If the image isn't a numpy array
        ValueError: If it has another shape, no pixels or a NaN. With a NaN, every pixel around it would be one too.
    """
    if not isinstance(image, ndarray):
        raise TypeError(f"image must be a numpy array, got {type(image).__name__}!")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have the shape (rows, columns, 3), got {image.shape}! "
                         "With transparency, use image[..., :3].")
    if not image.size:
        raise ValueError("image has no pixels!")
    if image.dtype.kind == "f" and numpy.isnan(image).any():
        raise ValueError("The values of an image can't be NaN!")


def read_image(image: ndarray, depth: int, to_space: Callable[[TupleTriplet], TupleTriplet] | None) -> ndarray:
    """### Checks the values of an image and converts them to the color space a function calculates in

    ### Args:
        `image` (ndarray): R, G, B of each pixel, as ints in range 0-(2^depth - 1) or floats in range 0-1
        `depth` (int): The bit depth of the image
        `to_space` (Callable | None): Converts R, G, B in range 0-1 to the color space. None keeps the values of \
            the image as they are, so ints stay exact.

    ### Returns:
        ndarray: The values of each pixel in the color space
    """
    def read(color: arrays.Channels) -> TupleTriplet:
        RGB = inputs.check_color(color, depth=depth, normalized=None if to_space is None else True)
        return RGB if to_space is None else to_space(RGB)

    # A float32 array would give float32 values, which are rounded
    return arrays.convert_array(read, image.astype(float) if image.dtype == numpy.float32 else image)


def format_image(
    values: ndarray,
    image: ndarray,
    depth: int,
    output: RGBOut,
    to_sRGB: Callable[[TupleTriplet], TupleTriplet] | None) -> ndarray:
    """### Converts the values that a function calculated from `read_image` to the output format

    ### Args:
        `values` (ndarray): The calculated values
        `image` (ndarray): The image that the function got
        `depth` (int): The bit depth of the image and the output
        `output` (RGBOut): The output format. Values outside the range are clamped.
        `to_sRGB` (Callable | None): Converts the values to R, G, B in range 0-1, or None if they're in the form of \
            the values of `image`

    ### Returns:
        ndarray: The new image, as float32 if `image` is and the output has floats
    """
    is_normalized = to_sRGB is not None or image.dtype.kind == "f"

    def write(color: arrays.Channels) -> ndarray:
        RGB = color if to_sRGB is None else to_sRGB(color)
        return outputs.return_RGB(RGB, output, depth=depth, normalized_input=is_normalized)

    result = arrays.convert_array(write, values)
    return result.astype(numpy.float32) if image.dtype == numpy.float32 and result.dtype.kind == "f" else result
