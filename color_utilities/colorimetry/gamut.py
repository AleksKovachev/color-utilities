"""The gamuts of the RGB color spaces: checks, mapping and the largest chroma"""
# pylint: disable=invalid-name, unpacking-non-sequence
from functools import partial
from math import radians

import numpy
from numpy import ndarray

from .._internal import arrays, inputs, numeric, outputs
from .._kernels import colorimetry as colorimetry_kernels
from .._kernels import gamut as gamut_kernels
from .._kernels.transfer_functions import checks
from ..data.color_spaces import COLOR_SPACES as CS
from ..options import Adaptation, ColorSpace, Gamut, GamutMapping, Illuminant, Observer, RGBOut
from ..settings import settings
from ..types import HexOrTuple, NumericColor, Triplet

__all__ = ["is_in_gamut", "map_into_gamut", "get_max_chroma"]


def is_in_gamut(
    *XYZ: NumericColor,
    big_float: bool = True,
    white: Illuminant | Triplet = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    options: dict | None = None) -> bool | ndarray:
    """### Checks whether an XYZ color is inside the gamut of an RGB color space

    #### Inside means what `Gamut.CLIP` leaves unchanged: linear values from the color space's \
        lowest one up (0 for most, -0.5 for scRGB), encoded inside 0-1. Float noise up to 1e-12 \
        counts as inside: a white that comes back from XYZ with R = 1.0000000000000004 is inside.

    ### Args:
        `XYZ` (NumericColor): XYZ value in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) \
            or list/tuple containing the same, or a numpy array of many colors, such as an image, \
            which gives an array with one value for each color
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `white` (Illuminant | Triplet, optional): The white of the input XYZ color, see `Illuminant`. Defaults to D65.
        `observer` (Observer, optional): The observer of the input XYZ color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used between whites. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The RGB color space. List available in the \
            ColorSpace enum in `options.py`. Defaults to SRGB.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Raises:
        TypeError: If a value isn't a number, or an argument isn't a member of its enum
        ValueError: If there aren't 3 values, or a value is NaN or infinite

    ### Returns:
        bool | ndarray: Whether the color is inside the gamut

    ### References:
        - CSS Color 4, 2, out of gamut: https://www.w3.org/TR/css-color-4/#out-of-gamut
    """
    if len(XYZ) == 1 and isinstance(XYZ[0], ndarray):
        return arrays.convert_array(
            is_in_gamut, XYZ[0], big_float=big_float, white=white, observer=observer, adaptation=adaptation,
            color_space=color_space, options=options)
    white, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=white, observer=observer, color_space=color_space, adaptation=adaptation)
    XYZ = inputs.check_XYZ(XYZ, normalized=True, big_float=big_float)
    options = options or {}
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)

    # The linear values, as XYZ_to_RGB computes them
    matrix = colorimetry_kernels.get_working_space_matrix(
        color_space, white, observer, adaptation, False, settings.matrix_source)
    linear = numeric.apply_matrix(matrix, XYZ)
    space = gamut_kernels.get_RGB_gamut(
        color_space, adaptation, tuple(sorted(options.items())), settings.matrix_source)
    return space.is_in_gamut(linear)


def map_into_gamut(
    *RGB: NumericColor,
    depth: int | None = None,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    options: dict | None = None) -> HexOrTuple | ndarray:
    """### Maps R, G, B values outside the gamut of their color space into it, as `Gamut.MAP` does.

    #### For values `Gamut.KEEP` kept outside 0-1, for example to average or mix them first: the \
        color is mapped only at the end. Colors inside the gamut come back unchanged, apart from \
        float inside of a decoding and an encoding (about 1e-16).

    ### Args:
        `RGB` (NumericColor): R, G, B as floats on the 0-1 scale, possibly outside it, in \
            3 consecutive values or a tuple/list containing the same, or a numpy array of many \
            colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the output RGB values, also passed to the \
            transfer function, as in `XYZ_to_RGB`. None gives 8-bit output. Defaults to None.
        `adaptation` (Adaptation): The adaptation method from the color space's white to Oklab's \
            white (`Illuminant.CSS_D65`). Defaults to BRADFORD.
        `color_space` (ColorSpace, optional): The color space of the values. List available in the \
            ColorSpace enum in `options.py`. Defaults to SRGB.
        `mapping` (GamutMapping, optional): The algorithm, see `GamutMapping`. Defaults to BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, such as \
            {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, and any other \
            raises a TypeError. Use the ones the values were encoded with, `negatives` included. Defaults to None.

    ### Raises:
        TypeError: If a value isn't a float, or an argument isn't a member of its enum
        ValueError: If there aren't 3 values, or a value is NaN or infinite. With `GamutMapping.EDGE_SEEKER`, \
            for a color space it can't map into.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - CSS Color 4, 14.2: https://www.w3.org/TR/css-color-4/#css-gamut-mapping
    """
    if len(RGB) == 1 and isinstance(RGB[0], ndarray):
        return arrays.convert_array(
            map_into_gamut, RGB[0], depth=depth, adaptation=adaptation, color_space=color_space,
            mapping=mapping, output=output, options=options)
    _, _, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(color_space=color_space, adaptation=adaptation)
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)
    RGB = inputs.check_numbers(RGB, 3, "R, G, B")
    if isinstance(RGB[0], ndarray):
        if RGB[0].dtype.kind != "f":
            raise TypeError("R, G and B must be floats on the 0-1 scale, got an array of ints!")
    elif not all(isinstance(i, float) for i in RGB):
        raise TypeError(f"R, G and B must be floats on the 0-1 scale, got {RGB}!")

    # The values are mapped in linear light
    linear = CS[color_space].transfer_kernel(RGB, decode=True, **options)
    RGB = gamut_kernels.map_gamut(linear, color_space, adaptation, mapping, settings.matrix_source, **options)
    RGB = outputs.apply_gamut(RGB, Gamut.MAP, output, depth=8 if depth is None else depth)

    return outputs.return_RGB(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)


def get_max_chroma(
    L: int | float | ndarray,
    h: int | float | ndarray,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    options: dict | None = None) -> float | ndarray:
    """### Returns the largest OkLCh chroma an RGB color space can show at an OkLCh lightness and hue

    #### For OkLCh color pickers and palettes. The result is exact. Near a few hues (just past sRGB's blue, \
        and more in color spaces with imaginary primaries), some chromas below it are outside the gamut.

    ### Args:
        `L` (int | float | ndarray): The OkLCh lightness: 0 at black and 1 at white (the white of a \
            scene-referred color space, such as ARRI LogC3, is lighter), or a numpy array of them
        `h` (int | float | ndarray): The OkLCh hue in degrees, or a numpy array of them. With arrays, the \
            result is an array of their shape. Two arrays need shapes that numpy can broadcast to one.
        `adaptation` (Adaptation): The adaptation method from the color space's white to Oklab's white \
            (`Illuminant.CSS_D65`). Defaults to BRADFORD.
        `color_space` (ColorSpace, optional): The RGB color space. Defaults to SRGB.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Raises:
        TypeError: If L or h isn't a number, or an argument isn't a member of its enum
        ValueError: If L or h is NaN or infinite, or the shapes of two arrays don't fit together

    ### Returns:
        float | ndarray: The chroma. Black, the white and any lightness outside them give 0.

    ### References:
        - Ottosson, "sRGB gamut clipping", 2021, the gamut edges as cubic polynomials: \
            https://bottosson.github.io/posts/gamutclipping/
    """
    if isinstance(L, ndarray) or isinstance(h, ndarray):
        # A number doesn't change the type of the array with it, so float32 stays float32
        pairs = numpy.stack(numpy.broadcast_arrays(L, h), axis=-1).astype(numpy.result_type(L, h), copy=False)
        # Each block comes back here as one value, `L`, which holds both
        return arrays.convert_array(
            partial(get_max_chroma, h=None), pairs, adaptation=adaptation, color_space=color_space, options=options)
    _, _, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(color_space=color_space, adaptation=adaptation)
    L, h = inputs.check_numbers(L if isinstance(L, arrays.Channels) else (L, h), 2, "L, h")
    options = options or {}
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)
    space = gamut_kernels.get_RGB_gamut(
        color_space, adaptation, tuple(sorted(options.items())), settings.matrix_source)
    if isinstance(L, ndarray):
        is_between = (L > 0) & (L < space.white_lightness)
        chromas = numpy.zeros(len(L))
        chromas[is_between] = space.find_edge_chroma(L[is_between], numpy.radians(h[is_between]))
        return chromas
    if not 0 < L < space.white_lightness:
        return 0.0
    return space.find_edge_chroma(L, radians(h))
