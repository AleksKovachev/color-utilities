"""Mixing of RGB colors: the mean, interpolation, gradients and alpha compositing"""
# pylint: disable=invalid-name, unpacking-non-sequence, consider-using-generator, use-a-generator
from collections.abc import Sequence
from math import atan2, degrees, inf
from typing import Final

import numpy
from numpy import ndarray, where

from ._internal import arrays, inputs, numeric, outputs
from ._kernels import cie as cie_kernels
from ._kernels import oklab as oklab_kernels
from ._kernels import rgb_xyz as rgb_xyz_kernels
from ._kernels.transfer_functions import display as display_kernels
from .data.illuminants import ILLUMINANTS
from .options import (Adaptation, ColorSpace, Gamut, GamutMapping, HueInterpolation, Illuminant, MixSpace, Negatives,
                      Observer, RGBOut)
from .settings import settings
from .types import ColorSeq, HexOrTuple, Triplet, TupleTriplet

__all__ = [
    "get_mean_color", "interpolate_color", "get_gradient", "composite_colors",
    "interpolate_color_with_alpha"]

# The number of steps from which `get_gradient` calculates the new colors of a pair as arrays. With fewer steps,
# a loop takes less time: the two are equal at 14 to 36 steps, depending on the color space and the output.
_MIN_ARRAY_STEPS: Final[int] = 24

# The spaces with a hue, and the largest chroma in each that has none
_POWERLESS_CHROMAS: Final[dict[MixSpace, float]] = {
    MixSpace.LCHAB: cie_kernels.POWERLESS_CHROMA, MixSpace.OKLCH: oklab_kernels.POWERLESS_CHROMA}


def get_mean_color(
    *colors: ColorSeq,
    depth: int = 8,
    space = MixSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.HEX) -> HexOrTuple:
    """### Calculates the mean (average) color of multiple sRGB colors, or of all colors of an image

    ### Args:
        `colors` (ColorSeq): One or more colors, each one as a separate argument, in any of these forms:
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff"
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements \
                                are either int in range 0-255 or float in range 0-1
        *       `ndarray`: A numpy array of many colors, such as an image or a part of it. Each of its \
                                colors counts as much as a separate one.

        `depth` (int): The bit depth of the input and the output RGB values, with ints in \
            range 0-(2^depth - 1). Defaults to 8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the mean is taken in. Defaults to SRGB.
        *     SRGB averages the gamma-encoded values as they are: black and white give (128, 128, 128)
        *     SRGB_LINEAR averages linear light, as colored lights mix: black and white give (188, 188, 188)
        *     LAB averages CIE L*a*b* (CSS D50 white, as in CSS): black and white give (119, 119, 119)
        *     OKLAB averages Oklab: black and white give (99, 99, 99)
        *     LCHAB and OKLCH average the lightness and the chroma of CIE LCh(ab) and OkLCh, so the mean is as \
                                colorful as the colors are on average. Its hue is the average direction of their \
                                hues on the color wheel. Grays have no hue and don't count in it. For hues spread \
                                evenly around the wheel, such as red, green and blue, there's no such direction, \
                                and small changes of the colors turn the hue a lot.
        `gamut` (Gamut, optional): What a mix outside the sRGB gamut gets, see `Gamut`. Only LAB, OKLAB, LCHAB and \
            OKLCH can give one. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Raises:
        TypeError: If `space`, `gamut` or `mapping` isn't a member of its enum, or an argument isn't a whole \
            color, such as a single number
        ValueError: If there are no colors, or with `Gamut.KEEP`, if a mean outside the gamut goes to a `HEX`, \
            `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple: The color in one of the following formats:
        >>>   "c0ffee" | "#dec1de" | (192, 255, 237) | (0.8705882, 0.7568627, 0.8705882)

    ### References:
        - CSS Color 4, 13.3, the color spaces of `space`: https://www.w3.org/TR/css-color-4/#interpolation-space
    """
    if not isinstance(space, MixSpace):
        raise TypeError("space must be a MixSpace member!")
    if not colors:
        raise ValueError("get_mean_color needs at least one color!")

    # Check color integrity, and convert to the space the mean is taken in, without rounding
    if any([isinstance(color, ndarray) and color.ndim > 1 for color in colors]):
        # A float32 array would give float32 values, which are rounded
        colors = [color.astype(float) if getattr(color, "dtype", None) == numpy.float32 else color for color in colors]
        checked = [
            arrays.convert_array(inputs.check_color, color, depth=depth) if isinstance(color, ndarray)
            else inputs.check_color(color, depth=depth) for color in colors]
        RGB = numpy.concatenate([numpy.reshape(color, (-1, 3)) for color in checked]).T
        if not RGB.size:
            raise ValueError("get_mean_color needs at least one color!")
        channels = sRGB_to_space(tuple(RGB), space, depth=depth)
        mean = tuple(float(channel.mean()) for channel in channels)
    else:
        converted = [sRGB_to_space(inputs.check_color(color, depth=depth), space, depth=depth) for color in colors]
        channels = tuple(zip(*converted))
        mean = tuple(sum(channel) / len(channel) for channel in channels)
    if space in _POWERLESS_CHROMAS:
        L, C, _ = mean
        mean = L, C, _get_mean_hue(channels[1], channels[2], _POWERLESS_CHROMAS[space])
    # Unrounded: return_RGB rounds the mean for the output
    RGB = space_to_sRGB(mean, space, gamut, mapping, output, depth=depth)
    return outputs.return_RGB(RGB, depth=depth, clamp=gamut is not Gamut.KEEP, output=output)


def interpolate_color(
    color1: ColorSeq,
    color2: ColorSeq,
    factor: float = 0.5,
    depth: int = 8,
    space = MixSpace.SRGB,
    hue_method = HueInterpolation.SHORTER,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.HEX) -> HexOrTuple | ndarray:
    """### Mixes color1 and color2

    ### Args:
        `color1, color2` (ColorSeq):
        *       `str`: Strings should be passed in the form of a hex color "add1c7" or "#effec7"
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements \
                                are either int in range 0-255 or float in range 0-1
        *       `ndarray`: A numpy array of many colors, such as an image, which gives an array of \
                                colors, by default of hex strings. Two arrays need the same shape, \
                                and each color is mixed with the one at its place in the other \
                                array. A single color is mixed with each color of an array.

        `factor` (float, optional): How far the mix goes from color1 to color2, in range 0-1: \
            0 gives color1 and 1 gives color2. Defaults to 0.5 (equal parts).
        `depth` (int): The bit depth of the input and the output RGB values, with ints in \
            range 0-(2^depth - 1). Defaults to 8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the colors are mixed in, see `MixSpace`. \
            Defaults to SRGB, the gamma-encoded values as they are.
        `hue_method` (HueInterpolation, optional): Which way around the color wheel the hue goes in LCHAB and \
            OKLCH, see `HueInterpolation`. The other spaces have no hue and ignore it. Defaults to SHORTER.
        `gamut` (Gamut, optional): What a mix outside the sRGB gamut gets, see `Gamut`. Only LAB, OKLAB, LCHAB and \
            OKLCH can give one. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Raises:
        TypeError: If `space`, `hue_method`, `gamut` or `mapping` isn't a member of its enum, or `factor` isn't \
            a number
        ValueError: If `factor` is outside 0-1, two arrays have different shapes, or with `Gamut.KEEP`, if a mix \
            outside the gamut goes to a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple | ndarray: The mixed color in one of the following formats:
        >>>   "dec0de" | "#0ff1ce" | (222, 192, 222) | (0.0705882, 0.94509803, 0.8078431)

    ### References:
        - CSS Color 4, 13, 13.3 and 13.6: https://www.w3.org/TR/css-color-4/#interpolation
        - CSS Color 5, 3, the color-mix() function: https://www.w3.org/TR/css-color-5/#color-mix
    """
    if isinstance(color1, ndarray) or isinstance(color2, ndarray):
        return arrays.convert_array(
            interpolate_color, color1, color2, factor=factor, depth=depth, space=space, hue_method=hue_method,
            gamut=gamut, mapping=mapping, output=output)
    factor, = inputs.check_numbers((factor,), 1, "factor")
    inputs.check_limits((factor,), ((0, 1),), ("factor",))
    depth = inputs.check_depth(depth)

    # Check color integrity, and convert to the space the colors are mixed in
    converted1 = sRGB_to_space(inputs.check_color(color1, depth=depth), space, depth=depth)
    converted2 = sRGB_to_space(inputs.check_color(color2, depth=depth), space, depth=depth)
    converted1, converted2 = _prepare_hues(converted1, converted2, space, hue_method)

    mix = tuple((1 - factor) * converted1[i] + factor * converted2[i] for i in range(3))
    RGB = space_to_sRGB(mix, space, gamut, mapping, output, depth=depth)
    return outputs.return_RGB(RGB, depth=depth, clamp=gamut is not Gamut.KEEP, output=output)


def get_gradient(
    *colors: ColorSeq,
    depth: int = 8,
    steps: int = 4,
    space = MixSpace.SRGB,
    hue_method = HueInterpolation.SHORTER,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.HEX) -> list[HexOrTuple]:
    """### Calculates a gradient through the colors, with `steps` equally spaced colors between each pair

    ### Args:
        `colors` (ColorSeq): Two or more colors, each one as a separate argument, in any of these forms:
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff"
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements \
                                are either int in range 0-255 or float in range 0-1

        `depth` (int): The bit depth of the input and the output RGB values, with ints in \
            range 0-(2^depth - 1). Defaults to 8-bit (range 0-255)
        `steps` (int, optional): The number of new colors between each pair of neighboring colors, 1 or more. \
            Defaults to 4
        `space` (MixSpace, optional): The color space the colors are spaced evenly in, see `MixSpace`. \
            Defaults to SRGB, the gamma-encoded values as they are.
        `hue_method` (HueInterpolation, optional): Which way around the color wheel the hue goes in LCHAB and \
            OKLCH, see `HueInterpolation`. The other spaces have no hue and ignore it. Defaults to SHORTER.
        `gamut` (Gamut, optional): What a mix outside the sRGB gamut gets, see `Gamut`. Only LAB, OKLAB, LCHAB and \
            OKLCH can give one. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Raises:
        TypeError: If `space`, `hue_method`, `gamut` or `mapping` isn't a member of its enum, or `steps` isn't an int
        ValueError: If there are fewer than 2 colors, `steps` is below 1, or with `Gamut.KEEP`, if a new color \
            outside the gamut goes to a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        list: The input colors with the new colors between them, (number of colors - 1) * (steps + 1) + 1 colors \
            in one of the following formats:
        >>>   "decade" | "#facade" | (222, 202, 222) | (0.9803921, 0.7921568, 0.8705882)
        >>> get_gradient("000000", "ffffff", "ff0000", steps=1)
        ['000000', '808080', 'ffffff', 'ff8080', 'ff0000']

    ### References:
        - CSS Color 4, 13, 13.3 and 13.6: https://www.w3.org/TR/css-color-4/#interpolation
    """
    steps, = inputs.check_numbers((steps,), 1, "steps")
    if not isinstance(steps, int):
        raise TypeError(f"steps must be an int, got {steps}!")
    inputs.check_limits((steps,), ((1, inf),), ("steps",))
    if len(colors) < 2:
        raise ValueError(f"get_gradient needs at least 2 colors, got {len(colors)}!")

    # Check color integrity, and convert to the space the colors are spaced in
    rgb_colors = [inputs.check_color(color, depth=depth) for color in colors]
    converted = [sRGB_to_space(RGB, space, depth=depth) for RGB in rgb_colors]
    parts = steps + 1  # The new colors split the way between each pair into steps + 1 parts
    # Many steps go through the loop below once, as one array. Arrays can't hold the highest bit depths.
    has_arrays = steps >= _MIN_ARRAY_STEPS and depth <= inputs.MAX_ARRAY_DEPTH
    step_numbers = (numpy.arange(1, parts),) if has_arrays else range(1, parts)

    # The input colors as they are, without a round trip through `space`, with the new colors between them
    gradient = [outputs.return_RGB(rgb_colors[0], depth=depth, output=output)]
    for start, end, RGB_end in zip(converted, converted[1:], rgb_colors[1:]):
        start, end = _prepare_hues(start, end, space, hue_method)
        # The change of each component from one color to the next
        delta = tuple((end[channel] - start[channel]) / parts for channel in range(3))
        for step in step_numbers:
            color = tuple(start[channel] + delta[channel] * step for channel in range(3))
            RGB = space_to_sRGB(color, space, gamut, mapping, output, depth=depth)
            new_color = outputs.return_RGB(RGB, depth=depth, clamp=gamut is not Gamut.KEEP, output=output)
            if has_arrays:
                # Hex strings, or a list for each color
                gradient.extend(i if isinstance(i, str) else tuple(i) for i in new_color.tolist())
            else:
                gradient.append(new_color)
        gradient.append(outputs.return_RGB(RGB_end, depth=depth, output=output))

    return gradient


def composite_colors(
    color1: ColorSeq, color2: ColorSeq, depth: int = 8, output = RGBOut.HEX) -> HexOrTuple | ndarray:
    """### Places color1 over color2 (alpha compositing) and returns the resulting color with its alpha

    Simple alpha compositing (source-over) from W3C Compositing and Blending Level 1, 5.1.

    ### Args:
        `color1, color2` (ColorSeq): color1 is placed over color2 (the backdrop). The alpha (opacity) is \
            the 4th component, in the same form as R, G and B, and a color without one is fully opaque.
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff80"
        *       `tuple | list`: These should be passed ordered as (R, G, B, A) or (R, G, B) where all elements \
                                are either int in range 0-255 or float in range 0-1
        *       `ndarray`: A numpy array of many colors, such as an image, with 3 or 4 values for \
                                each color. It gives an array of colors with their alphas, by \
                                default of hex strings. Two arrays work as in `interpolate_color`.

        `depth` (int): The bit depth of the input and the output values, with ints in \
            range 0-(2^depth - 1). Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`. The alpha is the 4th component, \
            in the same form as R, G and B: `HEX` and `HEXP` add its hex digits at the end, "ffe1c2d6".

    ### Returns:
        HexOrTuple | ndarray: The resulting color with its alpha. If both alphas are 0, nothing \
            is visible: the color is black and the alpha is 0.
        >>> composite_colors((255, 128, 0, 51), (255, 255, 255, 204), output=RGBOut.ROUND)
        (255, 225, 194, 214)
        >>> composite_colors("ff800033", "ffffffcc")
        'ffe1c2d6'

    ### References:
        - W3C Compositing and Blending Level 1, 5.1: https://www.w3.org/TR/compositing-1/#simplealphacompositing
    """
    if isinstance(color1, ndarray) or isinstance(color2, ndarray):
        return arrays.convert_array(composite_colors, color1, color2, depth=depth, output=output)
    # The formulas use normalized values (in range[0, 1]) and W3C's names:
    # alpha_s: source (color1, on top), alpha_b: backdrop (color2, below), alpha_o: output.
    *RGB_s, alpha_s = inputs.check_RGBA(color1, depth=depth)
    *RGB_b, alpha_b = inputs.check_RGBA(color2, depth=depth)

    # The alpha of the result: color1 covers alpha_s, and color2 covers
    # its own alpha_b of what color1 leaves uncovered (1 - alpha_s).
    alpha_o = alpha_s + alpha_b * (1 - alpha_s)
    # Each color counts as much as it covers: color1 x alpha_s + color2 x alpha_b x (1 - alpha_s).
    # This is the premultiplied result, and dividing it by the result's alpha gives the color itself.
    # With alpha_o 0 nothing is covered: the premultiplied value is 0 and stays as it is.
    premultiplied = [i * alpha_s + j * alpha_b * (1 - alpha_s) for i, j in zip(RGB_s, RGB_b)]
    if isinstance(premultiplied[0], ndarray):
        new_color = [i / where(alpha_o == 0, 1, alpha_o) for i in premultiplied]
    else:
        new_color = [i / alpha_o for i in premultiplied] if alpha_o else premultiplied

    return outputs.return_RGBA((*new_color, alpha_o), depth=depth, output=output)


def interpolate_color_with_alpha(
    color1: ColorSeq,
    color2: ColorSeq,
    factor: float = 0.5,
    depth: int = 8,
    output = RGBOut.HEX) -> HexOrTuple | ndarray:
    """### Mixes color1 and color2, each with its alpha, and returns the resulting color with its alpha

    Interpolation with alpha from CSS Color 4, 13.5: each color is multiplied by its alpha (premultiplied), \
        the premultiplied colors and the alphas are mixed, and the result is divided by the mixed alpha. \
        This way a fully transparent color doesn't pull the mix toward its own color.

    ### Args:
        `color1, color2` (ColorSeq): The alpha (opacity) is the 4th component, in the same form \
            as R, G and B, and a color without one is fully opaque.
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff80"
        *       `tuple | list`: These should be passed ordered as (R, G, B, A) or (R, G, B) where \
                                all elements are either int in range 0-255 or float in range 0-1
        *       `ndarray`: A numpy array of many colors, as for `composite_colors`

        `factor` (float, optional): How far the mix goes from color1 to color2, in range 0-1: \
            0 gives color1 and 1 gives color2. Defaults to 0.5 (equal parts).
        `depth` (int): The bit depth of the input and the output values, with ints in \
            range 0-(2^depth - 1). Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`. The alpha is the 4th component, \
            in the same form as R, G and B: `HEX` and `HEXP` add its hex digits at the end, "bf8066ff".

    ### Raises:
        TypeError: If `factor` isn't a number
        ValueError: If `factor` is outside 0-1, or two arrays have different shapes

    ### Returns:
        HexOrTuple | ndarray: The resulting color with its alpha. If the mixed alpha is 0, nothing is visible: \
            the color is black and the alpha is 0.
        >>> interpolate_color_with_alpha((0.5, 0.0, 0.2), (1.0, 1.0, 0.6), output=RGBOut.NORMALIZED)
        (0.75, 0.5, 0.4, 1.0)

    ### References:
        - CSS Color 4, 13.5: https://www.w3.org/TR/css-color-4/#interpolation-alpha
    """
    if isinstance(color1, ndarray) or isinstance(color2, ndarray):
        return arrays.convert_array(
            interpolate_color_with_alpha, color1, color2, factor=factor, depth=depth, output=output)
    *RGB1, alpha1 = inputs.check_RGBA(color1, depth=depth)
    *RGB2, alpha2 = inputs.check_RGBA(color2, depth=depth)
    factor, = inputs.check_numbers((factor,), 1, "factor")
    inputs.check_limits((factor,), ((0, 1),), ("factor",))

    # Mix the alphas and the premultiplied colors
    alpha = alpha1 + factor * (alpha2 - alpha1)
    premultiplied = [i * alpha1 + factor * (j * alpha2 - i * alpha1) for i, j in zip(RGB1, RGB2)]
    # Undo the premultiplication. With alpha 0 the premultiplied value is kept as it is (it is 0).
    if isinstance(premultiplied[0], ndarray):
        new_color = [i / where(alpha == 0, 1, alpha) for i in premultiplied]
    else:
        new_color = [i / alpha for i in premultiplied] if alpha else premultiplied

    return outputs.return_RGBA((*new_color, alpha), depth=depth, output=output)


def sRGB_to_space(RGB: Triplet, space: MixSpace, depth: int = 8) -> TupleTriplet:
    """### Converts sRGB values to the space a MixSpace member names

    ### Args:
        `RGB` (Triplet): R, G, B in range 0-(2^depth - 1), as `check_color` gives them with \
            `normalized=False`, or one array for each of them
        `space` (MixSpace): SRGB keeps the values, SRGB_LINEAR decodes them to linear light \
            (range 0-1), LAB converts them to CIE L*a*b* with the CSS D50 white, adapted from \
            sRGB's D65 with Bradford as CSS Color 4 does, and OKLAB to Oklab. LCHAB and OKLCH are \
            their polar forms, with the hue in degrees.
        `depth` (int): The bit depth of the R, G, B values. Defaults to 8-bit (range 0-255).

    ### Raises:
        TypeError: If `space` isn't a MixSpace member

    ### Returns:
        TupleTriplet: The 3 values in `space`, as floats (or the input values for SRGB)

    ### References:
        - CSS Color 4, the conversion from sRGB to Lab: https://www.w3.org/TR/css-color-4/#predefined-to-lab
    """
    if not isinstance(space, MixSpace):
        raise TypeError("space must be a MixSpace member!")
    if space == MixSpace.SRGB:
        return tuple(RGB)

    max_value = (2 ** depth) - 1
    normalized = tuple([i / max_value for i in RGB])
    if space == MixSpace.SRGB_LINEAR:
        return display_kernels.sRGB(normalized, decode=True, negatives=Negatives.MIRROR)

    # The XYZ values in between have the white of the space: CSS_D65 for Oklab and CSS_D50 for L*a*b*
    is_Oklab = space in (MixSpace.OKLAB, MixSpace.OKLCH)
    white = Illuminant.CSS_D65 if is_Oklab else Illuminant.CSS_D50
    XYZ = rgb_xyz_kernels.RGB_to_XYZ(
        normalized, ColorSpace.SRGB, white, Observer.DEG_2, Adaptation.BRADFORD, settings.matrix_source)
    if is_Oklab:
        OKLAB = oklab_kernels.XYZ_to_Oklab(XYZ)
        return oklab_kernels.Oklab_to_OkLCh(OKLAB) if space == MixSpace.OKLCH else OKLAB
    LAB = cie_kernels.XYZ_to_Lab(XYZ, ILLUMINANTS[Observer.DEG_2][white])
    return cie_kernels.Lab_to_LChab(LAB) if space == MixSpace.LCHAB else LAB


def space_to_sRGB(
    values: Triplet,
    space: MixSpace,
    gamut: Gamut,
    mapping: GamutMapping,
    output: RGBOut,
    depth: int = 8) -> TupleTriplet:
    """### Converts values from `sRGB_to_space` (or a mix of them) back to sRGB

    ### Args:
        `values` (Triplet): The 3 values in `space`, or one array for each of them
        `space` (MixSpace): The space of the values
        `gamut` (Gamut): What values outside the sRGB gamut get
        `mapping` (GamutMapping): The algorithm of `Gamut.MAP`
        `output` (RGBOut): The output format the result goes to, which `Gamut.KEEP` depends on
        `depth` (int): The bit depth of the result. Defaults to 8-bit (range 0-255).

    ### Raises:
        TypeError: If `space`, `gamut` or `mapping` isn't a member of its enum
        ValueError: With `Gamut.KEEP`, if values outside the gamut go to a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        TupleTriplet: R, G, B as floats in range 0-(2^depth - 1), unrounded, the same form `sRGB_to_space` takes. \
            Encoded sRGB values come back as they are, so exact halves stay exact for `return_RGB`. \
            `Gamut.KEEP` gives values outside the range too.
    """
    if not isinstance(space, MixSpace):
        raise TypeError("space must be a MixSpace member!")
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    if space == MixSpace.SRGB:
        return tuple(values)

    max_value = (2 ** depth) - 1
    if space == MixSpace.SRGB_LINEAR:
        RGB = display_kernels.sRGB(values, negatives=Negatives.MIRROR)
        return tuple(i * max_value for i in RGB)

    # The XYZ values in between have the white of the space: CSS_D65 for Oklab and CSS_D50 for L*a*b*
    is_Oklab = space in (MixSpace.OKLAB, MixSpace.OKLCH)
    white = Illuminant.CSS_D65 if is_Oklab else Illuminant.CSS_D50
    if is_Oklab:
        OKLAB = oklab_kernels.OkLCh_to_Oklab(values) if space == MixSpace.OKLCH else values
        XYZ = oklab_kernels.Oklab_to_XYZ(OKLAB)
    else:
        LAB = cie_kernels.LChab_to_Lab(values) if space == MixSpace.LCHAB else values
        XYZ = cie_kernels.Lab_to_XYZ(LAB, ILLUMINANTS[Observer.DEG_2][white])
    RGB = rgb_xyz_kernels.XYZ_to_RGB(
        XYZ, ColorSpace.SRGB, white, Observer.DEG_2, Adaptation.BRADFORD, gamut, mapping, settings.matrix_source)
    return tuple(i * max_value for i in outputs.apply_gamut(RGB, gamut, output, depth=depth))


def _prepare_hues(
    color1: TupleTriplet,
    color2: TupleTriplet,
    space: MixSpace,
    hue_method: HueInterpolation) -> tuple[TupleTriplet, TupleTriplet]:
    """### Returns two colors in `space` with hues that can be mixed like the other values. Spaces without a hue keep \
        the colors as they are.

    ### References:
        - CSS Color 4, 13.4 and 13.6: https://www.w3.org/TR/css-color-4/#interpolation-missing
    """
    if not isinstance(hue_method, HueInterpolation):
        raise TypeError("hue_method must be a HueInterpolation member!")
    if space not in _POWERLESS_CHROMAS:
        return color1, color2

    L1, C1, H1 = color1
    L2, C2, H2 = color2
    # A gray has no hue and takes the one of the other color, so white and blue mix to light blues
    limit = _POWERLESS_CHROMAS[space]
    if isinstance(C1, ndarray) or isinstance(C2, ndarray):
        H1, H2 = where(C1 <= limit, H2, H1), where(C2 <= limit, H1, H2)
    else:
        H1, H2 = H2 if C1 <= limit else H1, H1 if C2 <= limit else H2
    H1, H2 = numeric.fix_hues(H1, H2, hue_method)
    return (L1, C1, H1), (L2, C2, H2)


def _get_mean_hue(
    chromas: Sequence[float] | ndarray, hues: Sequence[float] | ndarray, powerless_chroma: float) -> float:
    """### Returns the average direction of hues on the color wheel, in degrees. The colors up to `powerless_chroma` \
        are grays, whose hues don't count."""
    # The circular mean: the angle of the sum of the unit vectors (cos(h), sin(h))
    angles = numpy.radians(numpy.asarray(hues)[numpy.asarray(chromas) > powerless_chroma])
    return degrees(atan2(numpy.sin(angles).sum(), numpy.cos(angles).sum()))
