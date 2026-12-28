"""Mixing of RGB colors: the mean, interpolation, gradients and alpha compositing"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import inf

from . import colorimetry
from . import transfer_functions as tf
from ._internal import inputs, outputs
from .options import (Adaptation, ColorSpace, Gamut, Illuminant, LStarOut, MixSpace, Negatives, Observer, RGBOut,
                      ScaleOut)
from .types import AnyColor, ColorSeq, HexOrTuple, Triplet, TupleTriplet

__all__ = [
    "get_mean_color", "interpolate_color", "get_gradient", "composite_colors",
    "interpolate_color_with_alpha"]


def get_mean_color(*colors: AnyColor, depth: int = 8, space = MixSpace.SRGB, output = RGBOut.HEX) -> HexOrTuple:
    """### Calculates the mean (average) color of multiple sRGB colors
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `colors` (AnyColor): Input colors as string "c0ffee", "#decaff", consecutive values either int \
            in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the mean is taken in. Defaults to SRGB.
        *     SRGB averages the gamma-encoded values as they are: black and white give (128, 128, 128)
        *     SRGB_LINEAR averages linear light, as colored lights mix: black and white give (188, 188, 188)
        *     LAB averages CIE L*a*b* (CSS D50 white, as in CSS): black and white give (119, 119, 119)
        *     A Lab mean outside the RGB range is clamped
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: The color in one of the following formats:
        >>>   "c0ffee" | "#dec1de" | (192, 255, 237) | (0.8705882, 0.7568627, 0.8705882)

    ### Raises:
        TypeError: If `space` isn't a MixSpace member
        ValueError: If there are no colors, or the consecutive values don't make whole colors (their count \
            isn't a multiple of 3)

    ### References:
        - CSS Color 4, 13.3, the color spaces of `space`: https://www.w3.org/TR/css-color-4/#interpolation-space
    """
    if not isinstance(space, MixSpace):
        raise TypeError("space must be a MixSpace member!")
    rgb_colors = []  # The final colors to be processed
    triplets   = []    # Collecting loose ints and floats in groups of 3 to be added to rgb_colors

    # Collect the colors, as unrounded values of the bit depth
    for color in colors:
        if isinstance(color, (str, tuple, list)):
            rgb_colors.append(inputs.check_color(color, depth=depth))
        elif isinstance(color, (int, float)):
            inputs.add_to_triplets(triplets, color)
        else:
            raise ValueError("Incorrect colors input!")

    # Add the triplets of ints/floats to the rgb_colors list
    if triplets:
        for lst in triplets:
            if len(lst) != 3:
                raise ValueError(f"Loose R, G, B values must come in groups of 3, but {lst} is left over!")
            rgb_colors.append(inputs.check_color(lst, depth=depth))
    if not rgb_colors:
        raise ValueError("get_mean_color needs at least one color!")

    converted = [sRGB_to_space(RGB, space, depth=depth) for RGB in rgb_colors]
    mean = tuple(sum(channel) / len(channel) for channel in zip(*converted))
    # Unrounded: return_RGB rounds the mean for the output
    return outputs.return_RGB(space_to_sRGB(mean, space, depth=depth), depth=depth, output=output)


def interpolate_color(
    color1: ColorSeq,
    color2: ColorSeq,
    depth: int = 8,
    factor: int | float = 50,
    space = MixSpace.SRGB,
    output = RGBOut.HEX) -> HexOrTuple:
    """### Mixes color1 and color2, `factor` percent of the way from color1 to color2
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color1, color2` (ColorSeq):
        *       `str`: Strings should be passed in the form of a hex color "add1c7" or "#effec7"
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements \
                                are either int in range 0-255 or float in range 0-1

        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `factor` (int | float, optional): Range 0-100. 0 == color1, 100 == color2. Defaults to 50.
        `space` (MixSpace, optional): The color space the colors are mixed in, as in `get_mean_color`. \
            Defaults to SRGB, the gamma-encoded values as they are.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: The mixed color in one of the following formats:
        >>>   "dec0de" | "#0ff1ce" | (222, 192, 222) | (0.0705882, 0.94509803, 0.8078431)

    ### Raises:
        TypeError: If `space` isn't a MixSpace member

    ### References:
        - CSS Color 4, 13 and 13.3: https://www.w3.org/TR/css-color-4/#interpolation
        - CSS Color 5, 3, the color-mix() function: https://www.w3.org/TR/css-color-5/#color-mix
    """
    if not 0 <= factor <= 100:  # Check factor validity
        raise ValueError("factor must be int | float in range 0-100")
    depth = inputs.check_depth(depth)

    # Check color integrity, and convert to the space the colors are mixed in
    converted1 = sRGB_to_space(inputs.check_color(color1, depth=depth), space, depth=depth)
    converted2 = sRGB_to_space(inputs.check_color(color2, depth=depth), space, depth=depth)

    percent = factor / 100  # Get the factor as e percentage value
    mix = tuple((1 - percent) * converted1[i] + percent * converted2[i] for i in range(3))
    return outputs.return_RGB(space_to_sRGB(mix, space, depth=depth), depth=depth, output=output)


def get_gradient(
    *colors: ColorSeq,
    depth: int = 8,
    steps: int = 4,
    space = MixSpace.SRGB,
    output = RGBOut.HEX) -> list[HexOrTuple]:
    """### Calculates a gradient through the colors, with `steps` equally spaced colors between each pair
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `colors` (ColorSeq): Two or more colors, each one as a separate argument, in any of these forms:
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff"
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements \
                                are either int in range 0-255 or float in range 0-1

        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `steps` (int, optional): The number of new colors between each pair of neighboring colors, 1 or more. \
            Defaults to 4
        `space` (MixSpace, optional): The color space the colors are spaced evenly in, as in `get_mean_color`. \
            Defaults to SRGB, the gamma-encoded values as they are.

        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        list: The input colors with the new colors between them, (number of colors - 1) * (steps + 1) + 1 colors \
            in one of the following formats:
        >>>   "decade" | "#facade" | (222, 202, 222) | (0.9803921, 0.7921568, 0.8705882)
        >>> get_gradient("000000", "ffffff", "ff0000", steps=1)
        ['000000', '808080', 'ffffff', 'ff8080', 'ff0000']

    ### Raises:
        TypeError: If `space` isn't a MixSpace member or `steps` isn't an int
        ValueError: If there are fewer than 2 colors or `steps` is below 1

    ### References:
        - CSS Color 4, 13 and 13.3: https://www.w3.org/TR/css-color-4/#interpolation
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

    # The input colors as they are, without a round trip through `space`, with the new colors between them
    gradient = [outputs.return_RGB(rgb_colors[0], depth=depth, output=output)]
    for start, end, RGB_end in zip(converted, converted[1:], rgb_colors[1:]):
        # The change of each component from one color to the next
        delta = tuple((end[channel] - start[channel]) / parts for channel in range(3))
        for step in range(1, parts):
            color = tuple(start[channel] + delta[channel] * step for channel in range(3))
            gradient.append(outputs.return_RGB(space_to_sRGB(color, space, depth=depth), depth=depth, output=output))
        gradient.append(outputs.return_RGB(RGB_end, depth=depth, output=output))

    return gradient


def composite_colors(color1: ColorSeq, color2: ColorSeq, depth: int = 8, output = RGBOut.HEX) -> HexOrTuple:
    """### Places color1 over color2 (alpha compositing) and returns the resulting color with its alpha
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    Simple alpha compositing (source-over) from W3C Compositing and Blending Level 1, 5.1.

    ### Args:
        `color1, color2` (ColorSeq): color1 is placed over color2 (the backdrop). The alpha (opacity) is \
            the 4th component, in the same form as R, G and B, and a color without one is fully opaque.
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff80"
        *       `tuple | list`: These should be passed ordered as (R, G, B, A) or (R, G, B) where all elements \
                                are either int in range 0-255 or float in range 0-1

        `depth` (int | float): The bit depth of the input values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`. The alpha is the 4th component, \
            in the same form as R, G and B: `HEX` and `HEXP` add its hex digits at the end, "ffe1c2d6".

    ### Returns:
        HexOrTuple: The resulting color with its alpha. If both alphas are 0, nothing is visible: \
            the color is black and the alpha is 0.
        >>> composite_colors((255, 128, 0, 51), (255, 255, 255, 204), output=RGBOut.ROUND)
        (255, 225, 194, 214)
        >>> composite_colors("ff800033", "ffffffcc")
        'ffe1c2d6'

    ### References:
        - W3C Compositing and Blending Level 1, 5.1: https://www.w3.org/TR/compositing-1/#simplealphacompositing
    """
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
    new_color     = [i / alpha_o for i in premultiplied] if alpha_o else premultiplied

    return outputs.return_RGBA((*new_color, alpha_o), depth=depth, output=output)


def interpolate_color_with_alpha(
    color1: ColorSeq,
    color2: ColorSeq,
    percent: int | float = 50,
    depth: int = 8,
    output = RGBOut.HEX) -> HexOrTuple:
    """### Mixes color1 and color2, each with its alpha, and returns the resulting color with its alpha
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    Interpolation with alpha from CSS Color 4, 13.5: each color is multiplied by its alpha (premultiplied), \
        the premultiplied colors and the alphas are mixed, and the result is divided by the mixed alpha. \
        This way a fully transparent color doesn't pull the mix toward its own color.

    ### Args:
        `color1, color2` (ColorSeq): The alpha (opacity) is the 4th component, in the same form as R, G and B, \
            and a color without one is fully opaque.
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff80"
        *       `tuple | list`: These should be passed ordered as (R, G, B, A) or (R, G, B) where \
                                all elements are either int in range 0-255 or float in range 0-1

        `percent` (int | float, optional): How far the mix goes from color1 to color2: 0 gives color1 and 100 \
            gives color2. An int in range 0-100 or a float in range 0-1. Defaults to 50 (equal parts).
        `depth` (int | float): The bit depth of the input values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`. The alpha is the 4th component, in the \
            same form as R, G and B: `HEX` and `HEXP` add its hex digits at the end, "bf8066ff".

    ### Returns:
        HexOrTuple: The resulting color with its alpha. If the mixed alpha is 0, nothing is visible: the color \
            is black and the alpha is 0.
        >>> interpolate_color_with_alpha((0.5, 0.0, 0.2), (1.0, 1.0, 0.6), output=RGBOut.NORMALIZED)
        (0.75, 0.5, 0.4, 1.0)

    ### References:
        - CSS Color 4, 13.5: https://www.w3.org/TR/css-color-4/#interpolation-alpha
    """
    *RGB1, alpha1 = inputs.check_RGBA(color1, depth=depth)
    *RGB2, alpha2 = inputs.check_RGBA(color2, depth=depth)
    weight = inputs.check_percent(percent)

    # Mix the alphas and the premultiplied colors
    alpha = alpha1 + weight * (alpha2 - alpha1)
    premultiplied = [i * alpha1 + weight * (j * alpha2 - i * alpha1) for i, j in zip(RGB1, RGB2)]
    # Undo the premultiplication. With alpha 0 the premultiplied value is kept as it is (it is 0).
    new_color = [i / alpha for i in premultiplied] if alpha else premultiplied

    return outputs.return_RGBA((*new_color, alpha), depth=depth, output=output)


def sRGB_to_space(RGB: Triplet, space: MixSpace, depth: int = 8) -> TupleTriplet:
    """### Converts sRGB values to the space a MixSpace member names: encoded sRGB, linear sRGB, CIE L*a*b* or Oklab

    ### Args:
        `RGB` (Triplet): R, G, B in range 0-(2^depth - 1), as `check_color` gives them with `normalized=False`
        `space` (MixSpace): SRGB keeps the values, SRGB_LINEAR decodes them to linear light (range 0-1), LAB \
            converts them to CIE L*a*b* with the CSS D50 white, adapted from sRGB's D65 with Bradford as CSS \
            Color 4 does, and OKLAB to Oklab
        `depth` (int | float): The bit depth of the R, G, B values. Defaults to 8-bit (range 0-255).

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
    normalized = tuple(float(i / max_value) for i in RGB)
    if space == MixSpace.SRGB_LINEAR:
        return tf.sRGB(normalized, depth=depth, decode=True, negatives=Negatives.MIRROR)
    white = {"observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
    css_d50, css_d65, srgb, direct = Illuminant.CSS_D50, Illuminant.CSS_D65, ColorSpace.SRGB, ScaleOut.DIRECT
    if space == MixSpace.OKLAB:
        XYZ = colorimetry.RGB_to_XYZ(normalized, illuminant=css_d65, color_space=srgb, output=direct, **white)
        return colorimetry.XYZ_to_Oklab(XYZ, xyz_illuminant=css_d65, adaptation=Adaptation.BRADFORD)
    XYZ = colorimetry.RGB_to_XYZ(normalized, illuminant=css_d50, color_space=ColorSpace.SRGB, output=direct, **white)
    LAB = colorimetry.XYZ_to_Lab(XYZ, xyz_illuminant=css_d50, lab_illuminant=css_d50, output=LStarOut.DIRECT, **white)
    return tuple(float(i) for i in LAB)


def space_to_sRGB(values: Triplet, space: MixSpace, depth: int = 8) -> TupleTriplet:
    """### Converts values from `sRGB_to_space` (or a mix of them) back to sRGB

    ### Args:
        `values` (Triplet): The 3 values in `space`
        `space` (MixSpace): The space of the values
        `depth` (int | float): The bit depth of the result. Defaults to 8-bit (range 0-255).

    ### Raises:
        TypeError: If `space` isn't a MixSpace member

    ### Returns:
        TupleTriplet: R, G, B as floats in range 0-(2^depth - 1), unrounded, the same form `sRGB_to_space` takes. \
            Encoded sRGB values come back as they are, so exact halves stay exact for `return_RGB`. \
            Lab and Oklab values outside the sRGB gamut are clamped (`XYZ_to_RGB` clamps them).
    """
    match space:
        case MixSpace.SRGB:
            return tuple(values)
        case MixSpace.SRGB_LINEAR:
            RGB = tf.sRGB(tuple(values), depth=depth, negatives=Negatives.MIRROR, output=RGBOut.NORMALIZED)
        case MixSpace.LAB:
            white = {"observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
            css_d50 = Illuminant.CSS_D50
            XYZ = colorimetry.Lab_to_XYZ(tuple(values), lab_illuminant=css_d50, xyz_illuminant=css_d50, **white)
            RGB = colorimetry.XYZ_to_RGB(XYZ, illuminant=css_d50, color_space=ColorSpace.SRGB, gamut=Gamut.CLIP,
                                         output=RGBOut.NORMALIZED, **white)
        case MixSpace.OKLAB:
            white = {"observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
            css_d65 = Illuminant.CSS_D65
            XYZ = colorimetry.Oklab_to_XYZ(tuple(values), xyz_illuminant=css_d65, adaptation=Adaptation.BRADFORD)
            RGB = colorimetry.XYZ_to_RGB(XYZ, illuminant=css_d65, color_space=ColorSpace.SRGB, gamut=Gamut.CLIP,
                                         output=RGBOut.NORMALIZED, **white)
        case _:
            raise TypeError("space must be a MixSpace member!")
    max_value = (2 ** depth) - 1
    # float(): XYZ_to_RGB gives numpy floats
    return tuple(float(i) * max_value for i in RGB)
