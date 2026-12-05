"""A collection of useful functions for working with colors"""
# pylint: disable=invalid-name, unpacking-non-sequence, unsubscriptable-object
import random
from math import inf
from . import internal_helpers as ih
from . import converters as co
from . import transfer_functions as tf
from .constants import RGBOut, HueOut, ScaleOut, BrightnessChange, BrightnessMethod, ColorModel, MixSpace, Negatives
from .types import AnyColor, ColorSeq, HexOrTuple

__all__ = [
    "get_color_brightness", "get_mean_color", "interpolate_color", "get_gradient", "get_gradient_alt",
    "half_color", "get_hue", "color_change", "saturate", "desaturate", "complementary_color",
    "monochrome_scheme", "monochrome_scheme_alt", "analogous_scheme", "triadic_scheme",
    "tetradic_scheme", "convert_bit_depth", "alpha_blend", "blend"]


def get_color_brightness(
    *color: AnyColor,
    depth: int = 8,
    method = BrightnessMethod.CIE_LIGHTNESS,
    output = ScaleOut.DIRECT) -> int | float:
    """### Get the brightness value of a color
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `method` (BrightnessMethod, optional): How to measure the brightness. Defaults to CIE_LIGHTNESS (L*).
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Available methods (BrightnessMethod members):\n
        * `HSV_VALUE`: The Maximum of the RGB Values (Value in HSV)
        * `HSI_INTENSITY`: The Average of the RGB Values (Intensity in HSI)
        * `HSL_LIGHTNESS`: The Average of the Smallest and Largest RGB Values (Lightness in HSL)
        * `HSP_BRIGHTNESS`: Perceived brightness (P in HSP). Weighted Euclidean Norm of the [R, G, B] Vector
        * `HSP_BRIGHTNESS_OLD`: Perceived brightness old (P in HSP in Darel Rex Finley's formula)
        * `EUCLIDEAN_NORM`: Euclidean Norm of the [R, G, B] Vector
        * `GEOMETRIC_MEAN`: Geometric Mean of the R, G, B Components
        * `LUMA_BT709`: Luma, ITU-R BT.709 / Rec.709 / sRGB (HDTV)
        * `LUMA_SMPTE_240M`: Luma, SMPTE 240M
        * `LUMA_BT2020`: Luma, ITU-R BT.2020 / Rec.2020 (UHDTV, HDR)
        * `RELATIVE_LUMINANCE`: Luminance (Y) sRGB
        * `CIE_LIGHTNESS`: Perceived Lightness (L*) from L*ab
        * `PDF_GRAY`: Gray in PDF and PostScript (DeviceRGB to DeviceGray): 0.3 R + 0.59 G + 0.11 B

    ### Raises:
        TypeError: If `method` isn't a BrightnessMethod member

    ### Returns:
        int | float: How bright the color is on the scale 0-100 | 0-1
    """
    if not isinstance(method, BrightnessMethod):
        raise TypeError("method must be a BrightnessMethod member!")

    R, G, B = ih.check_color(color, normalized=True, depth=depth)

    # Brightness calculation methods comparison:
    #+ https://medium.com/random-noise/methods-for-measuring-color-lightness-in-python-84df593d0786
    #+ HSP system: http://alienryderflex.com/hsp.html
    match method:
        # V (value) from HSV
        case BrightnessMethod.HSV_VALUE:
            brightness = max(R, G, B)
        # I (intensity) from HSI
        case BrightnessMethod.HSI_INTENSITY:
            brightness = (R + G + B) / 3
        # L (lightness) from HSL
        case BrightnessMethod.HSL_LIGHTNESS:
            brightness = (min(R, G, B) + max(R, G, B)) / 2
        # P (perceived brightness) from HSP / RMS. Weighted Euclidean Norm (ITU-R BT.601 / Rec.601)
        case BrightnessMethod.HSP_BRIGHTNESS:
            brightness = ((0.299 * R ** 2) + (0.587 * G ** 2) + (0.114 * B ** 2)) ** 0.5
        # P (perceived brightness) from HSP old
        case BrightnessMethod.HSP_BRIGHTNESS_OLD:
            brightness = ((0.241 * R ** 2) + (0.691 * G ** 2) + (0.068 * B ** 2)) ** 0.5
        # Euclidean Norm of the [R, G, B] Vector, divided by the norm of white (sqrt(3)) so white is 1
        case BrightnessMethod.EUCLIDEAN_NORM:
            brightness = ((R ** 2 + G ** 2 + B ** 2) / 3) ** 0.5
        # Geometric Mean of the R, G, B Components. It is 0 when any of them is 0.
        case BrightnessMethod.GEOMETRIC_MEAN:
            brightness = (R * G * B) ** (1 / 3)
        # Luma, ITU-R BT.709 / Rec.709 / sRGB (HDTV)
        # https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
        case BrightnessMethod.LUMA_BT709:
            brightness = (0.2126 * R) + (0.7152 * G) + (0.0722 * B)
        # Luma, SMPTE 240M / ITU-T H.273
        # https://www.itu.int/rec/T-REC-H.273
        case BrightnessMethod.LUMA_SMPTE_240M:
            brightness = (0.212 * R) + (0.701 * G) + (0.087 * B)
        # Luma, ITU-R BT.2020 / Rec.2020 (UHDTV, HDR)
        # https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
        case BrightnessMethod.LUMA_BT2020:
            brightness = (0.2627 * R) + (0.678 * G) + (0.0593 * B)
        # Relative luminance (Y) of the linear sRGB values, and L* (from L*ab) of that Y
        case BrightnessMethod.RELATIVE_LUMINANCE | BrightnessMethod.CIE_LIGHTNESS:
            R, G, B = tf.srgb((R, G, B), decode=True, depth=depth, negatives=Negatives.MIRROR)
            Y = (0.2126 * R) + (0.7152 * G) + (0.0722 * B)
            if method == BrightnessMethod.RELATIVE_LUMINANCE:
                brightness = Y
            else:
                brightness = (Y * (24389 / 27) if Y <= 216 / 24389 else Y ** (1 / 3) * 116 - 16) / 100
        # Gray in PDF (ISO 32000-1, 10.3.2) and PostScript (PLRM 7.2.1), on the encoded values
        # https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
        # https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        case BrightnessMethod.PDF_GRAY:
            brightness = (0.3 * R) + (0.59 * G) + (0.11 * B)

    return ih.return_scale((brightness,), output)[0]


def get_mean_color(*colors: AnyColor, depth: int = 8, space = MixSpace.SRGB, output = RGBOut.HEX) -> HexOrTuple:
    """### Calculates the mean (average) color of multiple sRGB colors
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `colors` (AnyColor): Input colors as string "c0ffee", "#decaff", consecutive values either int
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
    """
    if not isinstance(space, MixSpace):
        raise TypeError("space must be a MixSpace member!")
    rgb_colors = []  # The final colors to be processed
    triplets   = []    # Collecting loose ints and floats in groups of 3 to be added to rgb_colors

    # Collect the colors, as unrounded values of the bit depth
    for color in colors:
        if isinstance(color, (str, tuple, list)):
            rgb_colors.append(ih.check_color(color, depth=depth))
        elif isinstance(color, (int, float)):
            ih.add_to_triplets(triplets, color)
        else:
            raise ValueError("Incorrect colors input!")

    # Add the triplets of ints/floats to the rgb_colors list
    if triplets:
        for lst in triplets:
            if len(lst) != 3:
                raise ValueError(f"Loose R, G, B values must come in groups of 3, but {lst} is left over!")
            rgb_colors.append(ih.check_color(lst, depth=depth))
    if not rgb_colors:
        raise ValueError("get_mean_color needs at least one color!")

    converted = [ih.srgb_to_space(RGB, space, depth=depth) for RGB in rgb_colors]
    mean = tuple(sum(channel) / len(channel) for channel in zip(*converted))
    # Unrounded: return_rgb rounds the mean for the output
    return ih.return_rgb(ih.space_to_srgb(mean, space, depth=depth), depth=depth, output=output)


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
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements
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
    """
    if not 0 <= factor <= 100:  # Check factor validity
        raise ValueError("factor must be int | float in range 0-100")
    depth = ih.check_depth(depth)

    # Check color integrity, and convert to the space the colors are mixed in
    converted1 = ih.srgb_to_space(ih.check_color(color1, depth=depth), space, depth=depth)
    converted2 = ih.srgb_to_space(ih.check_color(color2, depth=depth), space, depth=depth)

    percent = factor / 100  # Get the factor as e percentage value
    mix = tuple(converted1[i] + percent * (converted2[i] - converted1[i]) for i in range(3))
    return ih.return_rgb(ih.space_to_srgb(mix, space, depth=depth), depth=depth, output=output)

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
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements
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
    """
    steps, = ih.check_numbers((steps,), 1, "steps")
    if not isinstance(steps, int):
        raise TypeError(f"steps must be an int, got {steps}!")
    ih.check_limits((steps,), ((1, inf),), ("steps",))
    if len(colors) < 2:
        raise ValueError(f"get_gradient needs at least 2 colors, got {len(colors)}!")

    # Check color integrity, and convert to the space the colors are spaced in
    inputs = [ih.check_color(color, depth=depth) for color in colors]
    converted = [ih.srgb_to_space(RGB, space, depth=depth) for RGB in inputs]
    parts = steps + 1  # The new colors split the way between each pair into steps + 1 parts

    # The inputs as they are, without a round trip through `space`, with the new colors between them
    gradient = [ih.return_rgb(inputs[0], depth=depth, output=output)]
    for start, end, RGB_end in zip(converted, converted[1:], inputs[1:]):
        # The change of each component from one color to the next
        delta = tuple((end[channel] - start[channel]) / parts for channel in range(3))
        for step in range(1, parts):
            color = tuple(start[channel] + delta[channel] * step for channel in range(3))
            gradient.append(ih.return_rgb(ih.space_to_srgb(color, space, depth=depth), depth=depth, output=output))
        gradient.append(ih.return_rgb(RGB_end, depth=depth, output=output))

    return gradient


def get_gradient_alt(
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
        *       `str`: Strings should be passed in the form of a hex color "c0ffed" or "#dec1de"
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements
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
        >>>   "c0ffee" | "#decaff" | (192, 255, 238) | (0.8705882, 0.7921568, 1.0)
        >>> get_gradient_alt("000000", "ffffff", "ff0000", steps=1)
        ['000000', '808080', 'ffffff', 'ff8080', 'ff0000']

    ### Raises:
        TypeError: If `space` isn't a MixSpace member or `steps` isn't an int
        ValueError: If there are fewer than 2 colors or `steps` is below 1

    ### N/B: Although this function is much simpler than get_gradient, it runs 1.6 to 2.7 times slower: \
        1.6 to 2 times in SRGB, 2 to 2.3 times in SRGB_LINEAR and 2.5 to 2.7 times in LAB, more with more steps
    """
    steps, = ih.check_numbers((steps,), 1, "steps")
    if not isinstance(steps, int):
        raise TypeError(f"steps must be an int, got {steps}!")
    ih.check_limits((steps,), ((1, inf),), ("steps",))
    if len(colors) < 2:
        raise ValueError(f"get_gradient_alt needs at least 2 colors, got {len(colors)}!")

    factor = 100 / (steps + 1)  # The percent of the way between each pair from one color to the next

    # Each pair gives its first color and the new colors, and the last pair gives the last color too
    gradient = [interpolate_color(color1, color2, depth=depth, factor=factor * step, space=space, output=output)
                for color1, color2 in zip(colors, colors[1:]) for step in range(steps + 1)]
    gradient.append(interpolate_color(colors[-2], colors[-1], depth=depth, factor=100, space=space, output=output))

    return gradient


def half_color(*color: AnyColor, depth: int = 8, operation = BrightnessChange.DARKEN, output = RGBOut.HEX) -> HexOrTuple:
    """### Makes a color darker or brighter by half
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    Darken keeps half of each R, G, B value, so the color is half as bright. Brighten adds another
    half of each value on top, so the color is one and a half times as bright. Values can't go above
    the maximum, so a color that is already bright stops there and can come out a little paler.

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `operation` (BrightnessChange, optional): DARKEN or BRIGHTEN. Defaults to DARKEN.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: The color in one of the following formats:
        >>>   "c0ffed" | "#dec1de" | (192, 255, 237) | (0.8705882, 0.7568627, 0.8705882)

    ### Raises:
        TypeError: If `operation` isn't a BrightnessChange member
    """
    if not isinstance(operation, BrightnessChange):
        raise TypeError("operation must be a BrightnessChange member!")

    RGB = ih.check_color(color, normalized=True, depth=depth)
    darken = operation == BrightnessChange.DARKEN

    new_color = [i / 2 if darken else min(i * 1.5, 1.0) for i in RGB]
    #= Alternatives that are more literal to the title of the function but less useful
    # new_color = [i / 2 if darken else min(i * 2, 1.0) for i in RGB]
    # new_color = [max(i - 0.5, 0.0) if darken else min(i + 0.5, 1.0) for i in RGB]

    return ih.return_rgb(new_color, normalized_input=True, depth=depth, output=output)


def get_hue(*color: AnyColor, depth: int = 8, output = ScaleOut.DIRECT) -> int | float:
    """### Takes a color and returns its Hue
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "add1c7", "#effec7", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-360 degrees: \
            `ROUND` gives 0-359 and `DIRECT` 0-360 (360 excluded).

    ### Returns:
        int | float: Hue in the range given by `output`: an int for `ROUND`, a float for the others. \
            A gray has no hue and gets 0.
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True, depth=depth)

    # Get the minimum, maximum and their delta
    Cmax = max(R, G, B)
    Cmin = min(R, G, B)
    delta = Cmax - Cmin

    if delta == 0:
        H = 0.0
    # Calculate Hue depending on the color wheel degree of the given color
    elif R == Cmax:
        H = 60 * (((G - B) / delta) % 6)
    elif G == Cmax:
        H = 60 * (((B - R) / delta) + 2)
    else:
        H = 60 * (((R - G) / delta) + 4)

    # Rounding, and float noise like -1e-17 % 6 = 6.0, can reach 360 (1.0 normalized), which is the
    # same hue as 0. Wrap in the output's own scale.
    H = ih.return_scale((ih.wrap_hue(H) / 360,), output, scales=360)[0]
    return ih.wrap_hue(H, 1) if output == ScaleOut.NORMALIZED else ih.wrap_hue(H)


def color_change(
    *color: AnyColor,
    depth: int = 8,
    value: int | float = 5,
    operation = BrightnessChange.DARKEN,
    mode = ColorModel.RGB,
    output = RGBOut.HEX) -> HexOrTuple:
    """### Takes an RGB color and brightens/darkens it based on the value and mode
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `value` (int | float, optional): How much to brighten/darken the color, 0 or more. Defaults to 5.
            The value is in code values (0-255) for RGB and in percent (0-100) for the others. \
            Larger values stop at the min/max.
        `operation` (BrightnessChange, optional): DARKEN or BRIGHTEN. Defaults to DARKEN.
        `mode` (ColorModel, optional): RGB, HSL, HSV, HSP or HSI. Defaults to RGB.
        *     RGB adds `value` to (or subtracts it from) R, G and B, stopping at the min/max
        *     HSL changes the lightness by `value` percent: the color goes toward white or black
        *     HSV, HSP and HSI change the value, perceived brightness or intensity by `value` percent. \
                All three multiply R, G and B by the same number, so the hue and the saturation stay. \
                They differ in how big a step is: V is the largest of R, G and B, P is the perceived \
                brightness and I is the mean. Brightening stops when the largest of R, G and B reaches the max.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: The color in one of the following formats:
        >>>   "decade" | "#facade" | (222, 202, 222) | (0.9803921, 0.7921568, 0.8705882)

    ### Raises:
        TypeError: If `operation` isn't a BrightnessChange member, `mode` isn't a ColorModel member \
            or `value` isn't an int or a float
        ValueError: If `value` is below 0
    """
    if not isinstance(operation, BrightnessChange):
        raise TypeError("operation must be a BrightnessChange member!")
    if not isinstance(mode, ColorModel):
        raise TypeError("mode must be a ColorModel member!")
    value, = ih.check_numbers((value,), 1, "value")
    ih.check_limits((value,), ((0, inf),), ("value",))

    darken = operation == BrightnessChange.DARKEN

    if mode == ColorModel.RGB:
        RGB = ih.check_color(color, normalized=True, depth=depth)
        # The value is in code values of the bit depth. Stop at 0 and at the maximum.
        step = value / ((2 ** depth) - 1)
        new_color = [max(i - step, 0.0) if darken else min(i + step, 1.0) for i in RGB]
        return ih.return_rgb(new_color, normalized_input=True, depth=depth, output=output)

    # The hue models work on normalized values, so nothing is rounded between the two conversions.
    to_model, from_model = ih.model_converters(mode)
    H, S, W = to_model(*color, depth=depth, output=HueOut.NORMALIZED)
    # In HSP and HSI the brightest a hue and saturation allow is below 1 (see ih.max_brightness)
    W = max(W - value / 100, 0.0) if darken else min(W + value / 100, ih.max_brightness(H, S, mode))
    return from_model(H, S, W, depth=depth, output=output)


def saturate(
    *color: AnyColor,
    depth: int = 8,
    value: int | float = 5,
    mode = ColorModel.HSV,
    output = RGBOut.HEX) -> HexOrTuple:
    """### Get a more saturated version of given color.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "c0ffed", "#dec1de", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `value` (int | float, optional): How much to saturate the color, in percent: -100 or more. \
                A negative value desaturates, as `desaturate` does. Defaults to 5.
        `mode` (ColorModel, optional): RGB, HSL, HSV, HSP or HSI. Defaults to HSV.
        *     HSL, HSV, HSP and HSI add `value` percent to the saturation and keep the lightness, value, \
                perceived brightness or intensity. The saturation stops at 0 and at the most the color can \
                have inside the RGB range. A gray has no hue, so it stays gray.
        *     RGB uses the saturate() filter of Filter Effects with an amount of 100 + `value` percent: \
                it keeps the luminance and pushes R, G and B away from it, clamped to the min/max. \
                -100 gives the gray of the same luminance. \
                https://www.w3.org/TR/filter-effects-1/#funcdef-filter-saturate
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: The color in one of the following formats:
        >>>   "c0ffee" | "#decaff" | (192, 255, 238) | (0.8705882, 0.7921568, 1.0)

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member or `value` isn't an int or a float
        ValueError: If `value` is below -100
    """
    if not isinstance(mode, ColorModel):
        raise TypeError("mode must be a ColorModel member!")
    value, = ih.check_numbers((value,), 1, "value")
    # The filter's amount (100 + value percent) can't be negative
    ih.check_limits((value,), ((-100, inf),), ("value",))
    change = value / 100

    RGB = ih.check_color(color, normalized=True, depth=depth)

    if mode == ColorModel.RGB:
        # Filter functions work on the sRGB values as they are:
        # https://www.w3.org/TR/filter-effects-1/#FilterProperty
        new_color = ih.color_matrix(RGB, ih.saturate_matrix(1 + change))
        return ih.return_rgb(new_color, normalized_input=True, depth=depth, output=output)

    # A gray has no hue, so it stays gray. Raising its saturation would color it with hue 0 (red).
    # CSS Color 4, 4.4.1: https://www.w3.org/TR/css-color-4/#powerless
    if max(RGB) == min(RGB):
        return ih.return_rgb(RGB, normalized_input=True, depth=depth, output=output)

    # Normalized values, so nothing is rounded between the two conversions
    to_model, from_model = ih.model_converters(mode)
    H, S, W = to_model(*color, depth=depth, output=HueOut.NORMALIZED)
    # In HSP and HSI the most saturation a hue and brightness allow is below 1 (see ih.max_saturation)
    S = max(min(S + change, ih.max_saturation(H, W, mode)), 0.0)
    return from_model(H, S, W, depth=depth, output=output)


def desaturate(
    *color: AnyColor,
    depth: int = 8,
    value: int | float = 5,
    mode = ColorModel.HSV,
    output = RGBOut.HEX) -> HexOrTuple:
    """### Get a more desaturated version of a given color.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `value` (int | float, optional): How much to desaturate the color, in percent: 100 or less. \
                A negative value saturates, as `saturate` does. Defaults to 5.
        `mode` (ColorModel, optional): RGB, HSL, HSV, HSP or HSI. Defaults to HSV.
        *     HSL, HSV, HSP and HSI subtract `value` percent from the saturation and keep the lightness, \
                value, perceived brightness or intensity
        *     RGB uses the saturate() filter of Filter Effects with an amount of 100 - `value` percent: \
                it keeps the luminance and pulls R, G and B toward it. 100 gives the gray of the same luminance. \
                https://www.w3.org/TR/filter-effects-1/#funcdef-filter-saturate
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: The color in one of the following formats:
        >>>   "c0ffed" | "#dec1de" | (192, 255, 237) | (0.8705882, 0.7568627, 0.8705882)

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member or `value` isn't an int or a float
        ValueError: If `value` is above 100
    """
    value, = ih.check_numbers((value,), 1, "value")
    return saturate(*color, depth=depth, value=-value, mode=mode, output=output)


def complementary_color(*color: AnyColor, depth: int = 8, output = RGBOut.HEX) -> HexOrTuple:
    """### Create the complementary color of "color".
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "add1c7", "#effec7", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: The color in one of the following formats:
        >>>   "dec0de" | "#0ff1ce" | (222, 192, 222) | (0.0705882, 0.94509803, 0.8078431)
    """
    # Get the color at the opposite side of the color wheel
    H, S, L = co.rgb_to_hsl(*color, depth=depth, output=HueOut.NORMALIZED)
    H = ih.wrap_hue(H + 0.5, 1)

    return co.hsl_to_rgb(H, S, L, depth=depth, output=output)


def monochrome_scheme(
    *color: AnyColor,
    depth: int = 8,
    new_colors: int = 4,
    seed: int | None = None,
    mode = ColorModel.HSL,
    output = RGBOut.HEX) -> list[HexOrTuple]:
    """### Return `new_colors` colors in the same hue with varying saturation/lightness.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "decade", "#facade", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `new_colors` (int, optional): How many new colors to be generated, at most 95. Defaults to 4.
        `seed` (int, optional): Use if you want to get the same colors every time. Defaults to None (different).
        `mode` (ColorModel, optional): RGB, HSL, HSV, HSP or HSI. Defaults to HSL.
        *     HSL, HSV, HSP and HSI give each new color the hue of `color` and a random saturation and \
                lightness, value, perceived brightness or intensity. In HSP and HSI the brightness is lowered \
                when the hue and saturation can't be that bright inside the RGB range.
        *     RGB mixes `color` with random grays (tints, tones and shades), which keeps its hue: the random \
                saturation is how much of `color` is kept and the random lightness is the gray's.
        *     A gray has no hue, so in every mode a gray input returns a gray scheme.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        list: Returns a list containing colors in one of the following formats:
        >>>   "add1c7" | "#AABBCC" | (173, 209, 199) | (0.9372549, 0.9960784, 0.7803921)

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member or `new_colors` isn't an int
        ValueError: If `new_colors` is outside the range 0-95
    """
    if not isinstance(mode, ColorModel):
        raise TypeError("mode must be a ColorModel member!")

    # The saturation and lightness of the new colors are picked without repeats from 5-99
    value_range = (5, 99)
    new_colors, = ih.check_numbers((new_colors,), 1, "new_colors")
    if not isinstance(new_colors, int):
        raise TypeError(f"new_colors must be an int, got {new_colors}!")
    ih.check_limits((new_colors,), ((0, value_range[1] - value_range[0] + 1),), ("new_colors",))

    RGB = ih.check_color(color, normalized=True, depth=depth)
    H = get_hue(*color, depth=depth, output=ScaleOut.NORMALIZED)

    # A generator of its own, so the seed doesn't change the caller's random numbers.
    # Random(seed) gives the same numbers as random.seed(seed), so a seed still gives the same colors.
    rng = random.Random(seed)
    # Get values for the saturation and the lightness of the new colors. Grayish (S < 30) and very
    # dark (L < 15) colors are made rarer, but still possible.
    values_s = ih.pick_random_values(rng, value_range, new_colors, threshold=30)
    values_l = ih.pick_random_values(rng, value_range, new_colors, threshold=15)

    new_rgb = [ih.scheme_color(RGB, H, sat / 100, light / 100, model=mode, depth=depth)
               for sat, light in zip(values_s, values_l)]
    return [ih.return_rgb(i, normalized_input=True, depth=depth, output=output) for i in new_rgb]


def monochrome_scheme_alt(
    *color: AnyColor,
    depth: int = 8,
    new_colors: int = 4,
    step: float | None = None,
    growth: float = 1.0,
    step_variation: float = 0.0,
    saturation_variation: float = 0.35,
    seed: int | None = 57,
    lightness_range: tuple = (0.1, 0.9),
    keep_chroma: bool = False,
    output = RGBOut.HEX) -> list[HexOrTuple]:
    """### Return `new_colors` with the same Hue and HSL Lightness spaced around the input's.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    The lightness values lie in `lightness_range`, starting `step` away from the input's lightness on \
        both sides (an input outside the range starts from its nearest end). When they don't all fit, \
        the gaps shrink. With the defaults, the input and the 4 colors get 5 evenly spaced lightness \
        values and random saturations based on `seed` (`None` for random). A gray (S = 0) gives grays.

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255 or \
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255).
        `new_colors` (int, optional): The number of colors for the scheme to produce. Defaults to 4.
        `step` (float | None, optional): The HSL lightness gap between the input and its nearest colors. \
                Smaller steps keep the colors closer to the input. None spaces the input and the colors \
                evenly over `lightness_range`. Defaults to `None`.
        `growth` (float, optional): Each further gap is `growth` times the one before it. 1 gives even gaps; \
                above 1 the colors spread out faster the farther they are from the input, below 1 they bunch \
                up. Defaults to 1.
        `step_variation` (float, optional): Each gap is random, up to +/- this much from its size. \
                Its random numbers changes saturations too. Defaults to 0 - no variation.
        `saturation_variation` (float[0.0, 1.0], optional): Each color's saturation is random, \
                up to +/- this value from what `keep_chroma` gives it. A gray stays gray. \
                0 turns it off. Defaults to 0.35.
        `seed` (int | None, optional): Makes both variations reproducible. None gives different colors on \
                every call. Defaults to 57.
        `lightness_range` (tuple, optional): The lowest and the highest HSL lightness, in range 0-1. \
                At 0 every color is black, at 1 - white. Defaults to `(0.1, 0.9)`.
        `keep_chroma` (bool, optional): False keeps the input's HSL saturation. True keeps its chroma \
                (colorfulness) as far as each lightness allows it. Defaults to `False`.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        list: Returns a list containing colors in one of the following formats:
        >>>   "decade" | "#facade" | (222, 202, 222) | (0.9803921, 0.7921568, 0.8705882)

    ### Raises:
        TypeError: If `new_colors` isn't an int
        ValueError: If `new_colors` is below 1, `step`, `step_variation` or `saturation_variation` is below 0, \
            `growth` isn't above 0, or `lightness_range` isn't (low, high) with 0 <= low <= high <= 1
    """
    low, high = lightness_range
    new_colors, = ih.check_numbers((new_colors,), 1, "new_colors")
    if not isinstance(new_colors, int):
        raise TypeError(f"new_colors must be an int, got {new_colors}!")
    ih.check_limits((new_colors,), ((1, inf),), ("new_colors",))
    if step is not None and step < 0:
        raise ValueError(f"step must be 0 or more, got {step}!")
    if growth <= 0:
        raise ValueError(f"growth must be above 0, got {growth}!")
    if step_variation < 0 or saturation_variation < 0:
        raise ValueError("step_variation and saturation_variation must be 0 or more!")
    if not 0 <= low <= high <= 1:
        raise ValueError(f"lightness_range must be (low, high) with 0 <= low <= high <= 1, got {lightness_range}!")

    H, S, L = co.rgb_to_hsl(*color, depth=depth, output=HueOut.NORMALIZED)
    step = (high - low) / (new_colors + 1) if step is None else step
    start = min(max(L, low), high)

    # A generator of its own, so the seed doesn't change the caller's random numbers
    rng = random.Random(seed)
    lightness = ih.scheme_lightness(start, new_colors, step, growth, step_variation, lightness_range, rng)

    if keep_chroma:
        # HSL chroma is S x (1 - |2L - 1|), so the same saturation is more colorful near 0.5 than near 0 or 1
        chroma = S * (1 - abs(2 * L - 1))
        saturations = [min(1.0, chroma / max(1 - abs(2 * light - 1), 1e-9)) for light in lightness]
    else:
        saturations = [S] * new_colors
    # A gray has no hue, so it gets no saturation: with hue 0 it would turn red.
    # CSS Color 4, 4.4.1: https://www.w3.org/TR/css-color-4/#powerless
    if saturation_variation and S > 0:
        saturations = [rng.uniform(max(sat - saturation_variation, 0.0), min(sat + saturation_variation, 1.0))
                       for sat in saturations]

    return [co.hsl_to_rgb(H, sat, light, depth=depth, output=output) for sat, light in zip(saturations, lightness)]


def analogous_scheme(
    *color: AnyColor,
    depth: int = 8,
    output_colors: int = 3,
    seed: int | None = None,
    lightness_range: tuple = (5, 100),
    saturation_range: tuple = (5, 100),
    mode = ColorModel.HSL,
    output = RGBOut.HEX) -> list[HexOrTuple]:
    """### Return `output_colors` colors with the input's hue and the hues 30 degrees from it on each side, \
        with varying saturation/lightness. The input color is one of them, in the middle.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "decade", "#facade", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output_colors` (int, optional): How many colors to return, the input one included. Defaults to 3.
        `seed` (int, optional): Use if you want to get the same colors every time. Defaults to None (different).
        `lightness_range` (tuple, optional): The lowest and the highest lightness (value, perceived brightness \
            or intensity) of the new colors, as ints in range 0-100, both included. Below 15 is rarer. \
            Defaults to (5, 100).
        `saturation_range` (tuple, optional): The lowest and the highest saturation of the new colors, as ints \
            in range 0-100, both included. Below 30 is rarer. Defaults to (5, 100).
        `mode` (ColorModel, optional): RGB, HSL, HSV, HSP or HSI. Defaults to HSL.
        *     HSL, HSV, HSP and HSI give the new colors the input's hue, or that hue +/- 30 degrees, and a random \
                saturation and lightness, value, perceived brightness or intensity. In HSP and HSI the \
                brightness is lowered when the hue and saturation can't be that bright inside the RGB range.
        *     RGB turns the input with the hue-rotate() filter of Filter Effects by 0 or +/- 30 degrees, and \
                mixes it with random grays (tints, tones and shades): the random saturation is how much of the \
                color is kept and the random lightness is the gray's. The filter keeps the luminance, and its \
                rotation isn't the HSL/HSV hue angle: 30 degrees can move the HSV hue by more or less than 30. \
                https://www.w3.org/TR/filter-effects-1/#funcdef-filter-hue-rotate
        *     A gray has no hue, so in every mode a gray gives grays.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        list: Returns list of colors in one of the following formats:
        >>>   "add1c7" | "#AABBCC" | (173, 209, 199) | (0.9372549, 0.9960784, 0.7803921)

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member, a range isn't two ints or `output_colors` isn't an int
        ValueError: If a range is outside 0-100 or reversed, or `output_colors` is below 1 or needs more \
            values than a range has
    """
    if not isinstance(mode, ColorModel):
        raise TypeError("mode must be a ColorModel member!")

    # The lightness and saturation for the new colors is picked without repeats from these ranges
    lightness_range  = ih.check_percent_range(lightness_range, "lightness_range")
    saturation_range = ih.check_percent_range(saturation_range, "saturation_range")
    # One more than the values in the smaller range: the input is one of the colors
    max_colors = min(high - low + 1 for low, high in (lightness_range, saturation_range)) + 1
    output_colors, = ih.check_numbers((output_colors,), 1, "output_colors")
    if not isinstance(output_colors, int):
        raise TypeError(f"output_colors must be an int, got {output_colors}!")
    ih.check_limits((output_colors,), ((1, max_colors),), ("output_colors",))

    RGB = ih.check_color(color, normalized=True, depth=depth)
    H = get_hue(*color, depth=depth, output=ScaleOut.NORMALIZED)

    # A generator of its own, so the seed doesn't change the caller's random numbers.
    # Random(seed) gives the same numbers as random.seed(seed), so a seed still gives the same colors.
    rng = random.Random(seed)
    # Get values for the saturation and the lightness of the new colors. Grayish (S < 30) and very
    # dark (L < 15) colors are made rarer, but still possible, inside the ranges.
    values_l = ih.pick_random_values(rng, lightness_range,  output_colors - 1, threshold=15)
    values_s = ih.pick_random_values(rng, saturation_range, output_colors - 1, threshold=30)

    # The number of colors to generate for each hue: the input's hue, +30 degrees and -30 degrees
    hue_colors = output_colors // 3 - 1 if output_colors % 3 == 0 else output_colors // 3
    hue1_colors = output_colors // 3 + 1 if output_colors % 3 == 2 else output_colors // 3
    hue2_colors = output_colors // 3
    angles = [0] * hue_colors + [30] * hue1_colors + [-30] * hue2_colors

    new_rgb = []
    for angle, sat, light in zip(angles, values_s, values_l):
        # RGB mode turns the color itself; the hue models use the turned hue
        turned = ih.color_matrix(RGB, ih.hue_rotate_matrix(angle)) if mode == ColorModel.RGB else RGB
        new_hue = (H + angle / 360) % 1
        new_rgb.append(ih.scheme_color(turned, new_hue, sat / 100, light / 100, model=mode, depth=depth))

    # +30 degrees first, then the input's hue with the input in the middle, then -30 degrees
    minus_start = hue_colors + hue1_colors
    rgb_colors = new_rgb[hue_colors:minus_start] + new_rgb[:hue_colors] + new_rgb[minus_start:]
    rgb_colors.insert(len(rgb_colors) // 2, RGB)

    return [ih.return_rgb(i, normalized_input=True, depth=depth, output=output) for i in rgb_colors]


def triadic_scheme(
    *color: AnyColor,
    depth: int = 8,
    angle: int = 120,
    complementary: bool = True,
    output = RGBOut.HEX) -> list[HexOrTuple]:
    """### Return two colors forming a triad or a split complementary with the input color.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "c0ffed", "#dec1de", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `angle` (int | float, optional): The angle in degrees, in range 0-120. If no angle is specified, \
            120 degree angle will be used which will generate the triadic scheme. If angle != 120, \
            2 new colors will be generated equally distanced from the input color.
        `complementary` (bool, optional): If True, the new colors will be split complementary (on the opposite
            side of the color wheel) of the input color. Otherwise, the new colors will be analogous. Defaults to True.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        list: A list containing the 2 new colors in one of the following formats:
        >>>   "c0ffee" | "#decaff" | (192, 255, 238) | (0.8705882, 0.7921568, 1.0)

    ### Raises:
        TypeError: If `angle` isn't an int or a float
        ValueError: If `angle` is outside 0-120
    """
    angle, = ih.check_numbers((angle,), 1, "angle")
    ih.check_limits((angle,), ((0, 120),), ("angle",))

    # Convert color to HSL
    H, S, L = co.rgb_to_hsl(*color, depth=depth, output=HueOut.NORMALIZED)
    angle /= 360    # The angle in turns

    if complementary:
        angle /= 2
        H += 0.5    # Go to the opposite side of the color wheel

    # Calculate Hues with equal distance from H in opposite directions
    hues = (ih.wrap_hue(H - angle, 1), ih.wrap_hue(H + angle, 1))
    return [co.hsl_to_rgb(hue, S, L, depth=depth, output=output) for hue in hues]


def tetradic_scheme(*color: AnyColor, depth: int = 8, angle: int = 30, output = RGBOut.HEX) -> list[HexOrTuple]:
    """### Return three colors forming a tetrad with the input color. \
        Tetradic scheme is basically a double split complementary color scheme.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `angle` (int | float, optional): The angle to subtract from the adjacent colors hues [-90...90].
            You can use an angle of zero to generate a square tetrad.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        list: A list containing the 3 new colors in one of the following formats:
        >>>   "decade" | "#facade" | (222, 202, 222) | (0.9803921, 0.7921568, 0.8705882)

    ### Raises:
        TypeError: If `angle` isn't an int or a float
        ValueError: If `angle` is outside -90 to 90
    """
    angle, = ih.check_numbers((angle,), 1, "angle")
    ih.check_limits((angle,), ((-90, 90),), ("angle",))

    # Convert color to HSL
    H, S, L = co.rgb_to_hsl(*color, depth=depth, output=HueOut.NORMALIZED)

    # Calculate the 3 new Hues, in turns
    hues = (H + (90 - angle) / 360, H + 0.5, H + (270 - angle) / 360)
    return [co.hsl_to_rgb(ih.wrap_hue(hue, 1), S, L, depth=depth, output=output) for hue in hues]


def convert_bit_depth(*color: AnyColor, base_depth: int | float, target_depth: int | float, output = RGBOut.HEX) -> HexOrTuple:
    """### Converts a color to a different bit depth. Ex. 8-bit color in range 0-255 to 10-bit in range 0-1023

    ### Args:
        `color` (AnyColor): String "c0ffed", "#dec1de", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `base_depth` (int | float): The bit depth of the input color
        `target_depth` (int | float): The target bit depth
        `output` (RGBOut, optional): The output format, see `RGBOut`, for the target bit depth.

    ### Returns:
        HexOrTuple: The input color in the target bit depth
    """
    base_depth, target_depth = ih.check_depth(base_depth), ih.check_depth(target_depth)
    color = ih.check_color(color, depth=base_depth)
    rgb_color = [ih.round_half_up((2 ** target_depth - 1) / (2 ** base_depth - 1) * i) for i in color]
    return ih.return_rgb(rgb_color, depth=target_depth, output=output)


def alpha_blend(
    color1: ColorSeq,
    color2: ColorSeq,
    color1_alpha: int | float,
    color2_alpha: int | float,
    depth: int = 8,
    output = RGBOut.HEX) -> tuple[HexOrTuple, str | int | float]:
    """### Places color1 over color2 (alpha compositing) and returns the resulting color and its alpha
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    Simple alpha compositing (source-over) from W3C Compositing and Blending Level 1, 5.1:
        https://www.w3.org/TR/compositing-1/#simplealphacompositing

    ### Args:
        `color1, color2` (ColorSeq): color1 is placed over color2 (the backdrop)
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff"
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements
                                are either int in range 0-255 or float in range 0-1

        `color1_alpha, color2_alpha` (int | float): The opacity of each color, from 0 (fully transparent) to \
            fully opaque: an int in range 0-100 or a float in range 0-1
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`. The alpha is returned in the same \
            form as each of R, G and B: `HEX` and `HEXP` give it as hex digits with no pound sign, "b8".

    ### Returns:
        tuple: The resulting color and its alpha. If both alphas are 0, nothing is visible: the color is black and \
            the alpha is 0.
        >>> alpha_blend((255, 128, 0), (255, 255, 255), 0.2, 0.8, output=RGBOut.ROUND)
        ((255, 225, 194), 214)
        >>> alpha_blend("ff8000", "ffffff", 20, 80)
        ('ffe1c2', 'd6')
    """
    # The formulas use normalized values (in range[0, 1]) and W3C's names:
    # alpha_s: source (color1, on top), alpha_b: backdrop (color2, below), alpha_o: output.
    RGB_s   = ih.check_color(color1, normalized=True, depth=depth)
    RGB_b   = ih.check_color(color2, normalized=True, depth=depth)
    alpha_s = ih.check_percent(color1_alpha)
    alpha_b = ih.check_percent(color2_alpha)

    # The alpha of the result: color1 covers alpha_s, and color2 covers
    # its own alpha_b of what color1 leaves uncovered (1 - alpha_s).
    alpha_o = alpha_s + alpha_b * (1 - alpha_s)
    # Each color counts as much as it covers: color1 x alpha_s + color2 x alpha_b x (1 - alpha_s).
    # This is the premultiplied result, and dividing it by the result's alpha gives the color itself.
    # With alpha_o 0 nothing is covered: the premultiplied value is 0 and stays as it is.
    premultiplied = [i * alpha_s + j * alpha_b * (1 - alpha_s) for i, j in zip(RGB_s, RGB_b)]
    new_color     = [i / alpha_o for i in premultiplied] if alpha_o else premultiplied

    return (ih.return_rgb(new_color, normalized_input=True, depth=depth, output=output),
            ih.return_alpha(alpha_o, depth=depth, output=output))


def blend(
    color1: ColorSeq,
    color2: ColorSeq,
    color1_alpha: int | float = 100,
    color2_alpha: int | float = 100,
    percent: int | float = 50,
    depth: int = 8,
    output = RGBOut.HEX) -> tuple[HexOrTuple, str | int | float]:
    """### Mixes color1 and color2, each with its alpha, and returns the resulting color and its alpha
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    Interpolation with alpha from CSS Color 4, 13.5: each color is multiplied by its alpha (premultiplied), \
        the premultiplied colors and the alphas are mixed, and the result is divided by the mixed alpha. \
        This way a fully transparent color doesn't pull the mix toward its own color.
        https://www.w3.org/TR/css-color-4/#interpolation-alpha

    ### Args:
        `color1, color2` (ColorSeq):
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff"
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements
                                are either int in range 0-255 or float in range 0-1

        `color1_alpha, color2_alpha` (int | float, optional): The opacity of each color, from 0 (fully \
            transparent) to fully opaque: an int in range 0-100 or a float in range 0-1. \
            Defaults to 100 (fully opaque).
        `percent` (int | float, optional): How far the mix goes from color1 to color2: 0 gives color1 and 100 \
            gives color2. An int in range 0-100 or a float in range 0-1. Defaults to 50 (equal parts).
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`. The alpha is returned in the same \
            form as each of R, G and B: `HEX` and `HEXP` give it as hex digits with no pound sign, "b8".

    ### Returns:
        tuple: The resulting color and its alpha. If the mixed alpha is 0, nothing is visible: the color is black \
            and the alpha is 0.
        >>> blend((0.5, 0.0, 0.2), (1.0, 1.0, 0.6), output=RGBOut.NORMALIZED)
        ((0.75, 0.5, 0.4), 1.0)
    """
    RGB1 = ih.check_color(color1, normalized=True, depth=depth)
    RGB2 = ih.check_color(color2, normalized=True, depth=depth)
    alpha1, alpha2, weight = (ih.check_percent(i) for i in (color1_alpha, color2_alpha, percent))

    # Mix the alphas and the premultiplied colors
    alpha = alpha1 + weight * (alpha2 - alpha1)
    premultiplied = [i * alpha1 + weight * (j * alpha2 - i * alpha1) for i, j in zip(RGB1, RGB2)]
    # Undo the premultiplication. With alpha 0 the premultiplied value is kept as it is (it is 0).
    new_color = [i / alpha for i in premultiplied] if alpha else premultiplied

    return (ih.return_rgb(new_color, normalized_input=True, depth=depth, output=output),
            ih.return_alpha(alpha, depth=depth, output=output))
