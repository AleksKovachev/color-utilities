"""A collection of useful functions for working with colors"""
# pylint: disable=invalid-name, unpacking-non-sequence, unsubscriptable-object
import random
from . import internal_helpers as ih
from . import converters as co
from .constants import (RGBOut, HueOut, ScaleOut, BrightnessChange, BrightnessMethod, ColorModel, MixSpace,
                        SRGB_SLOPE, SRGB_ENCODED_THRESHOLD)
from .types import Color, Color_seq


def get_color_brightness(
    *color: Color,
    depth: int = 8,
    method: BrightnessMethod = BrightnessMethod.CIE_LIGHTNESS,
    output: ScaleOut = ScaleOut.DIRECT) -> int | float:
    """### Get the brightness value of a color
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "c0ffee", "#decaff", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `method` (BrightnessMethod, optional): How to measure the brightness. Defaults to CIE_LIGHTNESS (L*).
        `output` (ScaleOut, optional): Either "normalized", "round" or "direct"
        *     normalized returns a float in range 0-1
        *     round returns an integer in range 0-100
        *     direct returns a float in range 0-100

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
        # Relative Luminance (Linear RGB)
        case BrightnessMethod.RELATIVE_LUMINANCE:
            # Apply gamma before doing calculations
            # TODO: Use tf.srgb
            R, G, B = (((i + 0.055) / 1.055) ** 2.4 if i > SRGB_ENCODED_THRESHOLD else i / SRGB_SLOPE
                       for i in (R, G, B))
            brightness = (0.2126 * R) + (0.7152 * G) + (0.0722 * B)
        # L* from L*ab
        case BrightnessMethod.CIE_LIGHTNESS:
            # Apply gamma before doing calculations
            # TODO: Use tf.srgb
            R, G, B = (((i + 0.055) / 1.055) ** 2.4 if i > SRGB_ENCODED_THRESHOLD else i / SRGB_SLOPE
                       for i in (R, G, B))
            Y =(0.2126 * R) + (0.7152 * G) + (0.0722 * B)
            brightness = (Y * (24389 / 27) if Y <= 216 / 24389 else Y ** (1 / 3) * 116 - 16) /100
        # Gray in PDF (ISO 32000-1, 10.3.2) and PostScript (PLRM 7.2.1), on the encoded values
        # https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
        # https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        case BrightnessMethod.PDF_GRAY:
            brightness = (0.3 * R) + (0.59 * G) + (0.11 * B)

    return ih.return_scalar(brightness, normalized_input=True, output=output)


def get_mean_color(
    *colors: Color,
    depth: int = 8,
    space: MixSpace = MixSpace.SRGB,
    output: RGBOut = RGBOut.HEX):
    """### Calculates the mean (average) color of multiple sRGB colors
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `colors` (Color): Input colors as string "c0ffee", "#decaff", consecutive values either int
            in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `space` (MixSpace, optional): The color space the mean is taken in. Defaults to SRGB.
        *     SRGB averages the gamma-encoded values as they are: black and white give (128, 128, 128)
        *     SRGB_LINEAR averages linear light, as colored lights mix: black and white give (188, 188, 188)
        *     LAB averages CIE L*a*b* (CSS D50 white, as in CSS): black and white give (119, 119, 119)
        *     A Lab mean outside the RGB range is clamped
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        str | tuple[r, g, b]: Returns a tuple with colors in one of the following formats:
        >>>   "c0ffee" | "#dec1de" | (192, 255, 237) | (0.8705882, 0.7568627, 0.8705882)

    ### Raises:
        TypeError: If `space` isn't a MixSpace member
        ValueError: If there are no colors, or the consecutive values don't make whole colors (their count \
            isn't a multiple of 3)
    """
    if not isinstance(space, MixSpace):
        raise TypeError("space must be a MixSpace member!")
    rgb_colors  = []    # The final colors to be processed
    ints_floats = []    # Collecting ints and floats in pairs of 3 to be added to rgb_colors

    # Collect the colors, as unrounded values of the bit depth
    for color in colors:
        if isinstance(color, (str, tuple, list)):
            rgb_colors.append(ih.check_color(color, depth=depth, round_output=False))
        elif isinstance(color, (int, float)):
            ih.integers_floats(ints_floats, color)
        else:
            raise ValueError("Incorrect colors input!")

    # Add the ints/floats pairs to the rgb_colors list
    if ints_floats:
        for lst in ints_floats:
            if len(lst) != 3:
                raise ValueError(f"Loose R, G, B values must come in groups of 3, but {lst} is left over!")
            rgb_colors.append(ih.check_color(lst, depth=depth, round_output=False))
    if not rgb_colors:
        raise ValueError("get_mean_color needs at least one color!")

    converted = [ih.srgb_to_space(RGB, space, depth=depth) for RGB in rgb_colors]
    mean = tuple(sum(channel) / len(channel) for channel in zip(*converted))
    # Unrounded: return_rgb rounds the mean for the output
    return ih.return_rgb(ih.space_to_srgb(mean, space, depth=depth), depth=depth, output=output)


def interpolate_color(
    color1: Color_seq,
    color2: Color_seq,
    depth: int = 8,
    factor: int | float = 50,
    space: MixSpace = MixSpace.SRGB,
    output: RGBOut = RGBOut.HEX):
    """### Creates a median color between color1 and color2 based on the factor
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color1, color2` (str | tuple | list):
        *       `str`: Strings should be passed in the form of a hex color "add1c7" or "#effec7"
        *       `tuple | list`: These shuold be passed ordered as (R, G, B) where all elements
                                are either int in range 0-255 or float in range 0-1

        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `factor` (int | float, optional): Range 0-100. 0 == color1, 100 == color2. Defaults to 50.
        `space` (MixSpace, optional): The color space the colors are mixed in, as in `get_mean_color`. \
            Defaults to SRGB, the gamma-encoded values as they are.
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffee
        *     hexp returns a hex string color in the form of #decaff
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        str | tuple[r, g, b]: Returns a tuple with colors in one of the following formats:
        >>>   "dec0de" | "#0ff1ce" | (222, 192, 222) | (0.0705882, 0.94509803, 0.8078431)

    ### Raises:
        TypeError: If `space` isn't a MixSpace member
    """
    if not 0 <= factor <= 100:  # Check factor validity
        raise ValueError("factor must be int | float in range 0-100")
    if depth % 1 != 0:
        raise ValueError("Depth value must be an integer number passed either as int or float")

    # Check color integrity, and convert to the space the colors are mixed in
    converted1 = ih.srgb_to_space(ih.check_color(color1, depth=depth, round_output=False), space, depth=depth)
    converted2 = ih.srgb_to_space(ih.check_color(color2, depth=depth, round_output=False), space, depth=depth)

    percent = factor / 100  # Get the factor as e percentage value
    mix = tuple(converted1[i] + percent * (converted2[i] - converted1[i]) for i in range(3))
    return ih.return_rgb(ih.space_to_srgb(mix, space, depth=depth), depth=depth, output=output)

# TODO: Make it so that instead of passing color1 and color2, any number of colors can be passed and the function
    #= would generate len(steps) number of colors between all input colors
def get_gradient(
    color1: Color_seq,
    color2: Color_seq,
    depth: int = 8,
    steps: int = 4,
    include_inputs: bool = False,
    space: MixSpace = MixSpace.SRGB,
    output: RGBOut = RGBOut.HEX):
    """### Calculates len(steps) number of equaly spaced RGB colors between color1 and color2
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color1, color2` (str | tuple | list):
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff"
        *       `tuple | list`: These shuold be passed ordered as (R, G, B) where all elements
                                are either int in range 0-255 or float in range 0-1

        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `steps` (int, optional): The number of new colors to be generated. Defaults to 4
        `include_inputs` (bool, optional): If true, the input colors will be included in the final color tuple.
            `N/B`: Using this option will make the final tuple length `number of steps + 2`
        `space` (MixSpace, optional): The color space the colors are spaced evenly in, as in `get_mean_color`. \
            Defaults to SRGB, the gamma-encoded values as they are.

        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of dec0de
        *     hexp returns a hex string color in the form of #0ff1ce
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        list: Returns a list with colors in one of the following formats:
        >>>   "decade" | "#facade" | (222, 202, 222) | (0.9803921, 0.7921568, 0.8705882)

    ### Raises:
        TypeError: If `space` isn't a MixSpace member
    """
    # Check color integrity, and convert to the space the colors are spaced in
    RGB1 = ih.check_color(color1, depth=depth, round_output=False)
    RGB2 = ih.check_color(color2, depth=depth, round_output=False)
    converted1 = ih.srgb_to_space(RGB1, space, depth=depth)
    converted2 = ih.srgb_to_space(RGB2, space, depth=depth)

    steps += 1  # The new colors split the way from color1 to color2 into steps + 1 parts

    # The change of each component from one color to the next
    delta = tuple((converted2[channel] - converted1[channel]) / steps for channel in range(3))

    # Get all new colors in `space`, then convert them back
    steps_in_space = [tuple(converted1[channel] + delta[channel] * step for channel in range(3))
                      for step in range(1, steps)]
    gradient = [ih.return_rgb(ih.space_to_srgb(color, space, depth=depth), depth=depth, output=output)
                for color in steps_in_space]
    # The inputs as they are, without a round trip through `space`
    if include_inputs:
        gradient.insert(0, ih.return_rgb(RGB1, depth=depth, output=output))
        gradient.append(ih.return_rgb(RGB2, depth=depth, output=output))

    return gradient


def get_gradient_alt(
    color1: Color_seq,
    color2: Color_seq,
    depth: int = 8,
    steps: int = 4,
    include_inputs: bool = False,
    space: MixSpace = MixSpace.SRGB,
    output: RGBOut = RGBOut.HEX):
    """### Calculates len(steps) number of equaly spaced RGB colors between color1 and color2
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color1, color2` (str | tuple | list):
        *       `str`: Strings should be passed in the form of a hex color "c0ffed" or "#dec1de"
        *       `tuple | list`: These shuold be passed ordered as (R, G, B) where all elements
                                are either int in range 0-255 or float in range 0-1

        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `steps` (int, optional): The number of new colors to be generated. Defaults to 4
        `include_inputs` (bool, optional): If true, the input colors will be included in the final color tuple.
            `N/B`: Using this option will make the final tuple length `number of steps + 2`
        `space` (MixSpace, optional): The color space the colors are spaced evenly in, as in `get_mean_color`. \
            Defaults to SRGB, the gamma-encoded values as they are.

        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of add1c7
        *     hexp returns a hex string color in the form of #effec7
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        str | tuple[r, g, b]: Returns a tuple with colors in one of the following formats:
        >>>   "c0ffee" | "#decaff" | (192, 255, 238) | (0.8705882, 0.7921568, 1.0)

    ### N/B: Although this function is much simpler than get_gradient, it runs ~3.23 times slower
    """
    steps += 2  # Add 2 steps to compensate for input colors
    factor = (1 / (steps - 1)) * 100

    grads = [interpolate_color(color1, color2, factor=min(factor * i, 100), depth=depth, space=space, output=output)
             for i in range(steps)]

    return grads if include_inputs else grads[1:-1]


def half_color(
    *color: Color,
    depth: int = 8,
    operation: BrightnessChange = BrightnessChange.DARKEN,
    output: RGBOut = RGBOut.HEX):
    """### Makes a color darker or brighter by half
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    Darken keeps half of each R, G, B value, so the color is half as bright. Brighten adds another
    half of each value on top, so the color is one and a half times as bright. Values can't go above
    the maximum, so a color that is already bright stops there and can come out a little paler.

    ### Args:
        `color` (Color): String "dec0de", "#0ff1ce", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `operation` (BrightnessChange, optional): DARKEN or BRIGHTEN. Defaults to DARKEN.
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        str | tuple[r, g, b]: Returns a tuple with colors in one of the following formats:
        >>>   "c0ffed" | "#dec1de" | (192, 255, 237) | (0.8705882, 0.7568627, 0.8705882)

    ### Raises:
        TypeError: If `operation` isn't a BrightnessChange member
    """
    if not isinstance(operation, BrightnessChange):
        raise TypeError("operation must be a BrightnessChange member!")

    RGB = ih.check_color(color, normalized=True, depth=depth)
    darken = operation == BrightnessChange.DARKEN

    new_color = [i / 2 if darken else min(i * 1.5, 1.0) for i in RGB]
    #= Alternatives that are more literal to the title of the function but less usefull
    # new_color = [i / 2 if darken else min(i * 2, 1.0) for i in RGB]
    # new_color = [max(i - 0.5, 0.0) if darken else min(i + 0.5, 1.0) for i in RGB]

    return ih.return_rgb(new_color, normalized_input=True, depth=depth, output=output)


def get_hue(*color: Color, depth: int = 8, output: ScaleOut = ScaleOut.DIRECT) -> int | float:
    """### Takes a color and returns its Hue
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "add1c7", "#effec7", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (ScaleOut, optional): Either "normalized", "round" or "direct"
        *     normalized returns a float in range 0-1
        *     round returns an integer in range 0-359
        *     direct returns a float in range 0-360 (360 excluded)

    ### Returns:
        int | float: Hue in the range given by `output`
    """
    # Check color integrity
    R, G, B = ih.check_color(color, normalized=True, depth=depth)

    # Get the minimum, maximum and thir delta
    Cmax = max(R, G, B)
    Cmin = min(R, G, B)
    delta = Cmax - Cmin

    if delta == 0:
        return 0

    # Calculate Hue depending on the color wheel degree of the given color
    if R == Cmax:
        H = 60 * (((G - B) / delta) % 6)
    elif G == Cmax:
        H = 60 * (((B - R) / delta) + 2)
    else:
        H = 60 * (((R - G) / delta) + 4)

    # Rounding, and float noise like -1e-17 % 6 = 6.0, can reach 360 (1.0 normalized), which is the
    # same hue as 0. Wrap in the output's own scale.
    H = ih.return_scalar(H, output=output, min_max=(0, 360))
    return H % 1 if output == ScaleOut.NORMALIZED else H % 360


def color_change(
    *color: Color,
    depth: int = 8,
    value: int = 5,
    operation: BrightnessChange = BrightnessChange.DARKEN,
    mode: ColorModel = ColorModel.RGB,
    output: RGBOut = RGBOut.HEX):
    """### Takes an RGB color and brightens/darkens it based on the value and mode
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "c0ffee", "#decaff", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `value` (int, optional): How much to brighten/darken the color. Defaults to 5.
            The value should be in range 0-255 for RGB and in range 0-100 for the others
        `operation` (BrightnessChange, optional): DARKEN or BRIGHTEN. Defaults to DARKEN.
        `mode` (ColorModel, optional): RGB, HSL, HSV, HSP or HSI. Defaults to RGB.
        *     RGB adds `value` to (or subtracts it from) R, G and B, stopping at the min/max
        *     HSL changes the lightness by `value` percent: the color goes toward white or black
        *     HSV, HSP and HSI change the value, perceived brightness or intensity by `value` percent. \
                All three multiply R, G and B by the same number, so the hue and the saturation stay. \
                They differ in how big a step is: V is the largest of R, G and B, P is the perceived \
                brightness and I is the mean. Brightening stops when the largest of R, G and B reaches the max.
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of dec0de
        *     hexp returns a hex string color in the form of #0ff1ce
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        str | tuple[r, g, b]: Returns a tuple with colors in one of the following formats:
        >>>   "decade" | "#facade" | (222, 202, 222) | (0.9803921, 0.7921568, 0.8705882)

    ### Raises:
        TypeError: If `operation` isn't a BrightnessChange member or `mode` isn't a ColorModel member
    """
    if not isinstance(operation, BrightnessChange):
        raise TypeError("operation must be a BrightnessChange member!")
    if not isinstance(mode, ColorModel):
        raise TypeError("mode must be a ColorModel member!")

    darken = operation == BrightnessChange.DARKEN

    if mode == ColorModel.RGB:
        RGB = ih.check_color(color, normalized=True, depth=depth)
        # The value is in code values of the bit depth. Stop at 0 and at the maximum.
        step = value / (2 ** depth - 1)
        new_color = [max(i - step, 0.0) if darken else min(i + step, 1.0) for i in RGB]
        return ih.return_rgb(new_color, normalized_input=True, depth=depth, output=output)

    # The hue models work on normalized values, so nothing is rounded between the two conversions.
    to_model, from_model = ih.model_converters(mode)
    H, S, W = to_model(*color, depth=depth, output=HueOut.NORMALIZED)
    # In HSP and HSI the brightest a hue and saturation allow is below 1 (see ih.max_brightness)
    W = max(W - value / 100, 0.0) if darken else min(W + value / 100, ih.max_brightness(H, S, mode))
    return from_model(H, S, W, depth=depth, output=output)


def saturate(
    *color: Color,
    depth: int = 8,
    value: int = 5,
    mode: ColorModel = ColorModel.HSV,
    output: RGBOut = RGBOut.ROUND):
    """### Get a more saturated version of given color.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "c0ffed", "#dec1de", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `value` (int, optional): How much to saturate the color in range 0-100. Defaults to 5.
        `mode` (ColorModel, optional): RGB, HSL, HSV, HSP or HSI. Defaults to HSV.
        *     HSL, HSV, HSP and HSI add `value` percent to the saturation and keep the lightness, value, \
                perceived brightness or intensity. The saturation stops at the most the color can have \
                inside the RGB range. A gray has no hue, so it stays gray.
        *     RGB uses the saturate() filter of Filter Effects with an amount of 100 + `value` percent: \
                it keeps the luminance and pushes R, G and B away from it, clamped to the min/max. \
                https://www.w3.org/TR/filter-effects-1/#funcdef-filter-saturate
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of add1c7
        *     hexp returns a hex string color in the form of #effec7
        *     normalized returns a tuple(R, G, B) where the values are floats in range0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        str | tuple[r, g, b]: Returns a tuple with colors in one of the following formats:
        >>>   "c0ffee" | "#decaff" | (192, 255, 238) | (0.8705882, 0.7921568, 1.0)

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member
    """
    return _change_saturation(color, depth=depth, change=value / 100, mode=mode, output=output)


def desaturate(
    *color: Color,
    depth: int = 8,
    value: int = 5,
    mode: ColorModel = ColorModel.HSV,
    output: RGBOut = RGBOut.HEX):
    """### Get a more desaturated version of a given color.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "dec0de", "#0ff1ce", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `value` (int, optional): How much to desaturate the color in range 0-100. Defaults to 5.
        `mode` (ColorModel, optional): RGB, HSL, HSV, HSP or HSI. Defaults to HSV.
        *     HSL, HSV, HSP and HSI subtract `value` percent from the saturation and keep the lightness, \
                value, perceived brightness or intensity
        *     RGB uses the saturate() filter of Filter Effects with an amount of 100 - `value` percent: \
                it keeps the luminance and pulls R, G and B toward it. 100 gives the gray of the same luminance. \
                https://www.w3.org/TR/filter-effects-1/#funcdef-filter-saturate
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of decade
        *     hexp returns a hex string color in the form of #facade
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        str | tuple[r, g, b]: Returns a tuple with colors in one of the following formats:
        >>>   "c0ffed" | "#dec1de" | (192, 255, 237) | (0.8705882, 0.7568627, 0.8705882)

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member
    """
    return _change_saturation(color, depth=depth, change=-value / 100, mode=mode, output=output)


def _change_saturation(color: tuple, depth: int, change: float, mode: ColorModel, output: RGBOut):
    """### Adds `change` (range -1 to 1) to the saturation of a color. Used by saturate and desaturate.

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member
    """
    if not isinstance(mode, ColorModel):
        raise TypeError("mode must be a ColorModel member!")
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


def complementary_color(*color: Color, depth: int = 8, output: RGBOut = RGBOut.HEX):
    """### Create the complementary color of "color".
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "add1c7", "#effec7", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffee
        *     hexp returns a hex string color in the form of #decaff
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        str | tuple[r, g, b]: Returns a tuple with colors in one of the following formats:
        >>>   "dec0de" | "#0ff1ce" | (222, 192, 222) | (0.0705882, 0.94509803, 0.8078431)
    """
    # Get the color at the opposite side of the color wheel
    H, S, L = co.rgb_to_hsl(*color, depth=depth)
    H = (H + 180) % 360

    return co.hsl_to_rgb(H, S, L, depth=depth, output=output)


def monochrome_scheme(
    *color: Color,
    depth: int = 8,
    new_colors: int = 4,
    seed: int = None,
    mode: ColorModel = ColorModel.HSL,
    output: RGBOut = RGBOut.HEX):
    """### Return len(new_colors) colors in the same hue with varying saturation/lightness.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "decade", "#facade", consecutive values either int in range 0-255 or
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
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffed
        *     hexp returns a hex string color in the form of #dec1de
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        tuple: Returns a tuple containing colors in one of the following formats:
        >>>   "add1c7" | "#AABBCC" | (173, 209, 199) | (0.9372549, 0.9960784, 0.7803921)

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member
        ValueError: If `new_colors` is outside the range 0-95
    """
    if not isinstance(mode, ColorModel):
        raise TypeError("mode must be a ColorModel member!")

    # The saturation and lightness of the new colors are picked without repeats from 5-99
    value_range = range(5, 100)
    if not 0 <= new_colors <= len(value_range):
        raise ValueError(f"new_colors must be in range 0-{len(value_range)}, got {new_colors}!")

    RGB = ih.check_color(color, normalized=True, depth=depth)
    H = get_hue(*color, depth=depth, output=ScaleOut.NORMALIZED)

    # A generator of its own, so the seed doesn't change the caller's random numbers.
    # Random(seed) gives the same numbers as random.seed(seed), so a seed still gives the same colors.
    rng = random.Random(seed)
    # Get values for the saturation and the lightness of the new colors
    values_s = rng.sample(value_range, new_colors)
    values_l = rng.sample(value_range, new_colors)

    # If the saturation/lightness value is too low, give a chance for that value to be replaced
    # If change_chance is higher than 3 - change the value to a higher one
    for ind, val in enumerate(values_s):
        change_chance = rng.randint(0, 10)
        if val < 30 and change_chance > 3:
            values_s[ind] = rng.randint(30, 100)

    for ind, val in enumerate(values_l):
        change_chance = rng.randint(0, 10)
        if val < 15 and change_chance > 3:
            values_l[ind] = rng.randint(15, 100)

    new_rgb = [ih.scheme_color(RGB, H, sat / 100, light / 100, model=mode, depth=depth)
               for sat, light in zip(values_s, values_l)]
    return [ih.return_rgb(i, normalized_input=True, depth=depth, output=output) for i in new_rgb]


def monochrome_scheme_alt(
    *color: Color,
    depth: int = 8,
    new_colors: int = 4,
    step: float | None = None,
    growth: float = 1.0,
    step_variation: float = 0.0,
    saturation_variation: float = 0.35,
    seed: int | None = 57,
    lightness_range: tuple = (0.1, 0.9),
    keep_chroma: bool = False,
    output: RGBOut = RGBOut.HEX):
    """### Return `new_colors` with the same Hue and HSL Lightness spaced around the input's.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    The lightness values lie in `lightness_range`, starting `step` away from the input's lightness on \
        both sides (an input outside the range starts from its nearest end). When they don't all fit, \
        the gaps shrink. With the defaults, the input and the 4 colors get 5 evenly spaced lightness \
        values and random saturations based on `seed` (`None` for random). A gray (S = 0) gives grays.

    ### Args:
        `color` (Color): String "c0ffee", "#decaff", consecutive values either int in range 0-255 or \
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
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of dec0de
        *     hexp returns a hex string color in the form of #0ff1ce
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        list: Returns a list containing colors in one of the following formats:
        >>>   "decade" | "#facade" | (222, 202, 222) | (0.9803921, 0.7921568, 0.8705882)

    ### Raises:
        ValueError: If `new_colors` is below 1, `step`, `step_variation` or `saturation_variation` is below 0, \
            `growth` isn't above 0, or `lightness_range` isn't (low, high) with 0 <= low <= high <= 1
    """
    low, high = lightness_range
    if new_colors <= 0:
        raise ValueError(f"new_colors must be at least 1, got {new_colors}!")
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
    *color: Color,
    depth: int = 8,
    output_colors: int = 3,
    seed: int = None,
    min_max: tuple = (5, 100, 5, 100),
    mode: ColorModel = ColorModel.HSL,
    output: RGBOut = RGBOut.HEX):
    """Return len(new_colors) colors in the same hue with varying saturation/lightness.

    Args:
        color (Color): String "decade", "#facade", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        depth (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        output_colors (int, optional): How many new colors to be expected (including the input one). Defaults to 3.
        seed (int, optional): Use if you want to get the same colors every time. Defaults to None (different).
        min_max (tuple | list, optional): The minimum and maximum values for brightness and saturation respectively.
        mode (ColorModel, optional): RGB, HSL, HSV, HSP or HSI. Defaults to HSL.
        *     HSL, HSV, HSP and HSI give the new colors the input's hue, or that hue +/- 30 degrees, and a random \
                saturation and lightness, value, perceived brightness or intensity. In HSP and HSI the \
                brightness is lowered when the hue and saturation can't be that bright inside the RGB range.
        *     RGB turns the input with the hue-rotate() filter of Filter Effects by 0 or +/- 30 degrees, and \
                mixes it with random grays (tints, tones and shades): the random saturation is how much of the \
                color is kept and the random lightness is the gray's. The filter keeps the luminance, and its \
                rotation isn't the HSL/HSV hue angle: 30 degrees can move the HSV hue by more or less than 30. \
                https://www.w3.org/TR/filter-effects-1/#funcdef-filter-hue-rotate
        *     A gray has no hue, so in every mode a gray gives grays.
        output (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffed
        *     hexp returns a hex string color in the form of #dec1de
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    Returns:
        list: Returns list of colors in one of the following formats:
        >>>   "add1c7" | "#AABBCC" | (173, 209, 199) | (0.9372549, 0.9960784, 0.7803921)

    Raises:
        TypeError: If `mode` isn't a ColorModel member
        ValueError: If `output_colors` is below 1 or needs more values than `min_max` allows
    """
    if not isinstance(mode, ColorModel):
        raise TypeError("mode must be a ColorModel member!")

    # The lightness and saturation for the new colors is picked without repeats from these ranges
    lightness_range = range(min_max[0], min_max[1])
    saturation_range = range(min_max[2], min_max[3])
    max_colors = min(len(lightness_range), len(saturation_range)) + 1
    if not 1 <= output_colors <= max_colors:
        raise ValueError(f"output_colors must be in range 1-{max_colors} for min_max {min_max}, got {output_colors}!")

    RGB = ih.check_color(color, normalized=True, depth=depth)
    H = get_hue(*color, depth=depth, output=ScaleOut.NORMALIZED)

    # A generator of its own, so the seed doesn't change the caller's random numbers.
    # Random(seed) gives the same numbers as random.seed(seed), so a seed still gives the same colors.
    rng = random.Random(seed)
    # Get values for the saturation and the lightness of the new colors
    values_l = rng.sample(lightness_range, output_colors - 1)
    values_s = rng.sample(saturation_range, output_colors - 1)

    # If the saturation/lightness value is too low, give a chance for that value to be replaced
    # If change_chance is higher than 3 - change the value to a higher one
    for ind, val in enumerate(values_s):
        change_chance = rng.randint(0, 10)
        if val < 30 and change_chance > 3:
            values_s[ind] = rng.randint(30, 100)

    for ind, val in enumerate(values_l):
        change_chance = rng.randint(0, 10)
        if val < 15 and change_chance > 3:
            values_l[ind] = rng.randint(15, 100)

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


def triadic_scheme( *color: Color, depth: int = 8, angle: int = 120, complementary: bool = True, output: RGBOut = RGBOut.HEX):
    """### Return two colors forming a triad or a split complementary with the input color.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "c0ffed", "#dec1de", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `angle` (int, optional): If no angle is specified, 120 degree angle will be used which will generate the
            triadic scheme. If angle != 120, 2 new colors will be generated equally distanced from the input color.
        `complementary` (bool, optional): If True, the new colors will be split complementary (on the opposite
            side of the color wheel) of the input color. Otherwise, the new colors will be analogous. Defaults to True.
        `output` (str, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of add1c7
        *     hexp returns a hex string color in the form of #effec7
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Returns:
        tuple: A tuple containing the 2 new colors in one of the following formats:
        >>>   "c0ffee" | "#decaff" | (192, 255, 238) | (0.8705882, 0.7921568, 1.0)
    """
    # Convert color to HSL
    H, S, L = co.rgb_to_hsl(*color, depth=depth)
    angle = min(angle, 120)   # Get the angle, which can't be more than 120 degrees.

    if complementary:
        angle /= 2
        H += 180    # Go to opposite side of the color wheel

    # Calculate Hues with equal distance from H in opposite directions
    h1 = round((H - angle) % 360)
    h2 = round((H + angle) % 360)

    return [ih.return_rgb(i, depth=depth, output=output) for i in (co.hsl_to_rgb(i, S, L, depth=depth) for i in (h1, h2))]


def tetradic_scheme(*color: Color, depth: int = 8, angle: int = 30, output: RGBOut = RGBOut.HEX):
    """### Return three colors froming a tetrad with the input color. \
        Tetradic scheme is basically a double split complementary color scheme.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (Color): String "dec0de", "#0ff1ce", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `angle` (int, optional): The angle to subtract from the adjacent colors hues [-90...90].
            You can use an angle of zero to generate a square tetrad.

    ### Returns:
        tuple: A tuple containing the 3 new colors in one of the following formats:
        >>>   "decade" | "#facade" | (222, 202, 222) | (0.9803921, 0.7921568, 0.8705882)
    """
    # Convert color to HSL
    H, S, L = co.rgb_to_hsl(*color, depth=depth)

    # Calculate the 3 new Hues
    h1 = (H + 90 - angle) % 360
    h2 = (H + 180) % 360
    h3 = (H + 270 - angle) % 360

    return [ih.return_rgb(i, depth=depth, output=output) for i in (co.hsl_to_rgb(i, S, L, depth=depth) for i in (h1, h2, h3))]


def convert_bit_depth(*color: Color, base_depth: int | float, target_depth: int | float, output: RGBOut = RGBOut.HEX):
    """### Converts a color to a different bit depth. Ex. 8-bit color in range 0-255 to 10-bit in range 0-1023

    Args:
        `color` (Color): String "c0ffed", "#dec1de", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `base_depth` (int | float): The bit depth of the input color
        `target_depth` (int | float): The target bit depth

    Returns:
        tuple[r, g, b]: A tuple with the values of the input color in the requested bit depth
    """
    color = ih.check_color(color, depth=base_depth, round_output=False)
    rgb_color = [ih.round_half_up((2 ** target_depth - 1) / (2 ** base_depth - 1) * i) for i in color]
    return ih.return_rgb(rgb_color, depth=target_depth, output=output)


def alpha_blend(
    color1: Color_seq,
    color2: Color_seq,
    color1_alpha: int | float,
    color2_alpha: int | float,
    depth: int = 8,
    output: RGBOut = RGBOut.HEX):
    """### Places color1 over color2 (alpha compositing) and returns the resulting color and its alpha
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    Simple alpha compositing (source-over) from W3C Compositing and Blending Level 1, 5.1:
        https://www.w3.org/TR/compositing-1/#simplealphacompositing

    ### Args:
        `color1, color2` (str | tuple | list): color1 is placed over color2 (the backdrop)
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff"
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements
                                are either int in range 0-255 or float in range 0-1

        `color1_alpha, color2_alpha` (int | float): The opacity of each color, from 0 (fully transparent) to \
            fully opaque: an int in range 0-100 or a float in range 0-1
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct". \
            The alpha is returned in the same form as each of R, G and B.
        *     hex returns a hex string color in the form of c0ffee, and the alpha as "b8"
        *     hexp returns a hex string color in the form of #decaff, and the alpha as "b8"
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255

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
    color1: Color_seq,
    color2: Color_seq,
    color1_alpha: int | float = 100,
    color2_alpha: int | float = 100,
    percent: int | float = 50,
    depth: int = 8,
    output: RGBOut = RGBOut.HEX):
    """### Mixes color1 and color2, each with its alpha, and returns the resulting color and its alpha
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    Interpolation with alpha from CSS Color 4, 13.5: each color is multiplied by its alpha (premultiplied), \
        the premultiplied colors and the alphas are mixed, and the result is divided by the mixed alpha. \
        This way a fully transparent color doesn't pull the mix toward its own color.
        https://www.w3.org/TR/css-color-4/#interpolation-alpha

    ### Args:
        `color1, color2` (str | tuple | list):
        *       `str`: Strings should be passed in the form of a hex color "c0ffee" or "#decaff"
        *       `tuple | list`: These should be passed ordered as (R, G, B) where all elements
                                are either int in range 0-255 or float in range 0-1

        `color1_alpha, color2_alpha` (int | float, optional): The opacity of each color, from 0 (fully \
            transparent) to fully opaque: an int in range 0-100 or a float in range 0-1. \
            Defaults to 100 (fully opaque).
        `percent` (int | float, optional): How far the mix goes from color1 to color2: 0 gives color1 and 100 \
            gives color2. An int in range 0-100 or a float in range 0-1. Defaults to 50 (equal parts).
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): Either "hex", "hexp", "normalized", "round" or "direct". \
            The alpha is returned in the same form as each of R, G and B.
        *     hex returns a hex string color in the form of c0ffee, and the alpha as "b8"
        *     hexp returns a hex string color in the form of #decaff, and the alpha as "b8"
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255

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
