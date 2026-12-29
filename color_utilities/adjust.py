"""Changes to one RGB color: the brightness and the saturation"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import inf

from ._internal import inputs, outputs
from ._kernels import filters as filter_kernels
from ._kernels import hue_models as hue_kernels
from .options import BrightnessChange, ColorModel, RGBOut
from .types import AnyColor, HexOrTuple

__all__ = ["change_color_brightness", "halve_color", "saturate", "desaturate"]


def change_color_brightness(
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
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range \
                0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input and the output RGB values. Defaults to 8-bit (range 0-255)
        `value` (int | float, optional): How much to brighten/darken the color, 0 or more. Defaults to 5. \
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
        ValueError: If `value` is below 0 or `mode` is a model that only `convert` takes

    ### References:
        - Sass, the lighten() and darken() functions (the HSL mode): \
            https://sass-lang.com/documentation/modules/color/#lighten
        - Wikipedia, HSL and HSV: https://en.wikipedia.org/wiki/HSL_and_HSV
        - HSP: http://alienryderflex.com/hsp.html
    """
    if not isinstance(operation, BrightnessChange):
        raise TypeError("operation must be a BrightnessChange member!")
    inputs.check_mode(mode)
    value, = inputs.check_numbers((value,), 1, "value")
    inputs.check_limits((value,), ((0, inf),), ("value",))

    darken = operation == BrightnessChange.DARKEN

    RGB = inputs.check_color(color, normalized=True, depth=depth)

    if mode == ColorModel.RGB:
        # The value is in code values of the bit depth. Stop at 0 and at the maximum.
        step = value / ((2 ** depth) - 1)
        new_color = [max(i - step, 0.0) if darken else min(i + step, 1.0) for i in RGB]
        return outputs.return_RGB(new_color, normalized_input=True, depth=depth, output=output)

    to_model, from_model = hue_kernels.MODEL_CONVERTERS[mode]
    H, S, W = to_model(*RGB)
    # In HSP and HSI the brightest a hue and saturation allow is below 1 (see hue_kernels.get_max_brightness)
    W = max(W - value / 100, 0.0) if darken else min(W + value / 100, hue_kernels.get_max_brightness(H, S, mode))
    return outputs.return_RGB(from_model(H, S, W), normalized_input=True, depth=depth, output=output)


def halve_color(*color: AnyColor, depth: int = 8, operation = BrightnessChange.DARKEN, output = RGBOut.HEX) -> HexOrTuple:
    """### Makes a color darker or brighter by half
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    Darken keeps half of each R, G, B value, so the color is half as bright. Brighten adds another \
        half of each value on top, so the color is one and a half times as bright. Values can't go above \
        the maximum, so a color that is already bright stops there and can come out a little paler.

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either int in range \
                0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input and the output RGB values. Defaults to 8-bit (range 0-255)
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

    RGB = inputs.check_color(color, normalized=True, depth=depth)
    darken = operation == BrightnessChange.DARKEN

    new_color = [i / 2 if darken else min(i * 1.5, 1.0) for i in RGB]

    return outputs.return_RGB(new_color, normalized_input=True, depth=depth, output=output)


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
        `color` (AnyColor): String "c0ffed", "#dec1de", consecutive values either int in range \
                0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input and the output RGB values. Defaults to 8-bit (range 0-255)
        `value` (int | float, optional): How much to saturate the color, in percent: -100 or more. \
                A negative value desaturates, as `desaturate` does. Defaults to 5.
        `mode` (ColorModel, optional): RGB, HSL, HSV, HSP or HSI. Defaults to HSV.
        *     HSL, HSV, HSP and HSI add `value` percent to the saturation and keep the lightness, value, \
                perceived brightness or intensity. The saturation stops at 0 and at the most the color can \
                have inside the RGB range. A gray has no hue, so it stays gray.
        *     RGB uses the saturate() filter of Filter Effects with an amount of 100 + `value` percent: \
                it keeps the luminance and pushes R, G and B away from it, clamped to the min/max. \
                -100 gives the gray of the same luminance.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: The color in one of the following formats:
        >>>   "c0ffee" | "#decaff" | (192, 255, 238) | (0.8705882, 0.7921568, 1.0)

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member or `value` isn't an int or a float
        ValueError: If `value` is below -100 or `mode` is a model that only `convert` takes

    ### References:
        - Filter Effects 1, the saturate() function: https://www.w3.org/TR/filter-effects-1/#funcdef-filter-saturate
        - Sass, the saturate() function (the HSL mode): https://sass-lang.com/documentation/modules/color/#saturate
    """
    inputs.check_mode(mode)
    value, = inputs.check_numbers((value,), 1, "value")
    # The filter's amount (100 + value percent) can't be negative
    inputs.check_limits((value,), ((-100, inf),), ("value",))
    change = value / 100

    RGB = inputs.check_color(color, normalized=True, depth=depth)

    if mode == ColorModel.RGB:
        # Filter functions work on the sRGB values as they are.
        # https://www.w3.org/TR/filter-effects-1/#FilterProperty
        new_color = filter_kernels.apply_color_matrix(RGB, filter_kernels.get_saturate_matrix(1 + change))
        return outputs.return_RGB(new_color, normalized_input=True, depth=depth, output=output)

    # A gray has no hue, so it stays gray. Raising its saturation would color it with hue 0 (red).
    # CSS Color 4, 4.4.1: https://www.w3.org/TR/css-color-4/#powerless
    if max(RGB) == min(RGB):
        return outputs.return_RGB(RGB, normalized_input=True, depth=depth, output=output)

    to_model, from_model = hue_kernels.MODEL_CONVERTERS[mode]
    H, S, W = to_model(*RGB)
    # In HSP and HSI the most saturation a hue and brightness allow is below 1 (see hue_kernels.get_max_saturation)
    S = max(min(S + change, hue_kernels.get_max_saturation(H, W, mode)), 0.0)
    return outputs.return_RGB(from_model(H, S, W), normalized_input=True, depth=depth, output=output)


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
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either int in range \
                0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input and the output RGB values. Defaults to 8-bit (range 0-255)
        `value` (int | float, optional): How much to desaturate the color, in percent: 100 or less. \
                A negative value saturates, as `saturate` does. Defaults to 5.
        `mode` (ColorModel, optional): RGB, HSL, HSV, HSP or HSI. Defaults to HSV.
        *     HSL, HSV, HSP and HSI subtract `value` percent from the saturation and keep the lightness, \
                value, perceived brightness or intensity
        *     RGB uses the saturate() filter of Filter Effects with an amount of 100 - `value` percent: \
                it keeps the luminance and pulls R, G and B toward it. 100 gives the gray of the same luminance.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: The color in one of the following formats:
        >>>   "c0ffed" | "#dec1de" | (192, 255, 237) | (0.8705882, 0.7568627, 0.8705882)

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member or `value` isn't an int or a float
        ValueError: If `value` is above 100 or `mode` is a model that only `convert` takes

    ### References:
        - Filter Effects 1, the saturate() function: https://www.w3.org/TR/filter-effects-1/#funcdef-filter-saturate
        - Sass, the desaturate() function (the HSL mode): \
            https://sass-lang.com/documentation/modules/color/#desaturate
    """
    # Checked before the minus, which turns True into -1 and numpy's unsigned 5 into 251. saturate checks the rest.
    value, = inputs.check_numbers((value,), 1, "value")
    return saturate(*color, depth=depth, value=-value, mode=mode, output=output)
