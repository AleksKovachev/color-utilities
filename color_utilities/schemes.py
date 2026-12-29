"""Color schemes made from one RGB color"""
# pylint: disable=invalid-name, unpacking-non-sequence
import random
from math import inf

from ._internal import inputs, numeric, outputs
from ._kernels import filters as filter_kernels
from ._kernels import hue_models as hue_kernels
from .options import ColorModel, RGBOut
from .types import AnyColor, HexOrTuple, Triplet, TupleTriplet

__all__ = [
    "make_monochrome_scheme", "make_monochrome_scheme_alt", "make_analogous_scheme",
    "get_complementary_color", "make_triadic_scheme", "make_tetradic_scheme"]


def make_monochrome_scheme(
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
        `color` (AnyColor): String "decade", "#facade", consecutive values either int in range \
                0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input and the output RGB values. Defaults to 8-bit (range 0-255)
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
        ValueError: If `new_colors` is outside the range 0-95 or `mode` is a model that only `convert` takes

    ### References:
        - Wikipedia, Monochrome, the monochromatic color scheme: https://en.wikipedia.org/wiki/Monochrome#Color_scheme
        - Wikipedia, Tint, shade and tone (the RGB mode): https://en.wikipedia.org/wiki/Tint,_shade_and_tone
    """
    inputs.check_mode(mode)

    # The saturation and lightness of the new colors are picked without repeats from 5-99
    value_range = (5, 99)
    new_colors, = inputs.check_numbers((new_colors,), 1, "new_colors")
    if not isinstance(new_colors, int):
        raise TypeError(f"new_colors must be an int, got {new_colors}!")
    inputs.check_limits((new_colors,), ((0, value_range[1] - value_range[0] + 1),), ("new_colors",))

    RGB = inputs.check_color(color, normalized=True, depth=depth)
    H = hue_kernels.get_hue(*RGB)

    # A generator of its own, so the seed doesn't change the caller's random numbers.
    # Random(seed) gives the same numbers as random.seed(seed), so a seed still gives the same colors.
    rng = random.Random(seed)
    # Get values for the saturation and the lightness of the new colors. Grayish (S < 30) and very
    # dark (L < 15) colors are made rarer, but still possible.
    values_s = pick_random_values(rng, value_range, new_colors, threshold=30)
    values_l = pick_random_values(rng, value_range, new_colors, threshold=15)

    new_rgb = [make_scheme_color(RGB, H, sat / 100, light / 100, model=mode)
               for sat, light in zip(values_s, values_l)]
    return [outputs.return_RGB(i, normalized_input=True, depth=depth, output=output) for i in new_rgb]


def make_monochrome_scheme_alt(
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
        `depth` (int | float): The bit depth of the input and the output RGB values. Defaults to 8-bit (range 0-255).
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

    ### References:
        - Wikipedia, Monochrome, the monochromatic color scheme: https://en.wikipedia.org/wiki/Monochrome#Color_scheme
        - Wikipedia, HSL and HSV, chroma (`keep_chroma`): https://en.wikipedia.org/wiki/HSL_and_HSV#Hue_and_chroma
    """
    low, high = lightness_range
    new_colors, = inputs.check_numbers((new_colors,), 1, "new_colors")
    if not isinstance(new_colors, int):
        raise TypeError(f"new_colors must be an int, got {new_colors}!")
    inputs.check_limits((new_colors,), ((1, inf),), ("new_colors",))
    if step is not None and step < 0:
        raise ValueError(f"step must be 0 or more, got {step}!")
    if growth <= 0:
        raise ValueError(f"growth must be above 0, got {growth}!")
    if step_variation < 0 or saturation_variation < 0:
        raise ValueError("step_variation and saturation_variation must be 0 or more!")
    if not 0 <= low <= high <= 1:
        raise ValueError(f"lightness_range must be (low, high) with 0 <= low <= high <= 1, got {lightness_range}!")

    RGB = inputs.check_color(color, normalized=True, depth=depth)
    H, S, L = hue_kernels.RGB_to_HSL(*RGB)
    step = (high - low) / (new_colors + 1) if step is None else step
    start = min(max(L, low), high)

    # A generator of its own, so the seed doesn't change the caller's random numbers
    rng = random.Random(seed)
    lightness = pick_scheme_lightness(start, new_colors, step, growth, step_variation, lightness_range, rng)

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

    # A lightness can be up to 1e-9 outside `lightness_range` (the tolerance of pick_scheme_lightness),
    # so below 0 or above 1 when the range ends there. return_RGB clamps the color to black or white.
    new_rgb = [hue_kernels.HSL_to_RGB(H, sat, light) for sat, light in zip(saturations, lightness)]
    return [outputs.return_RGB(i, normalized_input=True, depth=depth, output=output) for i in new_rgb]


def make_analogous_scheme(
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
        `color` (AnyColor): String "decade", "#facade", consecutive values either int in range \
                0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input and the output RGB values. Defaults to 8-bit (range 0-255)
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
                rotation isn't the HSL/HSV hue angle: 30 degrees can move the HSV hue by more or less than 30.
        *     A gray has no hue, so in every mode a gray gives grays.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        list: Returns list of colors in one of the following formats:
        >>>   "add1c7" | "#AABBCC" | (173, 209, 199) | (0.9372549, 0.9960784, 0.7803921)

    ### Raises:
        TypeError: If `mode` isn't a ColorModel member, a range isn't two ints or `output_colors` isn't an int
        ValueError: If a range is outside 0-100 or reversed, `output_colors` is below 1 or needs more \
            values than a range has, or `mode` is a model that only `convert` takes

    ### References:
        - Filter Effects 1, the hue-rotate() function: \
            https://www.w3.org/TR/filter-effects-1/#funcdef-filter-hue-rotate
        - Wikipedia, Color scheme, analogous colors: https://en.wikipedia.org/wiki/Color_scheme#Analogous
    """
    inputs.check_mode(mode)

    # The lightness and saturation for the new colors is picked without repeats from these ranges
    lightness_range  = inputs.check_percent_range(lightness_range, "lightness_range")
    saturation_range = inputs.check_percent_range(saturation_range, "saturation_range")
    # One more than the values in the smaller range: the input is one of the colors
    max_colors = min(high - low + 1 for low, high in (lightness_range, saturation_range)) + 1
    output_colors, = inputs.check_numbers((output_colors,), 1, "output_colors")
    if not isinstance(output_colors, int):
        raise TypeError(f"output_colors must be an int, got {output_colors}!")
    inputs.check_limits((output_colors,), ((1, max_colors),), ("output_colors",))

    RGB = inputs.check_color(color, normalized=True, depth=depth)
    H = hue_kernels.get_hue(*RGB)

    # A generator of its own, so the seed doesn't change the caller's random numbers.
    # Random(seed) gives the same numbers as random.seed(seed), so a seed still gives the same colors.
    rng = random.Random(seed)
    # Get values for the saturation and the lightness of the new colors. Grayish (S < 30) and very
    # dark (L < 15) colors are made rarer, but still possible, inside the ranges.
    values_l = pick_random_values(rng, lightness_range,  output_colors - 1, threshold=15)
    values_s = pick_random_values(rng, saturation_range, output_colors - 1, threshold=30)

    # The number of colors to generate for each hue: the input's hue, +30 degrees and -30 degrees
    hue_colors = output_colors // 3 - 1 if output_colors % 3 == 0 else output_colors // 3
    hue1_colors = output_colors // 3 + 1 if output_colors % 3 == 2 else output_colors // 3
    hue2_colors = output_colors // 3
    angles = [0] * hue_colors + [30] * hue1_colors + [-30] * hue2_colors

    new_rgb = []
    for angle, sat, light in zip(angles, values_s, values_l):
        # RGB mode turns the color itself; the hue models use the turned hue
        turned = (filter_kernels.apply_color_matrix(RGB, filter_kernels.get_hue_rotate_matrix(angle))
                  if mode == ColorModel.RGB else RGB)
        new_hue = numeric.wrap_hue(H + angle / 360, 1)
        new_rgb.append(make_scheme_color(turned, new_hue, sat / 100, light / 100, model=mode))

    # +30 degrees first, then the input's hue with the input in the middle, then -30 degrees
    minus_start = hue_colors + hue1_colors
    rgb_colors = new_rgb[hue_colors:minus_start] + new_rgb[:hue_colors] + new_rgb[minus_start:]
    rgb_colors.insert(len(rgb_colors) // 2, RGB)

    return [outputs.return_RGB(i, normalized_input=True, depth=depth, output=output) for i in rgb_colors]


def get_complementary_color(*color: AnyColor, depth: int = 8, output = RGBOut.HEX) -> HexOrTuple:
    """### Create the complementary color of "color".
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "add1c7", "#effec7", consecutive values either int in range \
                0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input and the output RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: The color in one of the following formats:
        >>>   "dec0de" | "#0ff1ce" | (222, 192, 222) | (0.0705882, 0.94509803, 0.8078431)

    ### References:
        - Sass, the complement() function: https://sass-lang.com/documentation/modules/color/#complement
        - Wikipedia, Color scheme, complementary colors: https://en.wikipedia.org/wiki/Color_scheme#Complementary
    """
    RGB = inputs.check_color(color, normalized=True, depth=depth)

    # Get the color at the opposite side of the color wheel
    H, S, L = hue_kernels.RGB_to_HSL(*RGB)
    new_color = hue_kernels.HSL_to_RGB(numeric.wrap_hue(H + 0.5, 1), S, L)

    return outputs.return_RGB(new_color, normalized_input=True, depth=depth, output=output)


def make_triadic_scheme(
    *color: AnyColor,
    depth: int = 8,
    angle: int = 120,
    complementary: bool = True,
    output = RGBOut.HEX) -> list[HexOrTuple]:
    """### Return two colors forming a triad or a split complementary with the input color.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "c0ffed", "#dec1de", consecutive values either int in range \
                0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input and the output RGB values. Defaults to 8-bit (range 0-255)
        `angle` (int | float, optional): The angle in degrees, in range 0-120. If no angle is specified, \
            120 degree angle will be used which will generate the triadic scheme. If angle != 120, \
            2 new colors will be generated equally distanced from the input color.
        `complementary` (bool, optional): If True, the new colors will be split complementary (on the opposite \
            side of the color wheel) of the input color. Otherwise, the new colors will be analogous. Defaults to True.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        list: A list containing the 2 new colors in one of the following formats:
        >>>   "c0ffee" | "#decaff" | (192, 255, 238) | (0.8705882, 0.7921568, 1.0)

    ### Raises:
        TypeError: If `angle` isn't an int or a float
        ValueError: If `angle` is outside 0-120

    ### References:
        - Wikipedia, Color scheme, the triadic scheme: https://en.wikipedia.org/wiki/Color_scheme#Evenly_spaced_hues
        - Wikipedia, Color scheme, the split-complementary scheme: \
            https://en.wikipedia.org/wiki/Color_scheme#Complementary
    """
    angle, = inputs.check_numbers((angle,), 1, "angle")
    inputs.check_limits((angle,), ((0, 120),), ("angle",))

    # Convert color to HSL
    RGB = inputs.check_color(color, normalized=True, depth=depth)
    H, S, L = hue_kernels.RGB_to_HSL(*RGB)
    angle /= 360    # The angle in turns

    if complementary:
        angle /= 2
        H += 0.5    # Go to the opposite side of the color wheel

    # Calculate Hues with equal distance from H in opposite directions
    hues = (H - angle, H + angle)
    new_rgb = [hue_kernels.HSL_to_RGB(numeric.wrap_hue(hue, 1), S, L) for hue in hues]
    return [outputs.return_RGB(i, normalized_input=True, depth=depth, output=output) for i in new_rgb]


def make_tetradic_scheme(*color: AnyColor, depth: int = 8, angle: int = 30, output = RGBOut.HEX) -> list[HexOrTuple]:
    """### Return three colors forming a tetrad with the input color. \
        Tetradic scheme is basically a double split complementary color scheme.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either int in range \
                0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input and the output RGB values. Defaults to 8-bit (range 0-255)
        `angle` (int | float, optional): The angle to subtract from the adjacent colors hues [-90...90]. \
            You can use an angle of zero to generate a square tetrad.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        list: A list containing the 3 new colors in one of the following formats:
        >>>   "decade" | "#facade" | (222, 202, 222) | (0.9803921, 0.7921568, 0.8705882)

    ### Raises:
        TypeError: If `angle` isn't an int or a float
        ValueError: If `angle` is outside -90 to 90

    ### References:
        - Wikipedia, Color scheme, the tetradic scheme: https://en.wikipedia.org/wiki/Color_scheme#Evenly_spaced_hues
    """
    angle, = inputs.check_numbers((angle,), 1, "angle")
    inputs.check_limits((angle,), ((-90, 90),), ("angle",))

    # Convert color to HSL
    RGB = inputs.check_color(color, normalized=True, depth=depth)
    H, S, L = hue_kernels.RGB_to_HSL(*RGB)

    # Calculate the 3 new Hues, in turns
    hues = (H + (90 - angle) / 360, H + 0.5, H + (270 - angle) / 360)
    new_rgb = [hue_kernels.HSL_to_RGB(numeric.wrap_hue(hue, 1), S, L) for hue in hues]
    return [outputs.return_RGB(i, normalized_input=True, depth=depth, output=output) for i in new_rgb]


def make_scheme_color(RGB: Triplet, H: float, saturation: float, lightness: float, model: ColorModel) -> TupleTriplet:
    """### Makes one color of a monochrome or analogous scheme, as normalized R, G, B

    ### Args:
        `RGB` (Triplet): The normalized color the scheme starts from
        `H` (float): The hue in range 0-1 (1 excluded). Not used in RGB mode.
        `saturation, lightness` (float): In range 0-1
        `model` (ColorModel): The model the saturation and lightness belong to

    ### Returns:
        TupleTriplet: R, G, B as floats in range 0-1

    ### References:
        - CSS Color 4, 4.4.1: https://www.w3.org/TR/css-color-4/#powerless
    """
    if model == ColorModel.RGB:
        # Tints, tones and shades: mixing a color with a grey keeps its hue. `saturation` is how much of the
        # color is kept, and `lightness` is the lightness of the grey.
        return tuple(i * saturation + lightness * (1 - saturation) for i in RGB)
    # A grey has no hue, so it gets no saturation: with hue 0 it would turn red. CSS Color 4, 4.4.1.
    if max(RGB) == min(RGB):
        saturation = 0.0
    # HSP and HSI can describe colors brighter than R, G and B allow. Clamping R, G or B would
    # change the hue, so the brightness is lowered to the most the hue and saturation allow.
    lightness = min(lightness, hue_kernels.get_max_brightness(H, saturation, model))
    _, from_model = hue_kernels.MODEL_CONVERTERS[model]
    return from_model(H, saturation, lightness)


def pick_random_values(rng, value_range: tuple[int, int], count: int, threshold: int) -> list[int]:
    """### Picks `count` different random values from a range, making the ones below `threshold` rarer

    The values are sampled without repeats. Then each value below `threshold` has a 7 in 10 chance \
        (`randint(0, 9) > 2`) to be replaced by an unused value from `threshold` (or the range's lowest, \
        when it's higher) to the range's highest. A range that stays below `threshold` is kept as sampled.

    ### Args:
        `rng` (random.Random): The random generator
        `value_range` (tuple[int, int]): The lowest and the highest value, both included
        `count` (int): How many values, at most the size of the range
        `threshold` (int): The values below it are made rarer

    ### Returns:
        list[int]: The values
    """
    low, high = value_range
    values = rng.sample(range(low, high + 1), count)
    for ind, val in enumerate(values):
        change_chance = rng.randint(0, 9)
        if val < threshold <= high and change_chance > 2:
            unused = [i for i in range(max(threshold, low), high + 1) if i not in values]
            if unused:
                values[ind] = rng.choice(unused)
    return values


def pick_scheme_lightness(
    start: float,
    count: int,
    step: float,
    growth: float,
    step_variation: float,
    lightness_range: tuple,
    rng) -> list[float]:
    """### Returns the lightness of `count` colors spaced around `start`, for make_monochrome_scheme_alt

    The gaps on each side of `start` begin at `step` and grow by `growth`. With `step_variation`, each gap \
        is random, up to +/- `step_variation` from that size, but no smaller than 0.02 (or than the gap \
        itself, when it is smaller). The `count` points nearest to `start` inside `lightness_range` \
        are kept. When fewer fit, the part of each gap above 0.02 shrinks by the same factor \
        until enough fit. Only when gaps of 0.02 don't fit either do all the gaps shrink further.

    ### Args:
        `start` (float): The lightness the gaps start from, inside `lightness_range`
        `count` (int): How many colors
        `step` (float): The first gap on each side
        `growth` (float): Each further gap is `growth` times the one before it
        `step_variation` (float): The random change of each gap, 0 for none
        `lightness_range` (tuple): The lowest and the highest lightness
        `rng` (random.Random): The generator of the random gaps

    ### Returns:
        list[float]: The lightness of each color, going up from `start`, then from the bottom of the range up
    """
    # The smallest random gap (or the gap itself, when it is smaller),
    # unless the range is too narrow to hold the colors with gaps this large
    minimum_gap = 0.02
    low, high = lightness_range
    gaps, distances = {}, {}
    for side in (1, -1):
        gaps[side] = []
        for number in range(1, count + 1):
            # Gap k on each side is step * growth ** (k - 1)
            gap = step * growth ** (number - 1)
            if step_variation:
                smallest = max(gap - step_variation, min(minimum_gap, gap))
                gap = rng.uniform(smallest, gap + step_variation)
            gaps[side].append(gap)
        if step_variation:
            distances[side] = [sum(gaps[side][:number]) for number in range(1, count + 1)]
        else:
            # Without variation the distances are exact multiples of the step (a geometric series with growth)
            distances[side] = [step * (number if growth == 1 else (growth ** number - 1) / (growth - 1))
                               for number in range(1, count + 1)]

    # The tolerance keeps a lightness that lands on an end of the range by float error
    tolerance = 1e-9
    room = {1: high - start + tolerance, -1: start - low + tolerance}

    def get_fitting_lightness(scale: float = 1.0, floor_scale: float = 1.0) -> list[float]:
        """### The lightness of the points inside the range when the part of every gap above its floor \
            is multiplied by `scale`, and the floor by `floor_scale`

        ### Args:
            `scale` (float, optional): The factor of the part of each gap above its floor. Defaults to 1.
            `floor_scale` (float, optional): The factor of each gap's floor. Defaults to 1.
        """
        lightness = []
        for side in (1, -1):
            if scale == 1 and floor_scale == 1:
                side_distances = distances[side]
            else:
                total, side_distances = 0.0, []
                for gap in gaps[side]:
                    floor_ = min(minimum_gap, gap)
                    total += floor_ * floor_scale + (gap - floor_) * scale
                    side_distances.append(total)
            lightness += [start + side * distance for distance in side_distances if distance <= room[side]]
        return lightness

    lightness = get_fitting_lightness()
    if len(lightness) < count:
        if len(get_fitting_lightness(scale=0.0)) >= count:
            scale = numeric.bisect_largest(lambda value: len(get_fitting_lightness(scale=value)) >= count)
            lightness = get_fitting_lightness(scale=scale)
        else:
            floor_scale = numeric.bisect_largest(lambda value: len(get_fitting_lightness(scale=0.0, floor_scale=value)) >= count)
            lightness = get_fitting_lightness(scale=0.0, floor_scale=floor_scale)
    nearest = sorted(lightness, key=lambda value: (abs(value - start), value))[:count]
    return sorted(nearest, key=lambda value: (value < start, value))
