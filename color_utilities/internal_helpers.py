"""The internal helpers of the color_utils functions: the mixing spaces, the limits of the hue \
    models, the color matrices and the color schemes"""
# pylint: disable=invalid-name
from math import cos, radians, sin

from . import colorimetry
from . import hue_models
from . import transfer_functions as tf
from ._internal import numeric
from .options import (RGBOut, HueOut, ScaleOut, LStarOut, ColorModel, Gamut, MixSpace, Adaptation,
                      ColorSpace, Illuminant, Negatives, Observer)
from .types import Triplet, TupleTriplet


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


def get_max_brightness(H: float, S: float, model: ColorModel) -> float:
    """### Returns the highest lightness, value, perceived brightness or intensity a hue and saturation can \
        have inside the RGB range

    In HSL and HSV every value up to 1 fits. In HSP and HSI the R, G and B values grow in proportion to \
        the brightness at a fixed hue and saturation, and the largest of them reaches 1 before the brightness does.

    ### Args:
        `H` (float): The hue in range 0-1
        `S` (float): The saturation of the model in range 0-1
        `model` (ColorModel): HSL, HSV, HSP or HSI

    ### Returns:
        float: The highest brightness in range 0-1
    """
    match model:
        case ColorModel.HSP:
            # HSP's hue and saturation are those of HSV, so the brightest color is the one with V = 1
            brightest = hue_models.HSV_to_RGB(H, float(S), 1.0, output=RGBOut.NORMALIZED)
            return hue_models.RGB_to_HSP(brightest, output=HueOut.NORMALIZED)[2]
        case ColorModel.HSI:
            # From HSI_to_RGB: the largest channel is I x (1 + S x (2 - Z) / (1 + Z)), and it must be at most 1
            Z = 1 - abs((H * 6) % 2 - 1)
            return (1 + Z) / (1 + Z + S * (2 - Z))
    return 1.0


def get_max_saturation(H: float, W: float, model: ColorModel) -> float:
    """### Returns the highest saturation a hue and brightness (L, V, P or I) can have inside the RGB range

    ### Args:
        `H` (float): The hue in range 0-1
        `W` (float): The lightness, value, perceived brightness or intensity in range 0-1
        `model` (ColorModel): HSL, HSV, HSP or HSI

    ### Returns:
        float: The highest saturation in range 0-1
    """
    match model:
        case ColorModel.HSP:
            # The brightest P falls as S rises, so search for the S where it reaches W
            if get_max_brightness(H, 1.0, model) >= W:
                return 1.0
            return numeric.bisect_largest(lambda saturation: get_max_brightness(H, saturation, model) >= W)
        case ColorModel.HSI:
            # The inverse of get_max_brightness: I x (1 + S x (2 - Z) / (1 + Z)) = 1, solved for S
            if W == 0:
                return 1.0
            Z = 1 - abs((H * 6) % 2 - 1)
            return min((1 / W - 1) * (1 + Z) / (2 - Z), 1.0)
    return 1.0


def apply_color_matrix(RGB: Triplet, matrix: tuple) -> TupleTriplet:
    """### Multiplies normalized R, G, B by a 3x3 matrix and clamps the result to range 0-1

    Filter Effects clamps the result of every filter primitive to the allowed range.

    ### Args:
        `RGB` (Triplet): R, G, B in range 0-1
        `matrix` (tuple): 3 rows of 3 coefficients

    ### Returns:
        TupleTriplet: The new R, G, B as floats in range 0-1

    ### References:
        - Filter Effects 1, the filter primitives overview: \
            https://www.w3.org/TR/filter-effects-1/#FilterPrimitivesOverviewIntro
    """
    return tuple(min(max(sum(coefficient * channel for coefficient, channel in zip(row, RGB)), 0.0), 1.0)
                 for row in matrix)


def get_saturate_matrix(amount: float) -> tuple:
    """### The feColorMatrix "saturate" matrix of Filter Effects Level 1

    The coefficients 0.213, 0.715 and 0.072 are luminance weights. Each row adds up to 1, so greys stay grey.

    ### Args:
        `amount` (float): 0 gives grey, 1 leaves the color as it is and values above 1 oversaturate it

    ### Returns:
        tuple: 3 rows of 3 coefficients

    ### References:
        - Filter Effects 1, feColorMatrix "saturate": \
            https://www.w3.org/TR/filter-effects-1/#attr-valuedef-type-saturate
    """
    return ((0.213 + 0.787 * amount, 0.715 - 0.715 * amount, 0.072 - 0.072 * amount),
            (0.213 - 0.213 * amount, 0.715 + 0.285 * amount, 0.072 - 0.072 * amount),
            (0.213 - 0.213 * amount, 0.715 - 0.715 * amount, 0.072 + 0.928 * amount))


def get_hue_rotate_matrix(degrees: float) -> tuple:
    """### The feColorMatrix "hueRotate" matrix of Filter Effects Level 1

    It rotates the color around the grey axis while keeping its luminance. Each row adds up to 1, so greys \
        stay grey.

    ### Args:
        `degrees` (float): The rotation angle

    ### Returns:
        tuple: 3 rows of 3 coefficients

    ### References:
        - Filter Effects 1, feColorMatrix "hueRotate": \
            https://www.w3.org/TR/filter-effects-1/#attr-valuedef-type-huerotate
    """
    cos_angle, sin_angle = cos(radians(degrees)), sin(radians(degrees))
    luminance = (0.213, 0.715, 0.072)
    cos_part = ((0.787, -0.715, -0.072), (-0.213, 0.285, -0.072), (-0.213, -0.715, 0.928))
    sin_part = ((-0.213, -0.715, 0.928), (0.143, 0.140, -0.283), (-0.787, 0.715, 0.072))
    return tuple(tuple(base + cos_angle * cos_value + sin_angle * sin_value
                       for base, cos_value, sin_value in zip(luminance, cos_row, sin_row))
                 for cos_row, sin_row in zip(cos_part, sin_part))


def get_model_converters(model: ColorModel) -> tuple:
    """### Returns the RGB-to-model and model-to-RGB converters of a hue model (HSL, HSV, HSP or HSI)

    ### Args:
        `model` (ColorModel): HSL, HSV, HSP or HSI

    ### Raises:
        ValueError: If `model` is RGB
    """
    match model:
        case ColorModel.HSL:
            return hue_models.RGB_to_HSL, hue_models.HSL_to_RGB
        case ColorModel.HSV:
            return hue_models.RGB_to_HSV, hue_models.HSV_to_RGB
        case ColorModel.HSP:
            return hue_models.RGB_to_HSP, hue_models.HSP_to_RGB
        case ColorModel.HSI:
            return hue_models.RGB_to_HSI, hue_models.HSI_to_RGB
    raise ValueError(f"{model.name} isn't a hue model!")


def make_scheme_color(
    RGB: Triplet, H: float, saturation: float, lightness: float, model: ColorModel, depth: int) -> TupleTriplet:
    """### Makes one color of a monochrome or analogous scheme, as normalized R, G, B

    ### Args:
        `RGB` (Triplet): The normalized color the scheme starts from
        `H` (float): The hue in range 0-1. Not used in RGB mode.
        `saturation, lightness` (float): In range 0-1
        `model` (ColorModel): The model the saturation and lightness belong to
        `depth` (int): The bit depth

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
    lightness = min(lightness, get_max_brightness(H, saturation, model))
    return get_model_converters(model)[1](H, saturation, lightness, depth=depth, output=RGBOut.NORMALIZED)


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
    """### Returns the lightness of `count` colors spaced around `start`, for color_utils.make_monochrome_scheme_alt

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
