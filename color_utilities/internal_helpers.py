"""A collection of useful reusable internal functions"""
# pylint: disable=invalid-name
from fractions import Fraction
from functools import cache
from math import cos, floor, lcm, radians, sin, sqrt
from numpy import array
from numpy.linalg import inv

from . import converters as co
from . import transfer_functions as tf
from .constants import (RGBOut, HueOut, ScaleOut, LabOut, ColorModel, MixSpace, Adaptation, Illuminant, Observer,
                        YCbCrStandard, YCBCR_WEIGHTS)
from .types import ColorSeq, Triplet, TupleTriplet, HueTriplet, HexOrTuple

MATRIX_RGB_TO_YC1C2 = array((
    (0.2126, 0.7152, 0.0722),
    (1, -0.5, -0.5),
    (0, -sqrt(3) / 2, sqrt(3) / 2)))
MATRIX_YC1C2_TO_RGB = inv(MATRIX_RGB_TO_YC1C2)


def check_color(
    color: ColorSeq,
    depth: int = 8,
    normalized: bool | None = False,
    clamp: bool = True,
    round_output: bool = True) -> TupleTriplet:
    """### Checks the type of the color input and returns R, G, B values
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (ColorSeq): String "c0ffee", "#decaff" or a list/tuple (R, G, B)
                where the values should be either int in range 0-255 or float in range 0-1.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255).
        `normalized` (bool | None, optional): True returns R, G, B as floats in range 0-1, False as ints in \
            range 0-255, and None as given (ints for int and hex input, floats for float input). Defaults to False.
        `clamp` (bool, optional): Clamps the values in a given range.
        `round_output` (bool, optional): Used only with `normalized=False`. True rounds float input to ints. \
            False returns floats in range 0-255 for every input, unrounded: float input keeps its precision, \
            and means of int input stay exact (126.5 is a half, while 253 / 255 / 2 * 255 isn't exactly one). \
            Defaults to True.

    ### Returns:
        tuple(R, G, B): R, G, B int in range 0-255 or R, G, B float in range 0-1 (or 0-255 without `round_output`)
    """
    if depth % 1 != 0:
        raise ValueError("Depth value must be an integer number!")
    max_value = (2 ** depth) - 1

    # If color is a tuple with length == 1, assume the element is a tuple/list and assign it as color
    if isinstance(color, (tuple, list)) and len(color) == 1:
        color = color[0]
    if isinstance(color, (tuple, list)):
        # The tuple/list can only be len(3)
        if len(color) != 3:
            raise ValueError("Color list/tuple can only contain 3 values!")
        R, G, B = color
    # If color is given as a hex color, return it as R, G, B tuple
    elif isinstance(color, str):
        R, G, B = co.hex_to_rgb(color, depth=depth, output=RGBOut.NORMALIZED if normalized else RGBOut.ROUND)
    # The input color can't be any other type
    else:
        raise TypeError("Argument must be either a type str | list | tuple")

    # Check if all R, G, B elements are the same type and in the correct range
    if all(isinstance(i, int) for i in (R, G, B)):
        if not (0 <= R <= max_value and 0 <= G <= max_value and 0 <= B <= max_value) and clamp:
            raise ValueError(f"{depth}-bit integer types should be in range 0-{max_value}")
    elif all(isinstance(i, float) for i in (R, G, B)):
        if not (0 <= R <= 1 and 0 <= G <= 1 and 0 <= B <= 1) and clamp:
            raise ValueError("Float types should be in range 0-1")
        # Convert to 0-max_value range if not normalized
        if normalized or normalized is None:
            return R, G, B
        return tuple(round_half_up(i * max_value) if round_output else i * max_value for i in (R, G, B))
    else:
        raise TypeError("All elements must be the same type (int | float)")

    # Convert to 0-1 range if normalized
    if normalized:
        return R / max_value, G / max_value, B / max_value
    # Without rounding, every input gives floats
    return (R, G, B) if round_output or normalized is None else (float(R), float(G), float(B))


def srgb_to_space(RGB: Triplet, space: MixSpace, depth: int = 8) -> TupleTriplet:
    """### Converts sRGB values to the space a MixSpace member names: encoded sRGB, linear sRGB or CIE L*a*b*

    ### Args:
        `RGB` (Triplet): R, G, B in range 0-(2^depth - 1), as `check_color` gives them with `round_output=False`
        `space` (MixSpace): SRGB keeps the values, SRGB_LINEAR decodes them to linear light (range 0-1), and LAB \
            converts them to CIE L*a*b* with the CSS D50 white, adapted from sRGB's D65 with Bradford as CSS \
            Color 4 does: https://www.w3.org/TR/css-color-4/#predefined-to-lab
        `depth` (int | float): The bit depth of the R, G, B values. Defaults to 8-bit (range 0-255).

    ### Raises:
        TypeError: If `space` isn't a MixSpace member

    ### Returns:
        TupleTriplet: The 3 values in `space`, as floats (or the input values for SRGB)
    """
    if not isinstance(space, MixSpace):
        raise TypeError("space must be a MixSpace member!")
    if space == MixSpace.SRGB:
        return tuple(RGB)

    max_value = 2 ** depth - 1
    normalized = tuple(float(i / max_value) for i in RGB)
    if space == MixSpace.SRGB_LINEAR:
        return tf.srgb(normalized, depth=depth, decode=True)
    white = {"observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
    XYZ = co.srgb_to_xyz(normalized, illuminant=Illuminant.CSS_D50, output=ScaleOut.DIRECT, **white)
    LAB = co.xyz_to_lab(XYZ, xyz_illuminant=Illuminant.CSS_D50, lab_illuminant=Illuminant.CSS_D50,
                        output=LabOut.DIRECT, **white)
    return tuple(float(i) for i in LAB)


def space_to_srgb(values: Triplet, space: MixSpace, depth: int = 8) -> TupleTriplet:
    """### Converts values from `srgb_to_space` (or a mix of them) back to sRGB

    ### Args:
        `values` (Triplet): The 3 values in `space`
        `space` (MixSpace): The space of the values
        `depth` (int | float): The bit depth of the result. Defaults to 8-bit (range 0-255).

    ### Raises:
        TypeError: If `space` isn't a MixSpace member

    ### Returns:
        TupleTriplet: R, G, B as floats in range 0-(2^depth - 1), unrounded, the same form `srgb_to_space` takes. \
            Encoded sRGB values come back as they are, so exact halves stay exact for `return_rgb`. \
            Lab values outside the sRGB gamut are clamped (`xyz_to_srgb` clamps them).
    """
    match space:
        case MixSpace.SRGB:
            return tuple(values)
        case MixSpace.SRGB_LINEAR:
            RGB = tf.srgb(tuple(values), depth=depth, output=RGBOut.NORMALIZED)
        case MixSpace.LAB:
            white = {"observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
            css_d50 = Illuminant.CSS_D50
            XYZ = co.lab_to_xyz(tuple(values), lab_illuminant=css_d50, xyz_illuminant=css_d50, **white)
            RGB = co.xyz_to_srgb(XYZ, illuminant=css_d50, output=RGBOut.NORMALIZED, **white)
        case _:
            raise TypeError("space must be a MixSpace member!")
    max_value = 2 ** depth - 1
    # float(): xyz_to_srgb gives numpy floats
    return tuple(float(i) * max_value for i in RGB)


def check_hsw(vals: tuple | list, output = HueOut.ROUND) -> HueTriplet:
    """### Checks if 3-element values HSW (W-wildcard, could be Lightness, Value, etc.) have correct type of elements

    ### Args:
        `vals` (tuple | list): Tuple/list of 3 values or tuple/list containing 1 tuple/list with 3 values
        `output` (HueOut, optional): The ranges of the returned values, see `HueOut`. Nothing is rounded, \
            so `ROUND` returns the same as `DIRECT`.

    ### Returns:
        tuple[H, S, W]
    """
    # If there's only one element in vals, assume it's a tuple and make vals the first element of vals
    if len(vals) == 1:
        vals = vals[0]
    # The tuple can't contain other than 3 elements
    if len(vals) != 3:
        raise ValueError("Invalid input format!")

    H, S, W = vals  # Hue, Saturation, Wildcard (Value, Lightness, Intensity, etc)

    # Check if all H, S, W elements are the same type and in the correct range
    if isinstance(H, int) and isinstance(S, int) and isinstance(W, int):
        if not 0 <= H < 360:
            raise ValueError("Hue must be in range 0-359 degrees!")
        if not (0 <= S <= 100 and 0 <= W <= 100):
            raise ValueError("The value must be in range 0-100%!")

        match output:
            case HueOut.NORMALIZED:
                return H / 360, S / 100, W / 100
            case HueOut.HALF_NORMALIZED:
                return H, S / 100, W / 100
            case HueOut.ROUND | HueOut.DIRECT:
                return vals
            case _:
                raise TypeError("Wrong output type!")

    if isinstance(H, float) and isinstance(S, float) and isinstance(W, float):
        if not 0 <= H <= 1:
            raise ValueError("Hue must be in range 0-1!")
        if not (0 <= S <= 1 and 0 <= W <= 1):
            raise ValueError("The value must be in range 0-1!")
        # Hue 1.0 is 360 degrees, the same hue as 0 (red). Joblove & Greenberg (SIGGRAPH 1978, eq. 2) give
        # the hue "in revolutions modulo 1": https://doi.org/10.1145/965139.807362. CSS Color 4, 4.3
        # normalizes hues to [0, 360): https://www.w3.org/TR/css-color-4/#hue-syntax
        H %= 1

        match output:
            case HueOut.NORMALIZED:
                return H, S, W
            case HueOut.HALF_NORMALIZED:
                return H * 360, S, W
            case HueOut.ROUND | HueOut.DIRECT:
                return H * 360, S * 100, W * 100
            case _:
                raise TypeError("Wrong output type!")

    if isinstance(H, int) and isinstance(S, float) and isinstance(W, float):
        if not 0 <= H < 360:
            raise ValueError("Hue must be in range 0-359 degrees!")
        if not (0 <= S <= 1 and 0 <= W <= 1):
            raise ValueError("The value must be in range 0-1!")

        match output:
            case HueOut.NORMALIZED:
                return vals[0] / 360, S, W
            case HueOut.HALF_NORMALIZED:
                return vals
            case HueOut.ROUND | HueOut.DIRECT:
                return H, S * 100, W * 100
            case _:
                raise TypeError("Wrong output type!")

    raise TypeError("All elements must be the same type (int | float) \
        or Hue - int, the rest - float")


def check_hcl(HCL, big_float):
    """### Checks if an HCL color is valid and outputs H in radians (-pi to pi) and C, L in range 0-1

    ### Args:
        `HCL` (tuple | list): Tuple/list of 3 values (Hue, Chroma, Luminosity)
        `big_float` (bool, optional): Whether the input HCL values are floats in range 0-100

    ### Returns:
        tuple[H, C, L]
    """
    # If there's only one element in vals, assume it's a tuple and make vals the first element of vals
    if len(HCL) == 1:
        HCL = HCL[0]
    # The tuple can't contain other than 3 elements
    if len(HCL) != 3:
        raise ValueError("Invalid input format!")
    H, C, L = HCL
    if isinstance(H, int) and isinstance(C, int) and isinstance(L, int):
        C /= 255
        L /= 255
    elif isinstance(H, int) and isinstance(C, float) and isinstance(L, float):
        if big_float:
            C /= 255
            L /= 255
    elif isinstance(H, float) and isinstance(C, float) and isinstance(L, float):
        if big_float:
            C /= 255
            L /= 255
        else:
            H *= 360
    else:
        raise ValueError("Invalid input format!")
    # Chroma range - 255 with defaults. # TODO: Test with different gamma and Y0
    # Luminance range - 255 with defaults. # TODO: Test with different gamma and Y0
    # Hue in degrees (0-360, red at 0) to radians in (-pi, pi], the range of the HCL equations
    H = radians(H - 360 if H > 180 else H)
    return H, C, L


def add_to_triplets(triplets: list, element: int | float):
    """### Adds one of the consecutive R, G, B values passed to a function to a list of (R, G, B) triplets
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `triplets` (list): A list of lists of up to 3 integers or floats. The last one may have fewer than 3.
        `element` (int | float): An RGB element. Integer in range 0-255 or float in range 0-1
    """
    # Put the element as the first one in the first RGB triplet
    if not triplets:
        triplets.append([element])
    else:
        # Add to the triplet with less than 3 values or create a new one
        for count, lst in enumerate(triplets):
            if len(lst) != 3:
                lst.append(element)
                break
            if count == len(triplets) - 1:
            #* if not len(triplets[-1]) % 3: # Alternative
                triplets.append([element])
                break


def round_half_up(value: int | float) -> int:
    """### Rounds to the nearest integer, with halves towards +infinity: 2.5 gives 3 and -2.5 gives -2

    CSS Color 4 rounds a color component that can't keep its precision "towards +∞" (5.1), and so does \
        every serialization of color values (16). Python's round() gives halves to the even integer (2.5 gives 2).
        https://www.w3.org/TR/css-color-4/#rgb-functions

    ### Args:
        `value` (int | float): The number to round
    """
    whole = floor(value)
    return whole + 1 if value - whole >= 0.5 else whole


def bisect_largest(fits) -> float:
    """### Returns the largest value in range 0-1 for which `fits(value)` is True, assuming `fits(0)` is True

    ### Args:
        `fits` (Callable[[float], bool]): True for the values up to the one searched for, False above it
    """
    smaller, larger = 0.0, 1.0
    for _ in range(60):
        middle = (smaller + larger) / 2
        smaller, larger = (middle, larger) if fits(middle) else (smaller, middle)
    return smaller


def max_brightness(H: float, S: float, model: ColorModel) -> float:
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
            brightest = co.hsv_to_rgb(H, float(S), 1.0, output=RGBOut.NORMALIZED)
            return co.rgb_to_hsp(brightest, output=HueOut.NORMALIZED)[2]
        case ColorModel.HSI:
            # From hsi_to_rgb: the largest channel is I x (1 + S x (2 - Z) / (1 + Z)), and it must be at most 1
            Z = 1 - abs((H * 6) % 2 - 1)
            return (1 + Z) / (1 + Z + S * (2 - Z))
    return 1.0


def max_saturation(H: float, W: float, model: ColorModel) -> float:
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
            if max_brightness(H, 1.0, model) >= W:
                return 1.0
            return bisect_largest(lambda saturation: max_brightness(H, saturation, model) >= W)
        case ColorModel.HSI:
            # The inverse of max_brightness: I x (1 + S x (2 - Z) / (1 + Z)) = 1, solved for S
            if W == 0:
                return 1.0
            Z = 1 - abs((H * 6) % 2 - 1)
            return min((1 / W - 1) * (1 + Z) / (2 - Z), 1.0)
    return 1.0


def color_matrix(RGB: Triplet, matrix: tuple) -> TupleTriplet:
    """### Multiplies normalized R, G, B by a 3x3 matrix and clamps the result to range 0-1

    Filter Effects clamps the result of every filter primitive to the allowed range:
        https://www.w3.org/TR/filter-effects-1/#FilterPrimitivesOverviewIntro

    ### Args:
        `RGB` (Triplet): R, G, B in range 0-1
        `matrix` (tuple): 3 rows of 3 coefficients

    ### Returns:
        TupleTriplet: The new R, G, B as floats in range 0-1
    """
    return tuple(min(max(sum(coefficient * channel for coefficient, channel in zip(row, RGB)), 0.0), 1.0)
                 for row in matrix)


def saturate_matrix(amount: float) -> tuple:
    """### The feColorMatrix "saturate" matrix of Filter Effects Level 1
    https://www.w3.org/TR/filter-effects-1/#attr-valuedef-type-saturate

    The coefficients 0.213, 0.715 and 0.072 are luminance weights. Each row adds up to 1, so greys stay grey.

    ### Args:
        `amount` (float): 0 gives grey, 1 leaves the color as it is and values above 1 oversaturate it

    ### Returns:
        tuple: 3 rows of 3 coefficients
    """
    return ((0.213 + 0.787 * amount, 0.715 - 0.715 * amount, 0.072 - 0.072 * amount),
            (0.213 - 0.213 * amount, 0.715 + 0.285 * amount, 0.072 - 0.072 * amount),
            (0.213 - 0.213 * amount, 0.715 - 0.715 * amount, 0.072 + 0.928 * amount))


def hue_rotate_matrix(degrees: float) -> tuple:
    """### The feColorMatrix "hueRotate" matrix of Filter Effects Level 1
    https://www.w3.org/TR/filter-effects-1/#attr-valuedef-type-huerotate

    It rotates the color around the grey axis while keeping its luminance. Each row adds up to 1, so greys \
        stay grey.

    ### Args:
        `degrees` (float): The rotation angle

    ### Returns:
        tuple: 3 rows of 3 coefficients
    """
    cos_angle, sin_angle = cos(radians(degrees)), sin(radians(degrees))
    luminance = (0.213, 0.715, 0.072)
    cos_part = ((0.787, -0.715, -0.072), (-0.213, 0.285, -0.072), (-0.213, -0.715, 0.928))
    sin_part = ((-0.213, -0.715, 0.928), (0.143, 0.140, -0.283), (-0.787, 0.715, 0.072))
    return tuple(tuple(base + cos_angle * cos_value + sin_angle * sin_value
                       for base, cos_value, sin_value in zip(luminance, cos_row, sin_row))
                 for cos_row, sin_row in zip(cos_part, sin_part))


def model_converters(model: ColorModel) -> tuple:
    """### Returns the RGB-to-model and model-to-RGB converters of a hue model (HSL, HSV, HSP or HSI)

    ### Args:
        `model` (ColorModel): HSL, HSV, HSP or HSI

    ### Raises:
        ValueError: If `model` is RGB
    """
    # A function rather than a module-level table: converters imports this module, so its functions may not
    # exist yet while this module loads.
    match model:
        case ColorModel.HSL:
            return co.rgb_to_hsl, co.hsl_to_rgb
        case ColorModel.HSV:
            return co.rgb_to_hsv, co.hsv_to_rgb
        case ColorModel.HSP:
            return co.rgb_to_hsp, co.hsp_to_rgb
        case ColorModel.HSI:
            return co.rgb_to_hsi, co.hsi_to_rgb
    raise ValueError(f"{model.name} isn't a hue model!")


def scheme_color(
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
    """
    if model == ColorModel.RGB:
        # Tints, tones and shades: mixing a color with a grey keeps its hue. `saturation` is how much of the
        # color is kept, and `lightness` is the lightness of the grey.
        return tuple(i * saturation + lightness * (1 - saturation) for i in RGB)
    # A grey has no hue, so it gets no saturation: with hue 0 it would turn red.
    # CSS Color 4, 4.4.1: https://www.w3.org/TR/css-color-4/#powerless
    if max(RGB) == min(RGB):
        saturation = 0.0
    # HSP and HSI can describe colors brighter than R, G and B allow. Clamping R, G or B would change the
    # hue, so the brightness is lowered to the most the hue and saturation allow.
    lightness = min(lightness, max_brightness(H, saturation, model))
    return model_converters(model)[1](H, saturation, lightness, depth=depth, output=RGBOut.NORMALIZED)


def scheme_lightness(
    start: float,
    count: int,
    step: float,
    growth: float,
    step_variation: float,
    lightness_range: tuple,
    rng) -> list[float]:
    """### Returns the lightness of `count` colors spaced around `start`, for color_utils.monochrome_scheme_alt

    Gap k on each side of `start` is step x growth ** (k - 1). With `step_variation`, each gap is \
    random, up to +/- `step_variation` from that size, but no smaller than 0.02 (or than the gap \
    itself, when it is smaller). The `count` points nearest to `start` inside `lightness_range` \
    are kept. When fewer fit, the part of each gap above 0.02 shrinks by the same factor until \
    enough fit. Only when gaps of 0.02 don't fit either do all the gaps shrink further.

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

    def fitting(scale: float = 1.0, floor_scale: float = 1.0) -> list[float]:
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
                    floor = min(minimum_gap, gap)
                    total += floor * floor_scale + (gap - floor) * scale
                    side_distances.append(total)
            lightness += [start + side * distance for distance in side_distances if distance <= room[side]]
        return lightness

    lightness = fitting()
    if len(lightness) < count:
        if len(fitting(scale=0.0)) >= count:
            scale = bisect_largest(lambda value: len(fitting(scale=value)) >= count)
            lightness = fitting(scale=scale)
        else:
            floor_scale = bisect_largest(lambda value: len(fitting(scale=0.0, floor_scale=value)) >= count)
            lightness = fitting(scale=0.0, floor_scale=floor_scale)
    nearest = sorted(lightness, key=lambda value: (abs(value - start), value))[:count]
    return sorted(nearest, key=lambda value: (value < start, value))


def check_percent(value: int | float) -> float:
    """### Checks a percentage (an alpha, a mix weight, etc.) and returns it as a float in range 0-1

    ### Args:
        `value` (int | float): An int in range 0-100 or a float in range 0-1

    ### Raises:
        TypeError: If the value isn't an int or a float
        ValueError: If the value is out of range

    ### Returns:
        float: The value in range 0-1
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("A percentage must be an int in range 0-100 or a float in range 0-1")
    if isinstance(value, int):
        if not 0 <= value <= 100:
            raise ValueError(f"{value} is outside the range 0-100!")
        return value / 100
    if not 0 <= value <= 1:
        raise ValueError(f"{value} is outside the range 0-1! Use an int for a percentage in range 0-100.")
    return value


def check_xyz(XYZ, normalized: bool = False, big_float: bool = True):
    """### Checks XYZ values for errors and returns the requested type

    #### Y is normalized to 0-100 (or 0-1). X and Z have no upper limit: they depend on the illuminant \
        and the color space, e.g. the white of illuminant A has X = 109.85 and D75 has Z = 122.61 \
        (CIE 015:2018, Table 9.1). All three must be non-negative.

    ### Args:
        `XYZ` (tuple | list): X, Y, Z as 3 values or a tuple/list containing 1 tuple/list with the same
        `normalized` (bool, optional): Whether to return the result in range 0-1 rather than the default range 0-100
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100

    ### Returns:
        tuple: X, Y, Z
    """
    if not isinstance(XYZ, (tuple, list)):
        raise TypeError("Argument must be either a type str | list | tuple")

    # If XYZ is a tuple with length == 1, assume the element is a tuple/list and assign it as color
    if len(XYZ) == 1:
        XYZ = XYZ[0]
    # The tuple/list can only be len(3)
    if len(XYZ) != 3:
        raise ValueError("Incorrect XYZ input!")

    X, Y, Z = XYZ

    # Check if all X, Y, Z elements are the same type and in the correct range
    if isinstance(X, int) and isinstance(Y, int) and isinstance(Z, int):
        if not (X >= 0 and 0 <= Y <= 100 and Z >= 0):
            raise ValueError("Integer types: X and Z must be >= 0 and Y in the range 0-100")
    elif isinstance(X, float) and isinstance(Y, float) and isinstance(Z, float):
        if big_float:
            if not (X >= 0 and 0 <= Y <= 100 and Z >= 0):
                raise ValueError("X and Z must be >= 0 and Y in the range 0-100")
            return (X/100, Y/100, Z/100) if normalized else (X, Y, Z)
        if not (X >= 0 and 0 <= Y <= 1 and Z >= 0):
            raise ValueError("Float types: X and Z must be >= 0 and Y in the range 0-1")
        return (X, Y, Z) if normalized else (X*100, Y*100, Z*100)
    else:
        raise TypeError("All elements in the list/tuple must be the same type (int | float)")

    # Convert to 0-1 range if normalized
    return (X/100, Y/100, Z/100) if normalized else (X, Y, Z)


def check_yxy(Yxy, big_float: bool = True) -> TupleTriplet:
    """### Checks Yxy values for errors and returns them with Y in range 0-1

    ### Args:
        `Yxy` (tuple | list): Y as an int(0, 100), float(0, 100) or float(0, 1), and x, y as chromaticity \
            coordinates in range 0-1, or a tuple/list containing 1 tuple/list with the same
        `big_float` (bool, optional): Whether a float Y is in range 0-100 (an int Y always is). Defaults to True.

    ### Raises:
        TypeError: If a value isn't an int or a float
        ValueError: If there aren't 3 values, a value is out of range, x + y > 1, or y = 0 for a color \
            that isn't black (y = 0 lies outside the spectral locus)

    ### Returns:
        TupleTriplet: Y, x, y as floats, all three in range 0-1
    """
    if len(Yxy) == 1:
        Yxy = Yxy[0]
    if not isinstance(Yxy, (tuple, list)) or len(Yxy) != 3:
        raise ValueError("Incorrect Yxy input!")

    Y, x, y = Yxy
    if not all(isinstance(i, (int, float)) and not isinstance(i, bool) for i in (Y, x, y)):
        raise TypeError("Y, x and y must be int or float values")
    if isinstance(Y, int) or big_float:
        Y /= 100
    if not (0 <= Y <= 1 and 0 <= x <= 1 and 0 <= y <= 1 and x + y <= 1):
        raise ValueError("Y must be in range 0-100 (or 0-1), x and y in range 0-1 with x + y <= 1")
    if y == 0 and Y != 0:
        raise ValueError("y can only be 0 for black (Y = 0)")

    return Y, x, y


def check_ycbcr_standard(standard: YCbCrStandard) -> tuple[float, float]:
    """### Returns the luma weights (Kr, Kb) of a Y'CbCr standard from constants.YCBCR_WEIGHTS

    ### Args:
        `standard` (YCbCrStandard): The standard

    ### Raises:
        TypeError: If the standard isn't a YCbCrStandard member
    """
    if not isinstance(standard, YCbCrStandard):
        raise TypeError(f"Standard must be a YCbCrStandard member, one of: {[i.name for i in YCbCrStandard]}")
    return YCBCR_WEIGHTS[standard]


@cache
def ycbcr_integer_weights(standard: YCbCrStandard) -> tuple[int, int, int]:
    """### Returns the luma weights of a Y'CbCr standard as integers kr, kb over a common denominator

    The weights are read as the decimals the standards print (0.2126 = 1063/5000), not as binary floats.

    ### Args:
        `standard` (YCbCrStandard): The standard

    ### Raises:
        TypeError: If the standard isn't a YCbCrStandard member

    ### Returns:
        tuple[int, int, int]: kr, kb and the denominator, with Kr = kr / denominator and Kb = kb / denominator
    """
    Kr, Kb = (Fraction(repr(k)) for k in check_ycbcr_standard(standard))
    denom = lcm(Kr.denominator, Kb.denominator)
    return Kr.numerator * (denom // Kr.denominator), Kb.numerator * (denom // Kb.denominator), denom


def check_ycbcr(YCbCr, depth: int = 8, legal: bool = True) -> TupleTriplet:
    """### Checks Y'CbCr values for errors and returns them as the normalized signals E'Y, E'CB, E'CR

    ### Args:
        `YCbCr` (tuple | list): Y', Cb, Cr either as int code values of `depth` bits (legal range: Y' in range \
            16-235 and Cb, Cr in range 16-240 at 8 bits; full range: 0-255), or as floats E'Y in range 0-1 and \
            E'CB, E'CR in range -0.5 to 0.5, or a tuple/list containing 1 tuple/list with the same
        `depth` (int, optional): The bit depth of int code values. Defaults to 8.
        `legal` (bool, optional): Whether int code values are legal (narrow) range or full range. Defaults to True.

    ### Raises:
        TypeError: If the values aren't all ints or all floats
        ValueError: If there aren't 3 values or a value is out of range

    ### Returns:
        TupleTriplet: E'Y in range 0-1, E'CB and E'CR in range -0.5 to 0.5 (code values in the foot- and headroom \
            give values slightly outside these ranges)
    """
    if len(YCbCr) == 1:
        YCbCr = YCbCr[0]
    if not isinstance(YCbCr, (tuple, list)) or len(YCbCr) != 3:
        raise ValueError("Incorrect Y'CbCr input!")

    Y, Cb, Cr = YCbCr
    if all(isinstance(i, int) and not isinstance(i, bool) for i in (Y, Cb, Cr)):
        max_value = 2 ** depth - 1
        if not all(0 <= i <= max_value for i in (Y, Cb, Cr)):
            raise ValueError(f"Int Y'CbCr values are {depth}-bit code values in range 0-{max_value}")
        # Undo the quantization of ITU-T H.273 8.3 (legal range: eq. 30 to 32, full range: eq. 36 to 38)
        if legal:
            scale = 2 ** (depth - 8)
            return (Y / scale - 16) / 219, (Cb / scale - 128) / 224, (Cr / scale - 128) / 224
        mid = 2 ** (depth - 1)
        return Y / max_value, (Cb - mid) / max_value, (Cr - mid) / max_value
    if all(isinstance(i, float) for i in (Y, Cb, Cr)):
        if not (0 <= Y <= 1 and -0.5 <= Cb <= 0.5 and -0.5 <= Cr <= 0.5):
            raise ValueError("Float Y'CbCr values must be E'Y in range 0-1 and E'CB, E'CR in range -0.5 to 0.5")
        return Y, Cb, Cr
    raise TypeError("All Y'CbCr values must be the same type: int (code values) or float (normalized)")


def return_rgb(
    RGB: Triplet, output: RGBOut, depth: int = 8, clamp: bool = True, normalized_input: bool = False) -> HexOrTuple:
    """### Returns R, G, B values in the output format `output` asks for
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `RGB` (Triplet): The input color
        `output` (RGBOut): The output format, see `RGBOut`
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `clamp` (bool, optional): Clamps the values in valid range. Ex. -1 to 0, 262 to 255 for range 0-255. Defaults to True.
        `normalized_input` (bool): Whether the R, G, B values are in range 0-1 or the default range 0-255

    ### Raises:
        ValueError: If `output` is hex/hexp and a value is outside the depth's range (only possible without `clamp`)

    ### Returns:
        HexOrTuple: A hex string, or a tuple (R, G, B)
    """
    if depth % 1 != 0:
        raise ValueError("Depth value must be an integer number passed either as int or float")

    # Get the max value for the chosen bit depth
    length = (2 ** depth) - 1
    R, G, B = RGB

    # Clamp the values to a valid range.
    if clamp:
        R, G, B = (max(min(i, 1.0), 0.0) if normalized_input else type(i)(max(min(i, length), 0)) for i in (R, G, B))

    # Return desired output type based on input
    match output:
        case RGBOut.HEX | RGBOut.HEXP:
            # Hex digits hold whole numbers, so normalized and DIRECT (float 0-255) values are rounded
            scale = length if normalized_input else 1
            R, G, B = (round_half_up(i * scale) for i in (R, G, B))
            # Hex digits can't hold values outside the depth's range
            if not all(0 <= i <= length for i in (R, G, B)):
                raise ValueError(f"{R, G, B} is outside the {depth}-bit range 0-{length} and can't be written as hex!")

            # Return new color in hex color format
            pound_sign = output == RGBOut.HEXP
            return co.rgb_to_hex(R, G, B, depth=depth, pound=pound_sign)
        case RGBOut.ROUND:
            scale = length if normalized_input else 1
            return tuple(round_half_up(i * scale) for i in (R, G, B))
        case RGBOut.NORMALIZED:
            return (R, G, B) if normalized_input else (R / length, G / length, B / length)
        case RGBOut.DIRECT:
            return (R * length, G * length, B * length) if normalized_input else (R, G, B)
        case _:
            raise TypeError("Wrong output type!")


def return_alpha(alpha: float, output: RGBOut, depth: int = 8) -> str | int | float:
    """### Returns an alpha in the same form as `return_rgb` returns one of R, G and B
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. If you want \
        to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `alpha` (float): The alpha in range 0-1. Values outside it are clamped.
        `output` (RGBOut): The output format, as for one of R, G and B, see `RGBOut`. `HEX` and `HEXP` \
            both return the alpha's hex digits with no pound sign, "b8" for 0.72, since "#" marks a whole color.
        `depth` (int | float): The bit depth of the output. Defaults to 8-bit (range 0-255)

    ### Raises:
        TypeError: If `output` is not an RGBOut member

    ### Returns:
        str | int | float: The alpha in the requested form
    """
    if depth % 1 != 0:
        raise ValueError("Depth value must be an integer number passed either as int or float")

    max_value = 2 ** int(depth) - 1
    alpha = max(min(alpha, 1.0), 0.0)

    match output:
        case RGBOut.HEX | RGBOut.HEXP:
            # As many digits as one of R, G and B has at this depth
            digits = len(f"{max_value:x}")
            return f"{round_half_up(alpha * max_value):0{digits}x}"
        case RGBOut.ROUND:
            return round_half_up(alpha * max_value)
        case RGBOut.NORMALIZED:
            return alpha
        case RGBOut.DIRECT:
            return alpha * max_value
        case _:
            raise TypeError("Wrong output type!")


def return_hsw(HSW: tuple | list, output: HueOut, normalized_input: bool = False) -> HueTriplet:
    """### Returns H, S, W values in the output format `output` asks for

    ### Args:
        `HSW` (tuple | list): Hue, Saturation, Wildcard (Either Value, Lightness or Intensity)
        `output` (HueOut): The output format, see `HueOut`
        `normalized_input` (bool): Whether the H, S, W values are in range 0-1 or the default range 0-100

    ### Returns:
        tuple[H, S, W]
    """
    H, S, W = HSW
    # The hue wraps to [0, 360) in every output: 359.6 rounds to 360, which is 0 (red), not 359.
    # CSS Color 4, 4.3: https://www.w3.org/TR/css-color-4/#hue-syntax
    deg = H * 360 if normalized_input else H
    match output:
        case HueOut.ROUND:
            return ((round(deg) % 360, round(S * 100), round(W * 100))
                    if normalized_input else (round(deg) % 360, round(S), round(W)))
        case HueOut.NORMALIZED:
            return (H % 1, min(S, 1.0), min(W, 1.0)) if normalized_input else ((H / 360) % 1, S / 100, W / 100)
        case HueOut.HALF_NORMALIZED:
            return (round(deg) % 360, S, W) if normalized_input else (round(deg) % 360, S / 100, W / 100)
        case HueOut.DIRECT:
            return (deg % 360, min(S * 100, 100.0), min(W * 100, 100.0)) if normalized_input else (H % 360, S, W)
        case _:
            raise TypeError("Wrong output type!")

def return_scalar(
    val: int | float,
    output: ScaleOut,
    min_max: tuple | list = (0, 100),
    clamp: bool = False,
    normalized_input: bool = False) -> int | float:
    """### Returns a single value in the output format `output` asks for

    ### Args:
        `val` (int | float): The value to be returned as the requested type
        `output` (ScaleOut): The output format, see `ScaleOut`
        `min_max` (tuple | list, optional): The min and max allowed values before clamping. Defaults to (0, 100).
        `clamp` (bool, optional): Clamps the value in the range specified in `min_max`. Defaults to False.
        `normalized_input` (bool): Whether the input value is in range 0-1 or the default range 0-100

    ### Raises:
        TypeError: If `output` is not a ScaleOut member

    ### Returns:
        int | float: The value in the requested range and type
    """
    limits = min_max if clamp else (float('-inf'), float('inf'))

    match output:
        case ScaleOut.ROUND:
            val = round(val * min_max[1]) if normalized_input else round(val)
        case ScaleOut.NORMALIZED:
            if clamp:
                limits = (0.0, 1.0) if 0 in min_max else (-1.0, 1.0)
            val = val if normalized_input else val / min_max[1]
        case ScaleOut.DIRECT:
            val = val * min_max[1] if normalized_input else val
        case _:
            raise TypeError("Wrong output type!")
    return max(min(val, limits[1]), limits[0])


def return_scale(vals: tuple | list, output: ScaleOut, min_max: tuple | list = (0, 100), clamp: bool = False,
                normalized_input: bool = False) -> tuple[int, int, int] | tuple[float, float, float]:
    """### Returns several values in the output format `output` asks for, each as `return_scalar` does

    ### Args:
        `vals` (tuple | list): The values to be returned as the requested type
        `output` (ScaleOut): The output format, see `ScaleOut`
        `min_max` (tuple | list, optional): The min and max allowed values before clamping. Defaults to (0, 100).
        `clamp` (bool, optional): Clamps the values in the specified in `min_max` range. Defaults to False.
        `normalized_input` (bool): Whether the input values are in range 0-1 or the default range 0-100

    ### Returns:
        tuple: Three values in the requested range and type.
    """
    return [return_scalar(i, output, min_max=min_max, clamp=clamp, normalized_input=normalized_input) for i in vals]
