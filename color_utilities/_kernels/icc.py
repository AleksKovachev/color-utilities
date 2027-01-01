"""The math of the conversions with ICC profiles, with no checks and no formatting

The functions `make_...` prepare a conversion for one profile and one rendering intent, and return a function that \
    converts a color, or one array for each value of a color, for many colors at once. Preparing takes much longer \
    than a conversion, so it's done once per profile.

The colors of a device are on the 0-1 scale, whatever its color space, except L*a*b* and XYZ, which have their usual \
    values. Between two profiles, colors are X, Y, Z with Y = 1 at the white, relative to the ICC D50 white. The names \
    (transform, CLUT, connection space, ...) are those of the specification.

Specification: https://www.color.org/specification/ICC.1-2022-05.pdf. The sections in the comments are its sections.
"""
# pylint: disable=invalid-name
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from itertools import accumulate
from math import inf, log10, sqrt
from types import MappingProxyType
from typing import Final

import numpy
from numpy import ndarray, polyfit, where
from numpy.linalg import pinv

from .._internal.icc_profiles import (CLUT, Curve, Element, FormulaSegment, ICCProfile, Matrix, NamedColor,
                                      ParametricCurve, SampledCurve, SampledSegment, SegmentedCurve, Transform)
from .._internal.numeric import apply_matrix
from ..data.illuminants import ILLUMINANTS
from ..options import ICCRenderingIntent, Illuminant, Observer
from ..types import Triplet
from .cie import Lab_to_XYZ, XYZ_to_Lab

# A prepared conversion of a color with any number of channels, or of one array for each channel.
# A curve takes one value or one array.
Conversion = Callable[[Sequence[float]], Sequence[float]]
CurveFunction = Callable[[float], float]

D50: Final[tuple[float, float, float]] = ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50]

# 10.10: the 16-bit L*a*b* codes of a lut16Type are those of version 2, where FF00h stands for L* = 100, not FFFFh
LEGACY_LAB: Final[float] = 0xFF00 / 0xFFFF
# In the lut8Type tables that colors are converted to a device with, a* = b* = 0 is exactly the middle of the range,
# 128 / 256, although 10.11 says 80h, which is 128 / 255. The makers of the profiles put the neutral colors on the
# middle grid point. With the code of the specification, colors sent to the inks and back with the profiles of Adobe
# (19) and X-Rite (1) come out about 0.5 too high in a* and b*, and with the middle they don't. Photoshop does the same.
MIDDLE_AB: Final[float] = 255 / 256
# 6.3.4.2: the 16-bit code 8000h stands for 1 in X, Y and Z
XYZ_TO_CODES: Final[tuple[float, float, float]] = (0x8000 / 0xFFFF,) * 3
CODES_TO_XYZ: Final[tuple[float, float, float]] = (0xFFFF / 0x8000,) * 3
# The tags of the transforms in each direction, without the number of the intent. The ones with floats come first.
FROM_DEVICE: Final[tuple[str, str]] = ("D2B", "A2B")
TO_DEVICE: Final[tuple[str, str]] = ("B2D", "B2A")
# How many samples replace a curve whose formula has no simple inverse
INVERSE_SAMPLES: Final[int] = 4096

# The darkest color of a device, by its color space. The other color spaces have none that is the same for every device.
DARKEST_COLORS: Final[Mapping[str, tuple[float, ...]]] = MappingProxyType({
    "GRAY": (0.0,), "RGB": (0.0,) * 3, "CMY": (1.0,) * 3, "CMYK": (1.0,) * 4, "XYZ": (0.0,) * 3, "Lab": (0.0,) * 3})
# 6.3.4.3, Table 16: the L* of black in the tables of version 4 for the perceptual and the saturation intent
REFERENCE_BLACK: Final[float] = 3.1373
# The highest L* that counts as a black point, from Adobe's document, 7.1
MAX_BLACK: Final[float] = 50.0


def make_black_point_compensation(source_black: float, target_black: float) -> Conversion:
    """### Returns the conversion of XYZ values that turns one black point into another and keeps D50, the white

    Without it, all colors darker than the black of the target become that black, and the details in the shadows are \
        lost. If the target is the darker one, its darkest colors would never be used.

    ### Args:
        `source_black` (float): The L* of the darkest color of the source, from `get_source_black_point`
        `target_black` (float): The L* of the darkest color of the target, from `get_target_black_point`

    ### References:
        - Adobe Systems' Implementation of Black Point Compensation, 7.3: \
            https://archive.color.org/files/AdobeBPC.pdf
        - ICC White Paper 40, 5: https://www.color.org/WP40-Black_Point_Compensation_2010-07-27.pdf
    """
    source_Y, target_Y = (Lab_to_XYZ((L, 0.0, 0.0), D50)[1] for L in (source_black, target_black))
    # X' = r * X + (1 - r) * Xn, and the same for Y and Z, where r is the ratio of the ranges from black to white
    ratio = (1 - target_Y) / (1 - source_Y)
    X_offset, Y_offset, Z_offset = ((1 - ratio) * i for i in D50)

    def compensate(color: Triplet) -> tuple[float, float, float]:
        X, Y, Z = color
        return ratio * X + X_offset, ratio * Y + Y_offset, ratio * Z + Z_offset

    return compensate


def get_source_black_point(profile: ICCProfile, intent: ICCRenderingIntent) -> float | None:
    """### Returns the L* of the darkest color of a profile that colors are converted from

    Its a* and b* don't count, so the compensation doesn't tint the colors.

    ### Returns:
        float | None: The L* in range 0-50, or None if the color space has no known darkest color, or if the profile \
            can't convert its colors to XYZ. Adobe's programs don't compensate the black point of such profiles either.

    ### References:
        - Adobe Systems' Implementation of Black Point Compensation, 6.3 and 7.1: \
            https://archive.color.org/files/AdobeBPC.pdf
        - ICC White Paper 40, 6: https://www.color.org/WP40-Black_Point_Compensation_2010-07-27.pdf
    """
    if not _has_black_point(profile):
        return None
    color = DARKEST_COLORS[profile.color_space]
    if (profile.color_space == "CMYK" and profile.profile_class == "Output"
            and _get_transform(profile, TO_DEVICE, ICCRenderingIntent.PERCEPTUAL) is not None):
        # Presses can't print all inks at 100%, so the perceptual table tells which inks its maker uses for black.
        # LittleCMS does this only for the relative intent, but Adobe's document and Photoshop for all of them.
        color = make_XYZ_to_device(profile, ICCRenderingIntent.PERCEPTUAL)((0.0, 0.0, 0.0))
    return _get_L(make_device_to_XYZ(profile, intent)(color), MAX_BLACK)


def get_target_black_point(profile: ICCProfile, intent: ICCRenderingIntent) -> float | None:
    """### Returns the L* of the darkest color of a profile that colors are converted to

    The tables of a profile usually give the same black to a range of dark colors. The black point is where that range \
        ends, so that all the colors above it stay different.

    ### Returns:
        float | None: The L* in range 0-50, or None for the profiles that `get_source_black_point` gives None for

    ### References:
        - Adobe Systems' Implementation of Black Point Compensation, 7.2: \
            https://archive.color.org/files/AdobeBPC.pdf
    """
    if not _has_black_point(profile):
        return None
    # 7.2 of Adobe's document is only for tables of these color spaces. The others are like the source.
    if profile.color_space not in ("GRAY", "RGB", "CMYK") or _get_transform(profile, TO_DEVICE, intent) is None:
        return get_source_black_point(profile, intent)

    # Step 2: what the profile makes of the grays from black to white. LittleCMS uses 256 grays.
    to_device = make_XYZ_to_device(profile, intent)
    from_device = make_device_to_XYZ(profile, ICCRenderingIntent.RELATIVE_COLORIMETRIC)
    grays = [i / 255 * 100 for i in range(256)]
    results = [_get_L(from_device(to_device(Lab_to_XYZ((L, 0.0, 0.0), D50))), 100.0) for L in grays]
    # LittleCMS removes the noise of the tables: no result is above the ones of the lighter grays. The first one stays.
    results[1:] = list(accumulate(results[:0:-1], min))[::-1]
    lowest, highest = results[0], results[-1]
    if lowest >= highest:
        return 0.0

    # Step 3: if the grays above the darkest fifth hardly change, the black of the profile itself is good enough
    if intent is ICCRenderingIntent.RELATIVE_COLORIMETRIC:
        middle = lowest + 0.2 * (highest - lowest)
        if all(abs(result - L) < 4 for L, result in zip(grays, results) if L > middle):
            return get_source_black_point(profile, intent)

    # Step 4: a parabola through the shadows, y = t * x^2 + u * x + c, where y is 0 at the lowest result and 1 at the
    # highest one
    low, high = (0.1, 0.5) if intent is ICCRenderingIntent.RELATIVE_COLORIMETRIC else (0.03, 0.25)
    points = [(L, (result - lowest) / (highest - lowest)) for L, result in zip(grays, results)]
    shadows = [(x, y) for x, y in points if low <= y < high]
    if len(shadows) < 3:
        return 0.0
    t, u, c = map(float, polyfit(*zip(*shadows), 2))
    # The black point is where the parabola reaches the lowest result, as the text of Adobe's document says and as
    # LittleCMS does it. The formula printed there, -u / 2t, gives the vertex, which can be far too light.
    discriminant = u ** 2 - 4 * t * c
    if discriminant <= 0 or (t <= 0 and u <= 0):    # The parabola doesn't reach it, or doesn't rise
        return 0.0
    # (-u + sqrt(d)) / 2t, written so that a parabola that's nearly a straight line doesn't lose its digits
    x = (sqrt(discriminant) - u) / (2 * t) if u < 0 else -2 * c / (u + sqrt(discriminant))
    return min(max(x, 0.0), MAX_BLACK)


def make_device_to_XYZ(profile: ICCProfile, intent: ICCRenderingIntent) -> Conversion:
    """### Returns the conversion from the device of a profile to XYZ

    The XYZ values are relative to the white of the medium, which gives D50, except for `ABSOLUTE_COLORIMETRIC`, \
        where that white gives its own color. Black is Y = 0 in every version.

    ### Raises:
        ValueError: If the profile has no data for this direction
    """
    transform = _get_transform(profile, FROM_DEVICE, intent)
    if transform is not None:
        steps = _make_transform(profile, transform, True)
        if profile.connection_space == "Lab":
            steps.append(lambda color: Lab_to_XYZ(color, D50))
        if _has_reference_black(profile, intent):
            steps.append(make_black_point_compensation(REFERENCE_BLACK, 0.0))
        # 6.2.3: the D2B3 tag has absolute values already
        is_absolute = profile.transforms.get("D2B3") is transform
    elif profile.colorants is not None:     # F.3
        rows = profile.colorants.rows
        steps = [_make_curves(profile.curves), lambda color: apply_matrix(rows, color)]
        is_absolute = False
    elif profile.curves:                    # F.2: the curve gives the lightness, on the way from black to white
        curve = make_curve(profile.curves[0])
        if profile.connection_space == "Lab":
            steps = [lambda color: Lab_to_XYZ((100 * curve(color[0]), 0.0, 0.0), D50)]
        else:
            steps = [lambda color: _multiply(D50, (curve(color[0]),) * 3)]
        is_absolute = False
    else:
        raise ValueError(f"The ICC profile has no data to convert colors from its color space, {profile.color_space}!")
    if intent is ICCRenderingIntent.ABSOLUTE_COLORIMETRIC and not is_absolute:
        factors = _get_white_factors(profile)
        steps.append(lambda color: _multiply(color, factors))
    return chain(steps)


def make_XYZ_to_device(profile: ICCProfile, intent: ICCRenderingIntent) -> Conversion:
    """### Returns the conversion from XYZ to the device of a profile, the inverse of `make_device_to_XYZ`

    ### Raises:
        ValueError: If the profile has no data for this direction
    """
    steps: list[Conversion] = []
    transform = _get_transform(profile, TO_DEVICE, intent)
    is_absolute = transform is not None and profile.transforms.get("B2D3") is transform
    if intent is ICCRenderingIntent.ABSOLUTE_COLORIMETRIC and not is_absolute:
        X, Y, Z = _get_white_factors(profile)
        factors = (1 / X, 1 / Y, 1 / Z)
        steps.append(lambda color: _multiply(color, factors))
    if transform is not None:
        if _has_reference_black(profile, intent):
            steps.append(make_black_point_compensation(0.0, REFERENCE_BLACK))
        if profile.connection_space == "Lab":
            steps.append(lambda color: XYZ_to_Lab(color, D50))
        steps += _make_transform(profile, transform, False)
    elif profile.colorants is not None:     # F.3
        rows = pinv(profile.colorants.rows).tolist()
        steps += [lambda color: apply_matrix(rows, color), _apply_each([invert_curve(i) for i in profile.curves])]
    elif profile.curves:                    # F.2
        curve = invert_curve(profile.curves[0])
        if profile.connection_space == "Lab":
            steps.append(lambda color: (curve(XYZ_to_Lab(color, D50)[0] / 100),))
        else:
            steps.append(lambda color: (curve(color[1]),))
    else:
        raise ValueError(f"The ICC profile has no data to convert colors to its color space, {profile.color_space}!")
    return chain(steps)


def make_device_link(profile: ICCProfile) -> Conversion:
    """### Returns the conversion of a DeviceLink profile, from its first device straight to the second one

    ### Raises:
        ValueError: If the profile has no data for it
    """
    return chain(_make_transform(profile, _get_link_transform(profile), True))


def make_abstract_conversion(profile: ICCProfile) -> Conversion:
    """### Returns the conversion of an Abstract profile, which changes colors in the connection space: XYZ to XYZ

    ### Raises:
        ValueError: If the profile has no data for it
    """
    steps = _make_transform(profile, _get_link_transform(profile), True)
    # Both sides are the connection space
    if profile.color_space == "Lab":
        steps.insert(0, lambda color: XYZ_to_Lab(color, D50))
    if profile.connection_space == "Lab":
        steps.append(lambda color: Lab_to_XYZ(color, D50))
    return chain(steps)


def get_named_color_XYZ(profile: ICCProfile, color: NamedColor, intent: ICCRenderingIntent) -> tuple[float, float, float]:
    """### Returns the XYZ values of a color of a NamedColor profile, relative to the same white \
        as those of `make_device_to_XYZ`
    """
    values = tuple(code / 0xFFFF for code in color.connection_codes)
    if profile.connection_space == "Lab":
        XYZ = Lab_to_XYZ(_decode_legacy_Lab(values), D50)
    else:
        XYZ = _multiply(values, CODES_TO_XYZ)
    if intent is ICCRenderingIntent.ABSOLUTE_COLORIMETRIC:
        return _multiply(XYZ, _get_white_factors(profile))
    return XYZ


def chain(steps: Sequence[Conversion]) -> Conversion:
    """### Returns the conversion that applies steps one after the other"""
    steps = tuple(steps)

    def convert(color: Sequence[float]) -> tuple[float, ...]:
        for step in steps:
            color = step(color)
        return tuple(color)

    return convert


def make_curve(curve: Curve) -> CurveFunction:
    """### Returns the function of a curve. Inputs outside 0-1 count as 0 or 1, except in a `SegmentedCurve`."""
    if isinstance(curve, SegmentedCurve):
        return _make_segmented_curve(curve)
    if isinstance(curve, ParametricCurve):
        return _make_parametric_curve(curve)

    values, maximum = curve
    last = len(values) - 1
    table = _make_table(values).astype(float)

    def interpolate(value: float) -> float:
        if isinstance(value, ndarray):
            position = numpy.clip(value, 0, 1) * last
            index = numpy.minimum(position.astype(int), last - 1)
            return (table[index] + (table[index + 1] - table[index]) * (position - index)) / maximum
        position = _clamp(value) * last
        index = int(position)
        if index == last:
            return values[last] / maximum
        low = values[index]
        return (low + (values[index + 1] - low) * (position - index)) / maximum

    return interpolate


def invert_curve(curve: SampledCurve | ParametricCurve) -> CurveFunction:
    """### Returns the inverse of a curve. Values that the curve doesn't reach get the nearest one that it does.

    Where a curve starts or ends with a flat part, its lowest value gives 0 and its highest value 1, so that black \
        and white stay the ends of the scale.
    """
    if isinstance(curve, ParametricCurve):
        inverse = _invert_parametric_curve(curve)
        if inverse is not None:
            return inverse
        function = make_curve(curve)
        curve = SampledCurve([function(i / (INVERSE_SAMPLES - 1)) for i in range(INVERSE_SAMPLES)], 1)

    values, maximum = curve
    last = len(values) - 1
    is_falling = values[0] > values[last]
    # Curves should only rise or only fall. In one that doesn't, the running maximum skips the parts that turn back.
    values = tuple(accumulate(values[::-1] if is_falling else values, max))
    table = numpy.array(values, float)

    def find(value: float) -> float:
        if isinstance(value, ndarray):
            return find_array(value * maximum)
        value *= maximum
        if value <= values[0]:
            position = 0.0
        elif value >= values[last]:
            position = 1.0
        else:
            index = bisect_right(values, value)     # values[index - 1] <= value < values[index]
            low = values[index - 1]
            position = (index - 1 + (value - low) / (values[index] - low)) / last
        return 1 - position if is_falling else position

    def find_array(value: ndarray) -> ndarray:
        index = numpy.minimum(numpy.searchsorted(table, value, "right"), last)
        low = table[index - 1]
        width = table[index] - low      # Only 0 for values at the ends of the curve or outside them
        position = (index - 1 + (value - low) / where(width == 0, 1, width)) / last
        position = where(value <= table[0], 0.0, where(value >= table[last], 1.0, position))
        return 1 - position if is_falling else position

    return find


def _get_transform(profile: ICCProfile, directions: tuple[str, str], intent: ICCRenderingIntent) -> Transform | None:
    """Returns the transform of a profile for a rendering intent, or None if its curves are to be used (8.10.2)"""
    float_direction, direction = directions
    # The media-relative tables serve both colorimetric intents
    table = 1 if intent is ICCRenderingIntent.ABSOLUTE_COLORIMETRIC else intent.value
    for name in (f"{float_direction}{intent.value}", f"{direction}{table}", f"{direction}0"):
        if name in profile.transforms:
            return profile.transforms[name]
    return None


def _has_black_point(profile: ICCProfile) -> bool:
    """Returns whether the darkest color of a profile is known, and its XYZ values too"""
    return profile.color_space in DARKEST_COLORS and (
        bool(profile.curves) or _get_transform(profile, FROM_DEVICE, ICCRenderingIntent.RELATIVE_COLORIMETRIC) is not None)


def _has_reference_black(profile: ICCProfile, intent: ICCRenderingIntent) -> bool:
    """Returns whether the tables of a profile for an intent have the black of the reference medium instead of L* = 0

    6.3.4.3: version 4 prescribes that black, and the scaling between it and the black of version 2. \
        Photoshop scales too, whether the black point compensation is on or off."""
    return profile.version[0] >= 4 and intent in (ICCRenderingIntent.PERCEPTUAL, ICCRenderingIntent.SATURATION)


def _get_L(XYZ: Triplet, highest: float) -> float:
    """Returns the L* of a color, clipped to the range from 0 to `highest`"""
    return min(max(XYZ_to_Lab(XYZ, D50)[0], 0.0), highest)


def _get_link_transform(profile: ICCProfile) -> Transform:
    """Returns the transform of a DeviceLink or an Abstract profile (8.10.3)"""
    for name in ("D2B0", "A2B0"):
        if name in profile.transforms:
            return profile.transforms[name]
    raise ValueError(f"The {profile.profile_class} profile has no transform!")


def _get_white_factors(profile: ICCProfile) -> Triplet:
    """Returns the factors that turn XYZ values relative to the white of the medium into absolute ones (6.3.2.2)"""
    # Monitors of version 2 store the measured white, but their values are for an eye adapted to it. Version 4 asks
    # for D50 there (9.2.34).
    if profile.media_white is None or (profile.profile_class == "Display" and profile.version[0] < 4):
        return 1.0, 1.0, 1.0
    X, Y, Z = profile.media_white
    if min(X, Y, Z) <= 0:
        raise ValueError("The media white of the ICC profile isn't a color!")
    return X / D50[0], Y / D50[1], Z / D50[2]


def _make_transform(profile: ICCProfile, transform: Transform, is_from_device: bool) -> list[Conversion]:
    """Returns the steps of a transform, from colors to colors: its elements work with codes on the 0-1 scale"""
    # 10.10: a lut16Type has the L*a*b* codes of version 2 on the side of the connection space, and an Abstract profile
    # has them on both sides. Version 2 has no other 16-bit L*a*b* codes.
    has_legacy = transform.type == "lut16Type"
    has_legacy_device = has_legacy and (profile.version[0] < 4 or profile.profile_class == "Abstract")
    sides = (profile.color_space, has_legacy_device), (profile.connection_space, has_legacy)
    (input_space, is_legacy_input), (output_space, is_legacy_output) = sides if is_from_device else sides[::-1]

    steps = [_make_element(element) for element in transform.elements]
    if transform.type == "multiProcessElementsType":    # Its elements take and give the values themselves
        if output_space not in ("Lab", "XYZ"):
            steps.append(_clamp_color)
        return steps
    if input_space == "Lab":
        L_scale = AB_scale = LEGACY_LAB if is_legacy_input else 1.0
        if transform.type == "lut8Type" and not is_from_device:
            AB_scale = MIDDLE_AB
        steps.insert(0, lambda color: _encode_Lab(color, L_scale, AB_scale))
    elif input_space == "XYZ":
        steps.insert(0, lambda color: _multiply(color, XYZ_TO_CODES))
    if output_space == "Lab":
        steps.append(_decode_legacy_Lab if is_legacy_output else _decode_Lab)
    elif output_space == "XYZ":
        steps.append(lambda color: _multiply(color, CODES_TO_XYZ))
    return steps


def _encode_Lab(color: Sequence[float], L_scale: float, AB_scale: float) -> tuple[float, float, float]:
    """Returns the codes of L*a*b* values on the 0-1 scale (6.3.4.2)"""
    L, A, B = color
    return L / 100 * L_scale, (A + 128) / 255 * AB_scale, (B + 128) / 255 * AB_scale


def _decode_Lab(color: Sequence[float]) -> tuple[float, float, float]:
    """Returns the L*a*b* values of codes on the 0-1 scale, the inverse of `_encode_Lab` with the scales 1"""
    L, A, B = color
    return L * 100, A * 255 - 128, B * 255 - 128


def _decode_legacy_Lab(color: Sequence[float]) -> tuple[float, float, float]:
    """Returns the L*a*b* values of the codes of version 2 on the 0-1 scale

    10.10: the codes above FF00h stand for values above the largest ones, L* = 100 and a* = b* = 127, and are clipped."""
    if isinstance(color[0], ndarray):
        return _decode_Lab([numpy.minimum(value / LEGACY_LAB, 1.0) for value in color])
    return _decode_Lab([min(value / LEGACY_LAB, 1.0) for value in color])


def _multiply(color: Triplet, factors: Triplet) -> tuple[float, float, float]:
    """Multiplies each of 3 values by its own factor"""
    return color[0] * factors[0], color[1] * factors[1], color[2] * factors[2]


def _clamp(value: float) -> float:
    """Returns the value in range 0-1 nearest to a value"""
    return 0.0 if value <= 0 else 1.0 if value >= 1 else value


def _clamp_color(color: Sequence[float]) -> list[float]:
    """Returns each value of a color clamped to range 0-1"""
    if isinstance(color[0], ndarray):
        return [numpy.clip(value, 0, 1) for value in color]
    return [_clamp(value) for value in color]


def _make_table(values: Sequence[float]) -> ndarray:
    """Returns the values of a curve or a CLUT as an array, without copying the codes of a CLUT"""
    return numpy.frombuffer(values, numpy.uint8) if isinstance(values, bytes) else numpy.asarray(values)


def _make_element(element: Element) -> Conversion:
    """Returns the step of an element of a transform"""
    if isinstance(element, CLUT):
        return _make_CLUT(element)
    return _make_matrix(element) if isinstance(element, Matrix) else _make_curves(element)


def _make_curves(curves: Sequence[Curve]) -> Conversion:
    """Returns the step that applies a curve to each channel"""
    return _apply_each([make_curve(curve) for curve in curves])


def _apply_each(functions: Sequence[CurveFunction]) -> Conversion:
    """Returns the step that applies a function to each channel"""
    return lambda color: [function(value) for function, value in zip(functions, color)]


def _make_matrix(matrix: Matrix) -> Conversion:
    """Returns the step that multiplies a color of any number of channels by a matrix and adds the offsets"""
    rows, offsets = matrix

    def multiply(color: Sequence[float]) -> list[float]:
        # Written out, since sum() adds floats more precisely from Python 3.12 on
        results = []
        for row, total in zip(rows, offsets):
            for coefficient, value in zip(row, color):
                total += coefficient * value
            results.append(total)
        return results

    return multiply


def _make_CLUT(clut: CLUT) -> Conversion:
    """Returns the step that interpolates in a CLUT, linearly in every channel

    The specification doesn't name a method. Photoshop interpolates like this: CMYK tables give its colors to 0.1 of
    255. LittleCMS uses tetrahedra, except for L*a*b*, which can be a few units of 255 off from Photoshop."""
    values, outputs, maximum = clut.values, clut.outputs, clut.maximum
    table = _make_table(values)
    # The last grid point of each channel, and how far apart two neighbors are in `values`
    grid = []
    step = outputs
    for points in reversed(clut.grid_points):
        grid.append((points - 1, step))
        step *= points
    grid.reverse()
    channels = range(outputs)
    # The 3 last channels. A table with fewer doesn't use them.
    (last_1, step_1), (last_2, step_2), (last_3, step_3) = [(0, 0)] * (3 - len(grid)) + grid[-3:]

    def interpolate_cube(
        values: Sequence[float], offset: int, first: float, second: float, third: float) -> list[float]:
        # The 3 last channels at once, for speed: the weight of each of the 8 corners is the product of 3 fractions
        both = first * second
        only_first, only_second, neither = first - both, second - both, 1 - first - second + both
        rest = 1 - third
        weight_0, weight_1, weight_2, weight_3 = neither * rest, only_first * rest, only_second * rest, both * rest
        weight_4, weight_5, weight_6, weight_7 = neither * third, only_first * third, only_second * third, both * third
        corner_1, corner_2, corner_3 = offset + step_1, offset + step_2, offset + step_1 + step_2
        corner_4, corner_5, corner_6, corner_7 = offset + step_3, corner_1 + step_3, corner_2 + step_3, corner_3 + step_3
        return [values[offset + i] * weight_0 + values[corner_1 + i] * weight_1
                + values[corner_2 + i] * weight_2 + values[corner_3 + i] * weight_3
                + values[corner_4 + i] * weight_4 + values[corner_5 + i] * weight_5
                + values[corner_6 + i] * weight_6 + values[corner_7 + i] * weight_7 for i in channels]

    def interpolate(offset: int, cell: Sequence[tuple[float, int]]) -> Sequence[float]:
        if len(cell) == 3:
            first, second, third = cell
            return interpolate_cube(values, offset, first[0], second[0], third[0])
        if not cell:
            return values[offset:offset + outputs]
        (fraction, step), *others = cell
        low = interpolate(offset, others)
        if not fraction:
            return low
        high = interpolate(offset + step, others)
        return [i + (j - i) * fraction for i, j in zip(low, high)]

    def interpolate_arrays(offset: ndarray, cell: Sequence[tuple[ndarray, int]]) -> list[ndarray]:
        if len(cell) == 3:
            return interpolate_cube(table, offset, *[fraction for fraction, _ in cell])
        if not cell:
            return [table[offset + i].astype(float) for i in channels]
        (fraction, step), *others = cell
        low, high = interpolate_arrays(offset, others), interpolate_arrays(offset + step, others)
        return [i + (j - i) * fraction for i, j in zip(low, high)]

    def look_up_arrays(color: Sequence[ndarray]) -> list[ndarray]:
        offset, cell = 0, []
        for value, (last, step) in zip(color, grid):
            position = numpy.clip(value, 0, 1) * last
            index = numpy.minimum(position.astype(int), last - 1)
            offset = offset + index * step
            cell.append((position - index, step))
        return [value / maximum for value in interpolate_arrays(offset, cell)]

    def look_up(color: Sequence[float]) -> list[float]:
        if isinstance(color[0], ndarray):
            return look_up_arrays(color)
        offset = 0
        cell = []   # How far the color is from the corner of its cell in each channel, 0-1, and the step
        for value, (last, step) in zip(color, grid):
            position = _clamp(value) * last
            index = int(position)
            if index == last:   # The last cell ends with the last grid point
                index -= 1
            offset += index * step
            cell.append((position - index, step))
        return [value / maximum for value in interpolate(offset, cell)]

    # `look_up` written out for RGB, L*a*b* and XYZ, and for CMYK, which takes about 20% less time
    def find_cube(first: float, second: float, third: float) -> tuple[int, float, float, float]:
        first = 0.0 if first <= 0 else last_1 if first >= 1 else first * last_1
        second = 0.0 if second <= 0 else last_2 if second >= 1 else second * last_2
        third = 0.0 if third <= 0 else last_3 if third >= 1 else third * last_3
        index_1, index_2, index_3 = int(first), int(second), int(third)
        if index_1 == last_1:
            index_1 -= 1
        if index_2 == last_2:
            index_2 -= 1
        if index_3 == last_3:
            index_3 -= 1
        offset = index_1 * step_1 + index_2 * step_2 + index_3 * step_3
        return offset, first - index_1, second - index_2, third - index_3

    def look_up_3(color: Sequence[float]) -> list[float]:
        if isinstance(color[0], ndarray):
            return look_up_arrays(color)
        return [value / maximum for value in interpolate_cube(values, *find_cube(*color))]

    def look_up_4(color: Sequence[float]) -> list[float]:
        value, first, second, third = color
        if isinstance(value, ndarray):
            return look_up_arrays(color)
        offset, first, second, third = find_cube(first, second, third)
        last, step = grid[0]
        position = _clamp(value) * last
        index = int(position)
        fraction = position - index     # 0 at the last grid point, so the one after it isn't read
        offset += index * step
        low = interpolate_cube(values, offset, first, second, third)
        if not fraction:
            return [value / maximum for value in low]
        high = interpolate_cube(values, offset + step, first, second, third)
        return [(i + (j - i) * fraction) / maximum for i, j in zip(low, high)]

    return {3: look_up_3, 4: look_up_4}.get(len(grid), look_up)


def _get_parameters(curve: ParametricCurve) -> tuple[float, ...]:
    """Returns the parameters g, a, b, c, d, e, f of a parametric curve of any function type, as type 4 has them

    10.18: Y = (a * X + b) ** g + e for X >= d, and Y = c * X + f below it"""
    g, *others = curve.parameters
    match curve.function_type:
        case 0:
            return g, 1.0, 0.0, 0.0, -inf, 0.0, 0.0
        case 1 | 2:
            # Type 2 adds the same constant to both parts
            a, b, *constant = others
            e = constant[0] if constant else 0.0
            return g, a, b, 0.0, -b / a if a else -inf, e, e
        case 3:
            return g, *others, 0.0, 0.0
    return curve.parameters


def _raise(base: float, exponent: float) -> float:
    """Returns the power of a number, with 0 for the negative bases, which have no real one"""
    try:
        return base ** exponent if base > 0 else 0.0
    except OverflowError:
        return inf


def _raise_array(base: float | ndarray, exponent: float | ndarray) -> ndarray:
    """Returns the powers of an array or to an array of exponents, as `_raise` does for one number"""
    is_positive = base > 0
    return where(is_positive, where(is_positive, base, 1.0) ** exponent, 0.0)


def _make_parametric_curve(curve: ParametricCurve) -> CurveFunction:
    """Returns the function of a parametric curve"""
    g, a, b, c, d, e, f = _get_parameters(curve)

    def apply(value: float) -> float:
        if isinstance(value, ndarray):
            value = numpy.clip(value, 0, 1)
            return numpy.clip(where(value >= d, _raise_array(a * value + b, g) + e, c * value + f), 0, 1)
        value = _clamp(value)
        return _clamp(_raise(a * value + b, g) + e if value >= d else c * value + f)

    return apply


def _invert_parametric_curve(curve: ParametricCurve) -> CurveFunction | None:
    """Returns the inverse of a parametric curve, or None if it isn't one that only rises"""
    g, a, b, c, d, e, f = _get_parameters(curve)
    if g <= 0 or a <= 0 or c < 0:
        return None
    lowest = make_curve(curve)(0.0)
    # The value where the power starts. The two parts can be a little apart there, or overlap.
    limit = _raise(a * d + b, g) + e if d > 0 else -inf

    def invert(value: float) -> float:
        if isinstance(value, ndarray):
            upper = numpy.clip((_raise_array(value - e, 1 / g) - b) / a, 0, 1)
            lower = numpy.minimum(numpy.clip((value - f) / c, 0, 1) if c else 1.0, d)
            return where(value <= lowest, 0.0, where(value >= limit, upper, lower))
        if value <= lowest:
            return 0.0
        if value >= limit:
            return _clamp((_raise(value - e, 1 / g) - b) / a)
        return min(_clamp((value - f) / c) if c else 1.0, d)

    return invert


def _make_segmented_curve(curve: SegmentedCurve) -> CurveFunction:
    """Returns the function of a segmented curve (10.16.2.2)"""
    break_points, segments = curve
    functions: list[CurveFunction] = []
    for index, segment in enumerate(segments):
        if isinstance(segment, FormulaSegment):
            functions.append(_make_formula(segment))
        else:
            start, end = break_points[index - 1:index + 1]
            # The sample at the start isn't stored: it's what the segment before gives there
            functions.append(_make_sampled_segment(segment, start, end, functions[-1](start)))

    def apply(value: float) -> float:
        if isinstance(value, ndarray):
            results, index = numpy.empty(len(value)), numpy.searchsorted(break_points, value)
            for i, function in enumerate(functions):
                results[index == i] = function(value[index == i])
            return results
        return functions[bisect_left(break_points, value)](value)

    return apply


def _make_formula(segment: FormulaSegment) -> CurveFunction:
    """Returns the function of a formula segment"""
    if segment.function_type == 0:      # Y = (a * X + b) ** g + c
        g, a, b, c = segment.parameters
        # Any base has the power 1, so the negative ones stay
        if g == 1:
            return lambda value: a * value + b + c
        return lambda value: (_raise_array if isinstance(value, ndarray) else _raise)(a * value + b, g) + c

    if segment.function_type == 1:      # Y = a * log10(b * X ** g + c) + d
        g, a, b, c, d = segment.parameters

        def apply_logarithm(value: float) -> float:
            if isinstance(value, ndarray):
                base = b * _raise_array(value, g) + c
                return where(base > 0, a * numpy.log10(where(base > 0, base, 1.0)) + d, d)
            base = b * _raise(value, g) + c
            return a * log10(base) + d if base > 0 else d

        return apply_logarithm

    a, b, c, d, e = segment.parameters  # Y = a * b ** (c * X + d) + e
    return lambda value: a * (_raise_array if isinstance(value, ndarray) else _raise)(b, c * value + d) + e


def _make_sampled_segment(segment: SampledSegment, start: float, end: float, first: float) -> CurveFunction:
    """Returns the function of a sampled segment, for inputs above `start` and up to `end`"""
    values = (first, *segment.values)
    last = len(segment.values)
    table = numpy.array(values)

    def interpolate(value: float) -> float:
        position = (value - start) / (end - start) * last
        if isinstance(value, ndarray):
            index = numpy.minimum(position.astype(int), last - 1)
            return table[index] + (table[index + 1] - table[index]) * (position - index)
        index = min(int(position), last - 1)
        return values[index] + (values[index + 1] - values[index]) * (position - index)

    return interpolate
