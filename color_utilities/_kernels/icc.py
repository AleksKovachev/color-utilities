"""The math of the conversions with ICC profiles, with no checks and no formatting

The functions `make_...` prepare a conversion for one profile and one rendering intent, and return a function that \
    converts single colors. Preparing takes much longer than a conversion, so it's done once per profile.

The colors of a device are on the 0-1 scale, whatever its color space, except L*a*b* and XYZ, which have their usual \
    values. Between two profiles, colors are X, Y, Z with Y = 1 at the white, relative to the ICC D50 white. The names \
    (transform, CLUT, connection space, ...) are those of the specification.

Specification: https://www.color.org/specification/ICC.1-2022-05.pdf. The sections in the comments are its sections.
"""
# pylint: disable=invalid-name
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from itertools import accumulate
from math import inf, log10
from typing import Final

from numpy.linalg import pinv

from .._internal.icc_profiles import (CLUT, Curve, Element, FormulaSegment, ICCProfile, Matrix, NamedColor,
                                      ParametricCurve, SampledCurve, SampledSegment, SegmentedCurve, Transform)
from .._internal.numeric import apply_matrix
from ..data.illuminants import ILLUMINANTS
from ..options import ICCRenderingIntent, Illuminant, Observer
from ..types import Triplet
from .cie import Lab_to_XYZ, XYZ_to_Lab

# A prepared conversion of a color with any number of channels
Conversion = Callable[[Sequence[float]], Sequence[float]]
CurveFunction = Callable[[float], float]

D50: Final[tuple[float, float, float]] = ILLUMINANTS[Observer.DEG_2][Illuminant.ICC_D50]

# 10.10: the 16-bit L*a*b* codes of a lut16Type are those of version 2, where FF00h stands for L* = 100, not FFFFh
LEGACY_LAB: Final[float] = 0xFF00 / 0xFFFF
# 6.3.4.2: the 16-bit code 8000h stands for 1 in X, Y and Z
XYZ_TO_CODES: Final[tuple[float, float, float]] = (0x8000 / 0xFFFF,) * 3
CODES_TO_XYZ: Final[tuple[float, float, float]] = (0xFFFF / 0x8000,) * 3
# How many samples replace a curve whose formula has no simple inverse
INVERSE_SAMPLES: Final[int] = 4096


def make_conversion(source: ICCProfile, target: ICCProfile, intent: ICCRenderingIntent) -> Conversion:
    """### Returns the conversion from the device of a profile to the device of another one

    ### Args:
        `source` (ICCProfile): The profile of the colors
        `target` (ICCProfile): The profile to convert them to
        `intent` (ICCRenderingIntent): What happens to the colors the target can't show, see `ICCRenderingIntent`

    ### Raises:
        ValueError: If a profile has no data for its side of the conversion
    """
    to_XYZ, from_XYZ = make_device_to_XYZ(source, intent), make_XYZ_to_device(target, intent)
    return lambda color: from_XYZ(to_XYZ(color))


def make_device_to_XYZ(profile: ICCProfile, intent: ICCRenderingIntent) -> Conversion:
    """### Returns the conversion from the device of a profile to XYZ

    The XYZ values are relative to the white of the medium, which gives D50, except for `ABSOLUTE_COLORIMETRIC`, \
        where that white gives its own color.

    ### Raises:
        ValueError: If the profile has no data for this direction
    """
    transform = _get_transform(profile, ("D2B", "A2B"), intent)
    if transform is not None:
        steps = _make_transform(profile, transform, True)
        if profile.connection_space == "Lab":
            steps.append(lambda color: Lab_to_XYZ(color, D50))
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
    return _chain(steps)


def make_XYZ_to_device(profile: ICCProfile, intent: ICCRenderingIntent) -> Conversion:
    """### Returns the conversion from XYZ to the device of a profile, the inverse of `make_device_to_XYZ`

    ### Raises:
        ValueError: If the profile has no data for this direction
    """
    steps: list[Conversion] = []
    transform = _get_transform(profile, ("B2D", "B2A"), intent)
    is_absolute = transform is not None and profile.transforms.get("B2D3") is transform
    if intent is ICCRenderingIntent.ABSOLUTE_COLORIMETRIC and not is_absolute:
        X, Y, Z = _get_white_factors(profile)
        factors = (1 / X, 1 / Y, 1 / Z)
        steps.append(lambda color: _multiply(color, factors))
    if transform is not None:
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
    return _chain(steps)


def make_device_link(profile: ICCProfile) -> Conversion:
    """### Returns the conversion of a DeviceLink profile, from its first device straight to the second one

    ### Raises:
        ValueError: If the profile has no data for it
    """
    return _chain(_make_transform(profile, _get_link_transform(profile), True))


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
    return _chain(steps)


def get_named_color_XYZ(profile: ICCProfile, color: NamedColor, intent: ICCRenderingIntent) -> tuple[float, float, float]:
    """### Returns the XYZ values of a color of a NamedColor profile, relative to the same white as those of \
        `make_device_to_XYZ`
    """
    values = tuple(code / 0xFFFF for code in color.connection_codes)
    if profile.connection_space == "Lab":
        XYZ = Lab_to_XYZ(_decode_Lab(values, 1 / LEGACY_LAB), D50)
    else:
        XYZ = _multiply(values, CODES_TO_XYZ)
    if intent is ICCRenderingIntent.ABSOLUTE_COLORIMETRIC:
        return _multiply(XYZ, _get_white_factors(profile))
    return XYZ


def make_curve(curve: Curve) -> CurveFunction:
    """### Returns the function of a curve. Inputs outside 0-1 count as 0 or 1, except in a `SegmentedCurve`."""
    if isinstance(curve, SegmentedCurve):
        return _make_segmented_curve(curve)
    if isinstance(curve, ParametricCurve):
        return _make_parametric_curve(curve)

    values, maximum = curve
    last = len(values) - 1

    def interpolate(value: float) -> float:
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

    def find(value: float) -> float:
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

    steps = [_make_element(element, input_space) for element in transform.elements]
    if transform.type == "multiProcessElementsType":    # Its elements take and give the values themselves
        if output_space not in ("Lab", "XYZ"):
            steps.append(lambda color: [_clamp(value) for value in color])
        return steps
    if input_space == "Lab":
        scale = LEGACY_LAB if is_legacy_input else 1.0
        steps.insert(0, lambda color: _encode_Lab(color, scale))
    elif input_space == "XYZ":
        steps.insert(0, lambda color: _multiply(color, XYZ_TO_CODES))
    if output_space == "Lab":
        inverse_scale = 1 / LEGACY_LAB if is_legacy_output else 1.0
        steps.append(lambda color: _decode_Lab(color, inverse_scale))
    elif output_space == "XYZ":
        steps.append(lambda color: _multiply(color, CODES_TO_XYZ))
    return steps


def _encode_Lab(color: Sequence[float], scale: float) -> tuple[float, float, float]:
    """Returns the codes of L*a*b* values on the 0-1 scale (6.3.4.2)"""
    L, A, B = color
    return L / 100 * scale, (A + 128) / 255 * scale, (B + 128) / 255 * scale


def _decode_Lab(color: Sequence[float], scale: float) -> tuple[float, float, float]:
    """Returns the L*a*b* values of codes on the 0-1 scale, the inverse of `_encode_Lab`"""
    L, A, B = color
    return L * scale * 100, A * scale * 255 - 128, B * scale * 255 - 128


def _multiply(color: Triplet, factors: Triplet) -> tuple[float, float, float]:
    """Multiplies each of 3 values by its own factor"""
    return color[0] * factors[0], color[1] * factors[1], color[2] * factors[2]


def _clamp(value: float) -> float:
    """Returns the value in range 0-1 nearest to a value"""
    return 0.0 if value <= 0 else 1.0 if value >= 1 else value


def _chain(steps: Sequence[Conversion]) -> Conversion:
    """Returns the conversion that applies steps one after the other"""
    steps = tuple(steps)

    def convert(color: Sequence[float]) -> tuple[float, ...]:
        for step in steps:
            color = step(color)
        return tuple(color)

    return convert


def _make_element(element: Element, space: str) -> Conversion:
    """Returns the step of an element of a transform, whose inputs are colors of a color space"""
    if isinstance(element, CLUT):
        # Tetrahedra interpolate the diagonal of a cell only from its two ends. In RGB the diagonal is gray, but in
        # L*a*b* gray is an axis, and LittleCMS found the linear interpolation to be better there (cmsio1.c,
        # _cmsReadOutputLUT): https://github.com/mm2/Little-CMS/blob/master/src/cmsio1.c
        return _make_CLUT(element, space == "Lab")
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


def _make_CLUT(clut: CLUT, is_linear: bool) -> Conversion:
    """Returns the step that interpolates in a CLUT

    With 3 inputs it's linear in all of them, or tetrahedral. With more, the first ones are linear and the last 3 \
        tetrahedral, and fewer are linear."""
    values, outputs, maximum = clut.values, clut.outputs, clut.maximum
    # The last grid point of each channel, and how far apart two neighbors are in `values`
    grid = []
    step = outputs
    for points in reversed(clut.grid_points):
        grid.append((points - 1, step))
        step *= points
    grid.reverse()
    channels = range(outputs)

    def interpolate_tetrahedron(offset: int, cell: Sequence[tuple[float, int]]) -> list[float]:
        # From the corner of the cell to the opposite one, along the channels with the largest fractions first. The
        # weights of the 4 corners on the way add up to 1.
        (first, step_1), (second, step_2), (third, step_3) = sorted(cell, reverse=True)
        corner_1 = offset + step_1
        corner_2 = corner_1 + step_2
        corner_3 = corner_2 + step_3
        weight_0, weight_1, weight_2 = 1 - first, first - second, second - third
        return [values[offset + i] * weight_0 + values[corner_1 + i] * weight_1
                + values[corner_2 + i] * weight_2 + values[corner_3 + i] * third for i in channels]

    def interpolate_cube(offset: int, cell: Sequence[tuple[float, int]]) -> list[float]:
        # Linear in all 3 channels: the weight of each of the 8 corners is the product of 3 fractions
        (first, step_1), (second, step_2), (third, step_3) = cell
        both = first * second
        only_first, only_second, neither = first - both, second - both, 1 - first - second + both
        rest = 1 - third
        weight_0, weight_1, weight_2, weight_3 = neither * rest, only_first * rest, only_second * rest, both * rest
        weight_4, weight_5, weight_6, weight_7 = neither * third, only_first * third, only_second * third, both * third
        corner_1, corner_2, corner_3 = offset + step_1, offset + step_2, offset + step_1 + step_2
        corner_4, corner_5, corner_6, corner_7 = (i + step_3 for i in (offset, corner_1, corner_2, corner_3))
        return [values[offset + i] * weight_0 + values[corner_1 + i] * weight_1
                + values[corner_2 + i] * weight_2 + values[corner_3 + i] * weight_3
                + values[corner_4 + i] * weight_4 + values[corner_5 + i] * weight_5
                + values[corner_6 + i] * weight_6 + values[corner_7 + i] * weight_7 for i in channels]

    def interpolate(offset: int, cell: Sequence[tuple[float, int]]) -> Sequence[float]:
        if len(cell) == 3:
            return interpolate_cube(offset, cell) if is_linear else interpolate_tetrahedron(offset, cell)
        if not cell:
            return values[offset:offset + outputs]
        (fraction, step), *others = cell
        low = interpolate(offset, others)
        if not fraction:
            return low
        high = interpolate(offset + step, others)
        return [i + (j - i) * fraction for i, j in zip(low, high)]

    def look_up(color: Sequence[float]) -> list[float]:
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

    return look_up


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


def _make_parametric_curve(curve: ParametricCurve) -> CurveFunction:
    """Returns the function of a parametric curve"""
    g, a, b, c, d, e, f = _get_parameters(curve)

    def apply(value: float) -> float:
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
    return lambda value: functions[bisect_left(break_points, value)](value)


def _make_formula(segment: FormulaSegment) -> CurveFunction:
    """Returns the function of a formula segment"""
    if segment.function_type == 0:      # Y = (a * X + b) ** g + c
        g, a, b, c = segment.parameters
        # Any base has the power 1, so the negative ones stay
        return (lambda value: a * value + b + c) if g == 1 else lambda value: _raise(a * value + b, g) + c

    if segment.function_type == 1:      # Y = a * log10(b * X ** g + c) + d
        g, a, b, c, d = segment.parameters

        def apply_logarithm(value: float) -> float:
            base = b * _raise(value, g) + c
            return a * log10(base) + d if base > 0 else d

        return apply_logarithm

    a, b, c, d, e = segment.parameters  # Y = a * b ** (c * X + d) + e
    return lambda value: a * _raise(b, c * value + d) + e


def _make_sampled_segment(segment: SampledSegment, start: float, end: float, first: float) -> CurveFunction:
    """Returns the function of a sampled segment, for inputs above `start` and up to `end`"""
    values = (first, *segment.values)
    last = len(segment.values)

    def interpolate(value: float) -> float:
        position = (value - start) / (end - start) * last
        index = min(int(position), last - 1)
        return values[index] + (values[index + 1] - values[index]) * (position - index)

    return interpolate
