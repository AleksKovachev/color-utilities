"""The helpers that format the results of the public functions"""
# A list inside tuple() takes less time than a generator for 3 values
# pylint: disable=invalid-name, consider-using-generator
from collections.abc import Sequence
from math import degrees
from typing import Final

import numpy
from numpy import ndarray

from . import inputs, numeric
from .arrays import ArrayValueError
from ..options import Gamut, HueOut, LStarOut, RGBOut, ScaleOut
from ..types import HexOrTuple, HueTriplet, Triplet, TupleTriplet

# The 16 hex digits as character codes, the form in which numpy stores strings
_HEX_CHARACTERS: Final[ndarray] = numpy.array([ord(digit) for digit in "0123456789abcdef"], numpy.uint32)


def format_Hex(codes: tuple[int, ...], depth: int = 8, pound: bool = True) -> str:
    """### Writes R, G, B code values as a hex color

    ### Args:
        `codes` (tuple[int, ...]): Red, Green, Blue as ints in range 0-255
        `depth` (int): The bit depth of the code values (range 0-(2^depth - 1)), already checked. \
            Defaults to 8-bit (range 0-255)
        `pound` (bool): Whether to return the result with a pound sign prefix "#c0ffed" instead of just "dec1de"

    ### Returns:
        str: Hex string in either `add1c7` | `#effec7` form
    """
    max_value = (2 ** depth) - 1   # The largest code value per channel for the given bit depth
    # The hex digits per channel: as many as the largest code value has
    digits = len(f"{max_value:x}")
    hexed = ''.join(f"{i:0{digits}x}" for i in codes)

    pound_sign = "#" if pound else ""
    return f"{pound_sign}{hexed}"


def format_Hex_array(codes: Sequence[ndarray], depth: int = 8, pound: bool = True) -> ndarray:
    """### Writes the R, G, B code values of many colors, and their alphas if they have them, one \
        int64 array for each value, as an array of hex colors, as `format_Hex` does"""
    digits = len(f"{(2 ** depth) - 1:x}")
    start = 1 if pound else 0
    characters = numpy.full((len(codes[0]), start + len(codes) * digits), ord("#"), numpy.uint32)
    # A hex digit holds 4 bits
    shifts = 4 * numpy.arange(digits - 1, -1, -1)
    for channel in codes:
        characters[:, start:start + digits] = _HEX_CHARACTERS[(channel[:, None] >> shifts) & 15]
        start += digits
    return characters.view(f"U{characters.shape[1]}")[:, 0]


def return_RGB(
    RGB: Triplet, output: RGBOut, depth: int = 8, clamp: bool = True, normalized_input: bool = False) -> HexOrTuple:
    """### Returns R, G, B values in the output format `output` asks for

    ### Args:
        `RGB` (Triplet): The input color, or one array for each of R, G and B, which gives one array
        `output` (RGBOut): The output format, see `RGBOut`
        `depth` (int): The bit depth of the input and the output RGB values, with ints in \
            range 0-(2^depth - 1). Defaults to 8-bit (range 0-255)
        `clamp` (bool, optional): Clamps the values in valid range. Ex. -1 to 0, 262 to 255 for range 0-255. Defaults to True.
        `normalized_input` (bool): Whether the R, G, B values are in range 0-1 or the default range 0-255

    ### Raises:
        ValueError: If `output` is hex/hexp and a value is outside the depth's range (only possible without `clamp`)

    ### Returns:
        HexOrTuple: A hex string, or a tuple (R, G, B): ints for `ROUND`, Python floats for the others
    """
    depth = inputs.check_depth(depth)

    max_value = (2 ** depth) - 1   # The largest code value per channel for the given bit depth
    R, G, B = RGB
    if isinstance(R, ndarray):
        return _return_RGB_array(RGB, output, depth, clamp, normalized_input)
    # Int code values stay ints, since floats hold every int only up to 53 bits. The other values become
    # Python floats, numpy floats (from the matrix functions) included
    if normalized_input or not (isinstance(R, int) and isinstance(G, int) and isinstance(B, int)):
        R, G, B = float(R), float(G), float(B)

    # Clamp the values to a valid range.
    if clamp:
        top = 1.0 if normalized_input else max_value
        R, G, B = max(min(R, top), 0.0), max(min(G, top), 0.0), max(min(B, top), 0.0)

    # Return desired output type based on input
    match output:
        case RGBOut.HEX | RGBOut.HEXP:
            # Hex digits hold whole numbers, so normalized and DIRECT (float 0-255) values are rounded
            scale = max_value if normalized_input else 1
            R, G, B = numeric.round_half_up(R * scale), numeric.round_half_up(G * scale), numeric.round_half_up(B * scale)
            # Hex digits can't hold values outside the depth's range
            if not (0 <= R <= max_value and 0 <= G <= max_value and 0 <= B <= max_value):
                raise ValueError(f"{R, G, B} is outside the {depth}-bit range 0-{max_value} and can't be written as hex!")

            # Return new color in hex color format
            pound_sign = output == RGBOut.HEXP
            return format_Hex((R, G, B), depth=depth, pound=pound_sign)
        case RGBOut.ROUND:
            scale = max_value if normalized_input else 1
            return numeric.round_half_up(R * scale), numeric.round_half_up(G * scale), numeric.round_half_up(B * scale)
        case RGBOut.NORMALIZED:
            return (R, G, B) if normalized_input else (R / max_value, G / max_value, B / max_value)
        case RGBOut.DIRECT:
            return (R * max_value, G * max_value, B * max_value) if normalized_input else (float(R), float(G), float(B))
        case _:
            raise TypeError("Wrong output type!")


def _return_RGB_array(
    RGB: Sequence[ndarray], output: RGBOut, depth: int, clamp: bool, normalized_input: bool) -> ndarray:
    """Returns the R, G, B of many colors as one array with a color in each row, for `return_RGB`, or with their \
        alphas for `return_RGBA`. `ROUND` gives the smallest type of unsigned ints that holds the depth."""
    inputs.check_array_depth(depth)
    max_value = (2 ** depth) - 1
    if clamp:
        RGB = [numpy.clip(i, 0, 1 if normalized_input else max_value) for i in RGB]

    match output:
        case RGBOut.HEX | RGBOut.HEXP | RGBOut.ROUND:
            scale = max_value if normalized_input else 1
            codes = [i if i.dtype.kind == "i" else numeric.round_half_up_array(i * scale) for i in RGB]
            # Neither hex digits nor the unsigned ints can hold values outside the depth's range
            is_outside = numpy.any([(i < 0) | (i > max_value) for i in codes], axis=0)
            if is_outside.any():
                index = int(is_outside.argmax())
                raise ArrayValueError(
                    f"{tuple(int(i[index]) for i in codes)} is outside the {depth}-bit range 0-{max_value}, so "
                    f"an array can't hold it as {output.name}. Use the NORMALIZED or DIRECT output.", index)
            if output != RGBOut.ROUND:
                return format_Hex_array(codes, depth=depth, pound=output == RGBOut.HEXP)
            return numpy.stack(codes, axis=-1).astype(numpy.min_scalar_type(max_value))
        case RGBOut.NORMALIZED:
            return numpy.stack(RGB if normalized_input else [i / max_value for i in RGB], axis=-1)
        case RGBOut.DIRECT:
            return numpy.stack([i * max_value for i in RGB] if normalized_input else RGB, axis=-1).astype(numpy.float64)
        case _:
            raise TypeError("Wrong output type!")


def apply_gamut(RGB: Triplet, gamut: Gamut, output: RGBOut, depth: int = 8) -> TupleTriplet:
    """### Applies a `Gamut` member to normalized R, G, B values before `return_RGB` (with `clamp=False`)

    ### Args:
        `RGB` (Triplet): R, G, B on the 0-1 scale, possibly outside it, or one array for each of them
        `gamut` (Gamut): `CLIP` clips each value to 0-1, `KEEP` keeps them. `MAP` clips like \
            `CLIP`, for values `map_gamut` has mapped.
        `output` (RGBOut): The output format the values go to
        `depth` (int): The bit depth of the output. Defaults to 8-bit (range 0-255).

    With `KEEP` and a `HEX`, `HEXP` or `ROUND` output, a value that rounds to a code inside the \
        range is clipped instead of raising: a D65 white comes out of the sRGB matrix with \
        G = 1.0000097, which is 255.0025 at 8 bits and rounds to 255.

    ### Raises:
        TypeError: If `gamut` isn't a Gamut member
        ValueError: With `KEEP`, if `output` is `HEX`, `HEXP` or `ROUND` and a value rounds to a \
            code outside 0-(2^depth - 1)

    ### Returns:
        TupleTriplet: R, G, B as Python floats
    """
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if isinstance(RGB[0], ndarray):
        return _apply_gamut_arrays(RGB, gamut, output, depth)
    RGB = tuple(float(i) for i in RGB)
    # MAP: map_gamut has already mapped the values, so this only removes float noise at 0 and 1
    if gamut in (Gamut.CLIP, Gamut.MAP):
        return tuple(min(max(i, 0.0), 1.0) for i in RGB)
    if output in (RGBOut.HEX, RGBOut.HEXP, RGBOut.ROUND):
        max_value = (2 ** inputs.check_depth(depth)) - 1
        # Halves round up, so -0.5 rounds to 0 and max_value + 0.5 to max_value + 1
        if not all(-0.5 <= i * max_value < max_value + 0.5 for i in RGB):
            raise ValueError(f"{RGB} is outside the RGB range 0-1, so it can't be given as {output.name}. "
                             "Use Gamut.CLIP, or the NORMALIZED or DIRECT output.")
        return tuple(min(max(i, 0.0), 1.0) for i in RGB)
    return RGB


def _apply_gamut_arrays(RGB: tuple[ndarray, ...], gamut: Gamut, output: RGBOut, depth: int) -> tuple[ndarray, ...]:
    """Returns one array for each of R, G and B of many colors, for `apply_gamut`"""
    if gamut in (Gamut.CLIP, Gamut.MAP):
        return numeric.clip_RGB(RGB)
    if output in (RGBOut.HEX, RGBOut.HEXP, RGBOut.ROUND):
        max_value = (2 ** inputs.check_depth(depth)) - 1
        # The same limits as for a single color
        is_outside = numpy.any([(i * max_value < -0.5) | (i * max_value >= max_value + 0.5) for i in RGB], axis=0)
        if is_outside.any():
            index = int(is_outside.argmax())
            raise ArrayValueError(
                f"{tuple(float(i[index]) for i in RGB)} is outside the RGB range 0-1, so it can't be given as "
                f"{output.name}. Use Gamut.CLIP, or the NORMALIZED or DIRECT output.", index)
        return numeric.clip_RGB(RGB)
    return RGB


def return_RGBA(RGBA: tuple | list, output: RGBOut, depth: int = 8) -> HexOrTuple:
    """### Returns R, G, B and the alpha in the output format `output` asks for, the alpha in the \
        same form as each of R, G and B

    ### Args:
        `RGBA` (tuple | list): R, G, B and the alpha in range 0-1, or one array for each of them, \
            which gives one array. Values outside the range are clamped.
        `output` (RGBOut): The output format, see `RGBOut`. `HEX` and `HEXP` add the alpha's hex \
            digits at the end, "ff800080". The others give a tuple of 4 values, the alpha in \
            range 0-255 for `ROUND` and `DIRECT` and 0-1 for `NORMALIZED`.
        `depth` (int): The bit depth of the output. Defaults to 8-bit (range 0-255)

    ### Raises:
        TypeError: If `output` is not an RGBOut member

    ### Returns:
        HexOrTuple: A hex string, or a tuple (R, G, B, A): ints for `ROUND`, Python floats for the others
    """
    depth = inputs.check_depth(depth)
    if isinstance(RGBA[0], ndarray):
        return _return_RGB_array(numpy.broadcast_arrays(*RGBA), output, depth, clamp=True, normalized_input=True)
    max_value = (2 ** depth) - 1
    color = return_RGB(RGBA[:3], output, depth=depth, normalized_input=True)
    alpha = max(min(float(RGBA[3]), 1.0), 0.0)

    match output:
        case RGBOut.HEX | RGBOut.HEXP:
            # As many digits as one of R, G and B has at this depth
            digits = len(f"{max_value:x}")
            return f"{color}{numeric.round_half_up(alpha * max_value):0{digits}x}"
        case RGBOut.ROUND:
            return (*color, numeric.round_half_up(alpha * max_value))
        case RGBOut.NORMALIZED:
            return (*color, alpha)
        case RGBOut.DIRECT:
            return (*color, alpha * max_value)
        case _:
            raise TypeError("Wrong output type!")


def return_HSW(HSW: tuple | list, output: HueOut, normalized_input: bool = False) -> HueTriplet:
    """### Returns H, S, W values in the output format `output` asks for

    ### Args:
        `HSW` (tuple | list): Hue, Saturation, Wildcard (Either Value, Lightness or Intensity), \
            or one array for each of them, which gives one array
        `output` (HueOut): The output format, see `HueOut`
        `normalized_input` (bool): Whether the H, S, W values are in range 0-1 or the default range 0-100

    ### Returns:
        tuple[H, S, W]: ints for `ROUND` (and the hue of `HALF_NORMALIZED`), Python floats for the rest

    ### References:
        - CSS Color 4, 4.3: https://www.w3.org/TR/css-color-4/#hue-syntax
    """
    if isinstance(HSW[0], ndarray):
        return _return_HSW_array(HSW, output, normalized_input)
    H, S, W = (float(i) for i in HSW)
    if not normalized_input:
        H, S, W = H / 360, S / 100, W / 100
    # The hue wraps to [0, 360) in every output: 359.6 rounds to 360, which is 0 (red), not 359. CSS Color 4, 4.3.
    H = numeric.wrap_hue(H, 1)
    # Float noise can put S or W a hair above 1
    S, W = min(S, 1.0), min(W, 1.0)
    match output:
        case HueOut.ROUND:
            return numeric.round_half_up(H * 360) % 360, numeric.round_half_up(S * 100), numeric.round_half_up(W * 100)
        case HueOut.NORMALIZED:
            return H, S, W
        case HueOut.HALF_NORMALIZED:
            return numeric.round_half_up(H * 360) % 360, S, W
        case HueOut.DIRECT:
            return H * 360, S * 100, W * 100
        case _:
            raise TypeError("Wrong output type!")


def _return_HSW_array(HSW: Sequence[ndarray], output: HueOut, normalized_input: bool) -> ndarray:
    """Returns the H, S, W of many colors as one array with a color in each row, for `return_HSW`: int64 \
        for `ROUND` and float64 for the others, where the hue of `HALF_NORMALIZED` is a whole number"""
    H, S, W = HSW if normalized_input else (HSW[0] / 360, HSW[1] / 100, HSW[2] / 100)
    H = numeric.wrap_hue_array(H, 1)
    # Float noise can put S or W a hair above 1
    S, W = numpy.minimum(S, 1.0), numpy.minimum(W, 1.0)
    match output:
        case HueOut.ROUND:
            values = (numeric.round_half_up_array(H * 360) % 360, numeric.round_half_up_array(S * 100),
                      numeric.round_half_up_array(W * 100))
        case HueOut.NORMALIZED:
            values = H, S, W
        case HueOut.HALF_NORMALIZED:
            values = numeric.round_half_up_array(H * 360) % 360, S, W
        case HueOut.DIRECT:
            values = H * 360, S * 100, W * 100
        case _:
            raise TypeError("Wrong output type!")
    return numpy.stack(values, axis=-1)


def return_HCL(HCL: Triplet, output: HueOut) -> TupleTriplet:
    """### Returns HCL values in the output format `output` asks for

    ### Args:
        `HCL` (Triplet): H in radians, and C and L on the scale they're returned in: only `ROUND` \
            changes them. One array for each of them gives the same form.
        `output` (HueOut): The output format of H, see `HueOut`

    ### Raises:
        TypeError: If `output` isn't a HueOut member

    ### Returns:
        TupleTriplet: H, C, L: ints for `ROUND`, Python floats for the others
    """
    H, C, L = HCL
    # 0-360 degrees like the other hue outputs: red 0, yellow 60, green 120, cyan 180, blue 240,
    # magenta 300 (the paper's figure 3-d). A tiny negative angle gives 360.0, which is 0.
    is_array = isinstance(H, ndarray)
    H = numeric.wrap_hue_array(numpy.degrees(H)) if is_array else float(numeric.wrap_hue(degrees(H)))

    match output:
        case HueOut.ROUND:
            if is_array:
                H, C, L = (numeric.round_half_up_array(i) for i in (H, C, L))
                return H % 360, C, L
            return numeric.round_half_up(H) % 360, numeric.round_half_up(C), numeric.round_half_up(L)
        case HueOut.NORMALIZED:
            return H/360, C, L
        case HueOut.HALF_NORMALIZED | HueOut.DIRECT:
            return H, C, L
        case _:
            raise TypeError("Wrong output type!")


def return_YCbCr(YCbCr: Triplet, output: ScaleOut, depth: int = 8, legal: bool = True) -> TupleTriplet:
    """### Returns Y'CbCr signals in the output format `output` asks for

    ### Args:
        `YCbCr` (Triplet): E'Y in range 0-1 and E'CB, E'CR in range -0.5 to 0.5. One array for each \
            of them gives the same form.
        `output` (ScaleOut): `NORMALIZED` returns the signals, `DIRECT` the code values as floats, \
            not clipped, and `ROUND` the int code values
        `depth` (int, optional): The bit depth of the code values, already checked. Defaults to 8.
        `legal` (bool, optional): Legal (narrow) range codes or full range codes. Defaults to True.

    ### Raises:
        TypeError: If `output` isn't a ScaleOut member

    ### Returns:
        TupleTriplet: Y', Cb, Cr

    ### References:
        - ITU-T H.273, 8.3 (both ranges, any bit depth): https://www.itu.int/rec/T-REC-H.273
    """
    if not isinstance(output, ScaleOut):
        raise TypeError("Wrong output type!")
    Y, Cb, Cr = YCbCr
    if output == ScaleOut.NORMALIZED:
        return Y, Cb, Cr

    # Quantization (ITU-T H.273, 8.3, eq. 30 to 32 and 36 to 38):
    # * Legal (narrow) range: D = (219 E'Y + 16) * 2^(n - 8) and D = (224 E'C + 128) * 2^(n - 8), as
    #   in BT.601-7 2.5.3 and BT.709-6 item 3.4
    # * Full range: D = (2^n - 1) E'Y and D = (2^n - 1) E'C + 2^(n - 1). With the BT.601 weights at
    #   8 bits, this is JPEG's Y'CbCr (ITU-T T.871, 7)
    max_value = (2 ** depth) - 1
    if legal:
        scale = 2 ** (depth - 8)
        Y, Cb, Cr = (219 * Y + 16) * scale, (224 * Cb + 128) * scale, (224 * Cr + 128) * scale
    else:
        mid = 2 ** (depth - 1)
        Y, Cb, Cr = max_value * Y, max_value * Cb + mid, max_value * Cr + mid
    if output == ScaleOut.DIRECT:
        return Y, Cb, Cr

    # The standards round halves up, Round(x) = Floor(x + 0.5) (H.273 eq. 8, T.871 7, BT.601-7 2.5.3),
    # unlike Python's round(), and clip to the code range (H.273 Clip1, T.871 7): at 8 bits the full range
    # Cb and Cr reach 255.5. round_half_up also rounds up an exact half that float noise put a hair below .5.
    if isinstance(Y, ndarray):
        return tuple(numpy.clip(numeric.round_half_up_array(i), 0, max_value) for i in (Y, Cb, Cr))
    return tuple(min(max(numeric.round_half_up(i), 0), max_value) for i in (Y, Cb, Cr))


def return_LStar(values: Triplet, output: LStarOut, has_hue: bool = False) -> TupleTriplet:
    """### Returns L*a*b*, L*u*v*, LCh(ab) or LCh(uv) values in the output format `output` asks for

    ### Args:
        `values` (Triplet): The 3 values, L* on the 0-100 scale, or one array for each of them, which gives one array
        `output` (LStarOut): The output format, see `LStarOut`
        `has_hue` (bool, optional): Whether the third value is a hue in degrees, which `ROUND` \
            gives in range 0-359. Defaults to False.

    ### Raises:
        TypeError: If `output` isn't an LStarOut member

    ### Returns:
        TupleTriplet: The 3 values: ints for `ROUND`, Python floats for `DIRECT`
    """
    if not isinstance(output, LStarOut):
        raise TypeError("Wrong output type!")
    # These spaces have no normalized form, so the values are never scaled
    if isinstance(values[0], ndarray):
        if output == LStarOut.DIRECT:
            return numpy.stack(values, axis=-1).astype(numpy.float64)
        first, second, third = (numeric.round_half_up_array(i) for i in values)
        return numpy.stack((first, second, third % 360 if has_hue else third), axis=-1)
    if output == LStarOut.DIRECT:
        return tuple([float(i) for i in values])
    first, second, third = (numeric.round_half_up(float(i)) for i in values)
    # 359.6 rounds to 360, which is 0
    return first, second, numeric.wrap_hue(third) if has_hue else third


def return_ICC_color(
    values: Sequence[float], space: str, output: RGBOut | ScaleOut | LStarOut | None, depth: int = 8) -> HexOrTuple:
    """### Returns a color of any color space that an ICC profile can have, in the output format `output` asks for

    ### Args:
        `values` (Sequence[float]): The values as the kernels give them
        `space` (str): The color space, a key of `CHANNELS`
        `output` (RGBOut | ScaleOut | LStarOut | None): The output format: `RGBOut` for RGB, `LStarOut` for L*a*b* \
            and `ScaleOut` for the others. None gives rounded values, but unrounded ones for L*a*b* and XYZ.
        `depth` (int): The bit depth of R, G, B. Defaults to 8-bit (range 0-255).

    ### Raises:
        TypeError: If `output` isn't a member of the enum of the color space

    ### Returns:
        HexOrTuple: The color
    """
    default = {"RGB": RGBOut.ROUND, "Lab": LStarOut.DIRECT, "XYZ": ScaleOut.DIRECT}.get(space, ScaleOut.ROUND)
    output = default if output is None else output
    if not isinstance(output, type(default)):
        raise TypeError(f"output must be a member of {type(default).__name__} for {space} colors, got {output!r}!")
    if space == "RGB":
        return return_RGB(values, output, depth=depth, normalized_input=True)
    return return_LStar(values, output) if space == "Lab" else return_scale(values, output)


def return_scale(
    values: tuple | list,
    output: ScaleOut,
    scales: int | float | tuple = 100,
    rounded: bool | tuple = True) -> tuple:
    """### Returns normalized values on their scales, in the output format `output` asks for

    ### Args:
        `values` (tuple | list): The values, each divided by its scale (XYZ in range 0-1 for \
            a 0-100 scale), or one array for each of them, which gives one array
        `output` (ScaleOut): The output format, see `ScaleOut`. `NORMALIZED` returns the values as \
            they are, `DIRECT` multiplies them by their scale and `ROUND` also rounds them (halves up).
        `scales` (int | float | tuple, optional): What a normalized 1 becomes in the `DIRECT` and \
            `ROUND` output, for each value or one for all. The values are multiplied by it, so \
            values above 1 give more than it. Defaults to 100.
        `rounded` (bool | tuple, optional): Whether `ROUND` rounds each value, or one setting for \
            all. A value that isn't rounded comes back as `DIRECT` gives it. Defaults to True.

    ### Raises:
        TypeError: If `output` is not a ScaleOut member

    ### Returns:
        tuple: The values: ints where `ROUND` rounds, Python floats elsewhere
    """
    if not isinstance(output, ScaleOut):
        raise TypeError("Wrong output type!")
    count = len(values)
    scales = scales if isinstance(scales, tuple) else (scales,) * count
    rounded = rounded if isinstance(rounded, tuple) else (rounded,) * count

    if isinstance(values[0], ndarray):
        if output == ScaleOut.NORMALIZED:
            return numpy.stack(values, axis=-1).astype(numpy.float64)
        scaled = [value * scale for value, scale in zip(values, scales)]
        if output == ScaleOut.ROUND:
            scaled = [numeric.round_half_up_array(value) if rounds else value
                      for value, rounds in zip(scaled, rounded)]
        return numpy.stack(scaled, axis=-1)
    if output == ScaleOut.NORMALIZED:
        return tuple([float(value) for value in values])
    scaled = [float(value) * scale for value, scale in zip(values, scales)]
    return tuple([numeric.round_half_up(value) if output == ScaleOut.ROUND and rounds else value
                  for value, rounds in zip(scaled, rounded)])
