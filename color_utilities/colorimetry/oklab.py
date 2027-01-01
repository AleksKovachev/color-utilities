"""Conversions between RGB, XYZ, Oklab and OkLCh"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import inf

from numpy import float64, ndarray

from .._internal import arrays, inputs, outputs
from .._kernels import colorimetry as colorimetry_kernels
from .._kernels import oklab as oklab_kernels
from .._kernels import rgb_xyz as rgb_xyz_kernels
from .._kernels.transfer_functions import checks
from ..data.color_spaces import COLOR_SPACES as CS
from ..options import RGBOut, ScaleOut, Adaptation, ColorSpace, Gamut, GamutMapping, Illuminant, Observer
from ..settings import settings
from ..types import AnyColor, HexOrTuple, NumericColor, Triplet, TupleTriplet

__all__ = [
    "XYZ_to_Oklab", "Oklab_to_XYZ", "Oklab_to_OkLCh", "OkLCh_to_Oklab", "RGB_to_Oklab",
    "Oklab_to_RGB", "RGB_to_OkLCh", "OkLCh_to_RGB"]


def XYZ_to_Oklab(
    *XYZ: NumericColor,
    big_float: bool = True,
    xyz_white: Illuminant | Triplet = Illuminant.D65,
    adaptation = Adaptation.BRADFORD) -> TupleTriplet | ndarray:
    """### Takes an XYZ color and returns its Oklab values (Ottosson 2020), as CSS Color 4 computes them

    Oklab's white is `Illuminant.CSS_D65`, D65 from sRGB's xy (0.3127, 0.3290), which gives exactly L = 1 and \
        a = b = 0. XYZ values of another white are adapted to it first. Oklab is defined for the 2° observer.

    ### Args:
        `XYZ` (NumericColor): XYZ color in 3 consecutive int(0, 100), float(0, 100) or float(0, 1) or \
            list/tuple containing the same, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `xyz_white` (Illuminant | Triplet, optional): The white of the input XYZ color, see `Illuminant`. \
            Defaults to D65.
        `adaptation` (Adaptation, optional): The adaptation method from `xyz_white` to Oklab's white. \
            Defaults to BRADFORD.

    ### Raises:
        TypeError: If a value isn't a number, `xyz_white` isn't an Illuminant member or X, Y, Z values, or \
            `adaptation` isn't an Adaptation member
        ValueError: If there aren't 3 values, or a value is NaN or infinite

    ### Returns:
        TupleTriplet | ndarray: L, a, b as floats: L is 0 at black and 1 at white, a and b are about -0.4 to 0.4 for real \
            colors

    ### References:
        - Ottosson, "A perceptual color space for image processing", 2020: https://bottosson.github.io/posts/oklab/
        - CSS Color 4, 9.2 and the sample code of section 19: https://www.w3.org/TR/css-color-4/#ok-lab
    """
    if len(XYZ) == 1 and isinstance(XYZ[0], ndarray):
        return arrays.convert_array(
            XYZ_to_Oklab, XYZ[0], big_float=big_float, xyz_white=xyz_white, adaptation=adaptation)
    xyz_white, _, _, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=xyz_white, observer=Observer.DEG_2, adaptation=adaptation)
    XYZ = inputs.check_XYZ(XYZ, normalized=True, big_float=big_float)

    XYZ = colorimetry_kernels.adapt_XYZ(XYZ, xyz_white, Illuminant.CSS_D65, Observer.DEG_2, adaptation)
    return oklab_kernels.XYZ_to_Oklab(XYZ)


def Oklab_to_XYZ(
    *OKLAB: NumericColor,
    xyz_white: Illuminant | Triplet = Illuminant.D65,
    adaptation = Adaptation.BRADFORD,
    output = ScaleOut.DIRECT) -> TupleTriplet | ndarray:
    """### Converts an Oklab color to XYZ, the inverse of `XYZ_to_Oklab`

    ### Args:
        `OKLAB` (NumericColor): L, a, b in 3 consecutive int or float values, or list/tuple containing the same: \
            L 0 or more (0 at black, 1 at white; below 0 only for imaginary colors), a and b with no \
            fixed range, or a numpy array of many colors, such as an image, which gives an array of the same shape
        `xyz_white` (Illuminant | Triplet, optional): The white of the output XYZ color. The values are \
            adapted to it from Oklab's white, `Illuminant.CSS_D65`. Defaults to D65.
        `adaptation` (Adaptation, optional): The adaptation method. Defaults to BRADFORD.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Raises:
        TypeError: If a value isn't a number, `xyz_white` isn't an Illuminant member or X, Y, Z values, or \
            `adaptation` or `output` isn't a member of its enum
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet | ndarray: X, Y, Z on the 0-100 or 0-1 scale. Oklab values outside the colors that exist can give \
            negative values.

    ### References:
        - Ottosson, "A perceptual color space for image processing", 2020: https://bottosson.github.io/posts/oklab/
        - CSS Color 4, 9.2 and the sample code of section 19: https://www.w3.org/TR/css-color-4/#ok-lab
    """
    if len(OKLAB) == 1 and isinstance(OKLAB[0], ndarray):
        return arrays.convert_array(
            Oklab_to_XYZ, OKLAB[0], xyz_white=xyz_white, adaptation=adaptation, output=output)
    OKLAB = inputs.check_numbers(OKLAB, 3, "L, a, b")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((OKLAB[0],), ((0, inf),), ("L",))
    xyz_white, _, _, adaptation, _ = colorimetry_kernels.check_colorimetry(
        white=xyz_white, observer=Observer.DEG_2, adaptation=adaptation)

    XYZ = oklab_kernels.Oklab_to_XYZ(OKLAB)
    XYZ = colorimetry_kernels.adapt_XYZ(XYZ, Illuminant.CSS_D65, xyz_white, Observer.DEG_2, adaptation)

    return outputs.return_scale(XYZ, output)


def Oklab_to_OkLCh(*OKLAB: NumericColor) -> TupleTriplet | ndarray:
    """### Converts an Oklab color to OkLCh: lightness, chroma and hue angle

    A chroma of 0.000004 or less gives the hue 0: CSS Color 4 makes the hue powerless (`none`) there, with the \
        same limit in its sample code.

    ### Args:
        `OKLAB` (NumericColor): L, a, b in 3 consecutive int or float values, or list/tuple containing the same: \
            L 0 or more (0 at black, 1 at white; below 0 only for imaginary colors), a and b with no \
            fixed range, or a numpy array of many colors, such as an image, which gives an array of the same shape

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If there aren't 3 values, a value is NaN or infinite, or L is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet | ndarray: L, C, h as floats: L as in the input, C 0 or more (about 0.4 at most for real colors), and \
            h in degrees (0-360, 360 excluded)

    ### References:
        - CSS Color 4, 9.5, the powerless hue: https://www.w3.org/TR/css-color-4/#lab-to-lch
        - CSS Color 4, the chroma limit in the sample code, section 19: \
            https://www.w3.org/TR/css-color-4/#color-conversion-code
    """
    if len(OKLAB) == 1 and isinstance(OKLAB[0], ndarray):
        return arrays.convert_array(Oklab_to_OkLCh, OKLAB[0])
    OKLAB = inputs.check_numbers(OKLAB, 3, "L, a, b")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((OKLAB[0],), ((0, inf),), ("L",))

    L, C, H = oklab_kernels.Oklab_to_OkLCh(OKLAB)
    return L.astype(float64) if isinstance(L, ndarray) else float(L), C, H


def OkLCh_to_Oklab(*OKLCH: NumericColor) -> TupleTriplet | ndarray:
    """### Converts an OkLCh color (lightness, chroma, hue angle) to Oklab, the inverse of `Oklab_to_OkLCh`

    ### Args:
        `OKLCH` (NumericColor): L, C and h in 3 consecutive int or float values, or list/tuple containing the \
            same: L 0 or more (0 at black, 1 at white; below 0 only for imaginary colors), C 0 or more, and h in \
            degrees (any angle), or a numpy array \
            of many colors, such as an image, which gives an array of the same shape

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If there aren't 3 values, a value is NaN or infinite, C is negative, or L is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        TupleTriplet | ndarray: L, a, b as floats

    ### References:
        - CSS Color 4, 9.6: https://www.w3.org/TR/css-color-4/#lch-to-lab
    """
    if len(OKLCH) == 1 and isinstance(OKLCH[0], ndarray):
        return arrays.convert_array(OkLCh_to_Oklab, OKLCH[0])
    OKLCH = inputs.check_numbers(OKLCH, 3, "L, C, h")
    inputs.check_limits((OKLCH[1],), ((0, inf),), ("C",))
    if not settings.allow_imaginary_colors:
        inputs.check_limits((OKLCH[0],), ((0, inf),), ("L",))

    L, A, B = oklab_kernels.OkLCh_to_Oklab(OKLCH)
    return L.astype(float64) if isinstance(L, ndarray) else float(L), A, B


def RGB_to_Oklab(
    *color: AnyColor,
    depth: int | None = None,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    options: dict | None = None) -> TupleTriplet | ndarray:
    """### Takes an RGB color in any color space and returns its Oklab values

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges, or a numpy array \
                of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `adaptation` (Adaptation): The adaptation method from the color space's white to Oklab's white \
            (`Illuminant.CSS_D65`). For the D65 color spaces, it only bridges the rounding of D65's values. \
            Defaults to BRADFORD.
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Returns:
        TupleTriplet | ndarray: L, a, b as floats: L is 0 at black and 1 at white. See `XYZ_to_Oklab`.
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            RGB_to_Oklab, color[0], depth=depth, adaptation=adaptation, color_space=color_space,
            options=options)
    _, _, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(color_space=color_space, adaptation=adaptation)
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)
    # Values outside 0-1 are colors outside the gamut (see Gamut.KEEP)
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)

    # Oklab is relative to CSS_D65 and the 2° observer
    XYZ = rgb_xyz_kernels.RGB_to_XYZ(
        RGB, color_space, Illuminant.CSS_D65, Observer.DEG_2, adaptation, settings.matrix_source, **options)
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    return oklab_kernels.XYZ_to_Oklab(XYZ)


def Oklab_to_RGB(
    *OKLAB: NumericColor,
    depth: int | None = None,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    options: dict | None = None) -> HexOrTuple | ndarray:
    """### Takes an Oklab color and returns its RGB values in any color space

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `OKLAB` (NumericColor): L, a, b in 3 consecutive int or float values, or list/tuple containing the same: \
            L 0 or more (0 at black, 1 at white), a and b with no \
            fixed range, or a numpy array of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `adaptation` (Adaptation): The adaptation method from Oklab's white (`Illuminant.CSS_D65`) to the \
            color space's white. For the D65 color spaces, it only bridges the rounding of D65's values. \
            Defaults to BRADFORD.
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue
    """
    if len(OKLAB) == 1 and isinstance(OKLAB[0], ndarray):
        return arrays.convert_array(
            Oklab_to_RGB, OKLAB[0], depth=depth, adaptation=adaptation, color_space=color_space,
            gamut=gamut, mapping=mapping, output=output, options=options)
    OKLAB = inputs.check_numbers(OKLAB, 3, "L, a, b")
    if not settings.allow_imaginary_colors:
        inputs.check_limits((OKLAB[0],), ((0, inf),), ("L",))
    _, _, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(color_space=color_space, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)

    XYZ = oklab_kernels.Oklab_to_XYZ(OKLAB)
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    # Oklab is relative to CSS_D65 and the 2° observer
    RGB = rgb_xyz_kernels.XYZ_to_RGB(
        XYZ, color_space, Illuminant.CSS_D65, Observer.DEG_2, adaptation, gamut, mapping, settings.matrix_source, **options)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=8 if depth is None else depth)

    return outputs.return_RGB(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)


def RGB_to_OkLCh(
    *color: AnyColor,
    depth: int | None = None,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    options: dict | None = None) -> TupleTriplet | ndarray:
    """### Takes an RGB color in any color space and returns its OkLCh values (lightness, chroma, hue)

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges, or a numpy array \
                of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `adaptation` (Adaptation): The adaptation method from the color space's white to Oklab's white \
            (`Illuminant.CSS_D65`). For the D65 color spaces, it only bridges the rounding of D65's values. \
            Defaults to BRADFORD.
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Returns:
        TupleTriplet | ndarray: L, C, h as floats: L is 0 at black and 1 at white, h in degrees. See `Oklab_to_OkLCh`.
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            RGB_to_OkLCh, color[0], depth=depth, adaptation=adaptation, color_space=color_space,
            options=options)
    _, _, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(color_space=color_space, adaptation=adaptation)
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)
    # Values outside 0-1 are colors outside the gamut (see Gamut.KEEP)
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)

    # Oklab is relative to CSS_D65 and the 2° observer
    XYZ = rgb_xyz_kernels.RGB_to_XYZ(
        RGB, color_space, Illuminant.CSS_D65, Observer.DEG_2, adaptation, settings.matrix_source, **options)
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    OKLAB = oklab_kernels.XYZ_to_Oklab(XYZ)
    return oklab_kernels.Oklab_to_OkLCh(OKLAB)


def OkLCh_to_RGB(
    *OKLCH: NumericColor,
    depth: int | None = None,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    options: dict | None = None) -> HexOrTuple | ndarray:
    """### Takes an OkLCh color and returns its RGB values in any color space

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `OKLCH` (NumericColor): L, C and h in 3 consecutive int or float values, or list/tuple containing the \
            same: L 0 or more (0 at black, 1 at white), C 0 or more, and h in degrees (any angle), or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `adaptation` (Adaptation): The adaptation method from Oklab's white (`Illuminant.CSS_D65`) to the \
            color space's white. For the D65 color spaces, it only bridges the rounding of D65's values. \
            Defaults to BRADFORD.
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue
    """
    if len(OKLCH) == 1 and isinstance(OKLCH[0], ndarray):
        return arrays.convert_array(
            OkLCh_to_RGB, OKLCH[0], depth=depth, adaptation=adaptation, color_space=color_space,
            gamut=gamut, mapping=mapping, output=output, options=options)
    OKLCH = inputs.check_numbers(OKLCH, 3, "L, C, h")
    inputs.check_limits((OKLCH[1],), ((0, inf),), ("C",))
    if not settings.allow_imaginary_colors:
        inputs.check_limits((OKLCH[0],), ((0, inf),), ("L",))
    _, _, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(color_space=color_space, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)

    OKLAB = oklab_kernels.OkLCh_to_Oklab(OKLCH)
    XYZ = oklab_kernels.Oklab_to_XYZ(OKLAB)
    # With imaginary colors off, the XYZ values in between can't be negative either
    if not settings.allow_imaginary_colors:
        inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))
    # Oklab is relative to CSS_D65 and the 2° observer
    RGB = rgb_xyz_kernels.XYZ_to_RGB(
        XYZ, color_space, Illuminant.CSS_D65, Observer.DEG_2, adaptation, gamut, mapping, settings.matrix_source, **options)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=8 if depth is None else depth)

    return outputs.return_RGB(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)
