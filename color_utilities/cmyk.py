"""Conversions between RGB and CMYK: with the ICC profile of a press, and approximate ones with a formula"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import inf
from os import PathLike

from numpy import ndarray

from ._internal import arrays, icc_profiles, inputs, outputs
from ._kernels import cmyk as cmyk_kernels
from ._kernels import colorimetry as colorimetry_kernels
from ._kernels import icc_conversions as conversion_kernels
from ._kernels.transfer_functions import checks
from .data.color_spaces import COLOR_SPACES as CS
from .data.constants import DEFAULT_CMYK_PROFILE
from .options import (CMYKFormula, ColorSpace, Gamut, GamutMapping, ICCRenderingIntent, IndependentSpace, RGBOut,
                      ScaleOut)
from .settings import settings
from .types import AnyColor, HexOrTuple, NumericColor, CMYKColor

__all__ = ["RGB_to_CMYK", "CMYK_to_RGB", "RGB_to_CMYK_approx", "CMYK_to_RGB_approx"]


def RGB_to_CMYK(
    *color: AnyColor,
    profile: str | PathLike | bytes = DEFAULT_CMYK_PROFILE,
    color_space = ColorSpace.SRGB,
    intent = ICCRenderingIntent.RELATIVE_COLORIMETRIC,
    black_point_compensation: bool = True,
    depth: int | None = None,
    output = ScaleOut.ROUND,
    options: dict | None = None) -> CMYKColor | ndarray:
    """### Returns the inks that print an RGB color, from the ICC profile of the press

    With the same profile, the results match the ones of Adobe Photoshop closely. Presses can't print \
        the most vivid colors of a screen. `CMYK_to_RGB` with the same profile shows what comes out.

    ### Usage:
        * `RGB_to_CMYK("c86432")`
        * `RGB_to_CMYK("c86432", profile="USWebCoatedSWOP.icc")`

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255 \
                or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values, or a numpy \
                array of many colors, such as an image, which gives an array with 4 values for each color
        `profile` (str | PathLike | bytes, optional): The CMYK profile of the press and the paper: \
            the path of an .icc or .icm file, or its contents. It's read once, so a file that changes later \
            isn't read again. The profiles installed on Windows are in C:/Windows/System32/spool/drivers/color. \
            Defaults to the library's own, for European offset printing on coated paper (FOGRA39).
        `color_space` (ColorSpace, optional): The color space of the RGB color. Defaults to SRGB.
        `intent` (ICCRenderingIntent, optional): What happens to the colors that the press can't print, \
            see `ICCRenderingIntent`. Defaults to RELATIVE_COLORIMETRIC.
        `black_point_compensation` (bool, optional): Whether the black of the source becomes the black of the \
            target, so the details in the shadows stay. All colors change a little with it, the dark ones the most. \
            `ABSOLUTE_COLORIMETRIC` doesn't use it. Defaults to True, as in Adobe's applications.
        `depth` (int | None, optional): The bit depth of the input RGB values, also passed to the transfer function \
            of the color space. None reads ints as 8-bit. Defaults to None.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Raises:
        OSError: If the file of the profile can't be read
        ValueError: If the profile is damaged, isn't for CMYK colors, or has no data for this direction

    ### Returns:
        CMYKColor | ndarray: Cyan, Magenta, Yellow, Key

    ### References:
        - ICC.1:2022: https://www.color.org/specification/ICC.1-2022-05.pdf
        - Adobe Systems' Implementation of Black Point Compensation: https://archive.color.org/files/AdobeBPC.pdf
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            RGB_to_CMYK, color[0], profile=profile, color_space=color_space, intent=intent,
            black_point_compensation=black_point_compensation, depth=depth, output=output, options=options)
    profile = icc_profiles.check_ICC_profile(profile, color_space="CMYK")
    color_space = colorimetry_kernels.check_colorimetry(color_space=color_space)[2]
    if not isinstance(intent, ICCRenderingIntent):
        raise TypeError("intent must be an ICCRenderingIntent member!")
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)
    # Values outside 0-1 are colors outside the gamut (see Gamut.KEEP)
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)
    options = tuple(sorted(options.items()))
    # With imaginary colors off, the XYZ values in between can't be negative
    if not settings.allow_imaginary_colors:
        to_XYZ = conversion_kernels.get_ICC_conversion(
            color_space, IndependentSpace.XYZ, intent, False, settings.matrix_source, source_options=options)
        inputs.check_limits(to_XYZ(RGB), ((0, inf),) * 3, ("X", "Y", "Z"))

    convert = conversion_kernels.get_ICC_conversion(
        color_space, profile, intent, black_point_compensation, settings.matrix_source,
        source_options=options)
    return outputs.return_scale(convert(RGB), output)


def CMYK_to_RGB(
    *CMYK: NumericColor,
    profile: str | PathLike | bytes = DEFAULT_CMYK_PROFILE,
    color_space = ColorSpace.SRGB,
    intent = ICCRenderingIntent.RELATIVE_COLORIMETRIC,
    black_point_compensation: bool = True,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    depth: int | None = None,
    output = RGBOut.ROUND,
    options: dict | None = None) -> HexOrTuple | ndarray:
    """### Returns the RGB color that inks print, from the ICC profile of the press

    With the same profile, the results match the ones of Adobe Photoshop closely. `gamut` says what happens to \
        printed colors outside the RGB color space, such as pure cyan for sRGB.

    ### Usage:
        * `CMYK_to_RGB(0, 95, 91, 0, profile="USWebCoatedSWOP.icc", output=RGBOut.HEX)`

    ### Args:
        `CMYK` (NumericColor): Consecutive values either int in range 0-100 or float in range 0-1 \
            or a CMYK list/tuple(C, M, Y, K) with the same values, or a numpy array of many colors, such as an \
            image, which gives an array with 3 values for each color
        `profile` (str | PathLike | bytes, optional): The CMYK profile of the press and the paper: the path of an .icc \
            or .icm file, or its contents. It's read once, so a file that changes later isn't read again. The \
            profiles installed on Windows are in C:/Windows/System32/spool/drivers/color. Defaults to the library's \
            own, for European offset printing on coated paper (FOGRA39).
        `color_space` (ColorSpace, optional): The color space of the RGB color. Defaults to SRGB.
        `intent` (ICCRenderingIntent, optional): Which table of the profile is used, see `ICCRenderingIntent`. \
            `ABSOLUTE_COLORIMETRIC` shows the color of the paper too. Defaults to RELATIVE_COLORIMETRIC.
        `black_point_compensation` (bool, optional): Whether the black of the press becomes the black of the screen. \
            False shows how dark the press can really print. All colors change a little with it, the dark ones the \
            most. `ABSOLUTE_COLORIMETRIC` doesn't use it. Defaults to True, as in Adobe's applications.
        `gamut` (Gamut, optional): What a printed color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `depth` (int | None, optional): The bit depth of the output RGB values, also passed to the transfer function \
            of the color space. None gives 8-bit output. Defaults to None.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Raises:
        OSError: If the file of the profile can't be read
        ValueError: If the profile is damaged, isn't for CMYK colors, or has no data for this direction, or with \
            `Gamut.KEEP`, if a color outside the range goes to a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - ICC.1:2022: https://www.color.org/specification/ICC.1-2022-05.pdf
        - Adobe Systems' Implementation of Black Point Compensation: https://archive.color.org/files/AdobeBPC.pdf
    """
    if len(CMYK) == 1 and isinstance(CMYK[0], ndarray):
        return arrays.convert_array(
            CMYK_to_RGB, CMYK[0], profile=profile, color_space=color_space, intent=intent,
            black_point_compensation=black_point_compensation, gamut=gamut, mapping=mapping, depth=depth,
            output=output, options=options)
    CMYK = inputs.check_CMYK(CMYK)
    profile = icc_profiles.check_ICC_profile(profile, color_space="CMYK")
    color_space = colorimetry_kernels.check_colorimetry(color_space=color_space)[2]
    if not isinstance(intent, ICCRenderingIntent):
        raise TypeError("intent must be an ICCRenderingIntent member!")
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

    convert = conversion_kernels.get_ICC_conversion(
        profile, color_space, intent, black_point_compensation, settings.matrix_source,
        target_options=tuple(sorted(options.items())), gamut=gamut, mapping=mapping)
    RGB = outputs.apply_gamut(convert(CMYK), gamut, output, depth=8 if depth is None else depth)
    return outputs.return_RGB(RGB, normalized_input=True, clamp=False, depth=8 if depth is None else depth, output=output)


def RGB_to_CMYK_approx(*color: AnyColor, depth: int = 8, formula = CMYKFormula.MULTIPLICATIVE,
                       output = ScaleOut.ROUND) -> CMYKColor | ndarray:
    """### Takes a color and returns its approximate CMYK (Cyan, Magenta, Yellow, Key) representation

    #### N/B: This is a device CMYK formula without color management. It works on the RGB values \
        directly, so no white point, inks or paper are involved. Color-managed applications \
        convert through an ICC output profile, so their results differ and depend on the output device, \
        as those of `RGB_to_CMYK` do.

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values, \
                or a numpy array of many colors, such as an image, which gives an array with 4 values for each color
        `depth` (int): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `formula` (CMYKFormula, optional): MULTIPLICATIVE or POSTSCRIPT (see CMYKFormula). Defaults to MULTIPLICATIVE.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Returns:
        CMYKColor | ndarray: Cyan, Magenta, Yellow, Key

    ### References:
        - Adobe PostScript Language Reference, 3rd edition, 7.2.3 (the POSTSCRIPT formula): \
            https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        - ISO 32000-1:2008 (PDF 1.7), 10.3.4 (the POSTSCRIPT formula): \
            https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            RGB_to_CMYK_approx, color[0], depth=depth, formula=formula, output=output)
    # Check color integrity
    RGB = inputs.check_color(color, normalized=True, depth=depth)
    if not isinstance(formula, CMYKFormula):
        raise TypeError("formula must be a CMYKFormula member!")

    return outputs.return_scale(cmyk_kernels.RGB_to_CMYK_approx(RGB, formula), output)


def CMYK_to_RGB_approx(*CMYK: NumericColor, depth: int = 8, formula = CMYKFormula.MULTIPLICATIVE,
                       output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Converts CMYK to approximate RGB values

    #### N/B: This is a device CMYK formula without color management. It works on the CMYK values \
        directly, so no white point, inks or paper are involved. Color-managed applications \
        convert through an ICC output profile, so their results differ and depend on the output device, \
        as those of `CMYK_to_RGB` do.

    ### Args:
        `CMYK` (NumericColor): Consecutive values either int in range 0-100 or float in range 0-1 \
            or a CMYK list/tuple(C, M, Y, K) with the same values, or a numpy array of many colors, such as an \
            image, which gives an array with 3 values for each color
        `depth` (int): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `formula` (CMYKFormula, optional): MULTIPLICATIVE or POSTSCRIPT (see CMYKFormula). Defaults to MULTIPLICATIVE.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - Adobe PostScript Language Reference, 3rd edition, 7.2.4 (the POSTSCRIPT formula): \
            https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        - ISO 32000-1:2008 (PDF 1.7), 10.3.5 (the POSTSCRIPT formula): \
            https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
    """
    if len(CMYK) == 1 and isinstance(CMYK[0], ndarray):
        return arrays.convert_array(
            CMYK_to_RGB_approx, CMYK[0], depth=depth, formula=formula, output=output)
    depth = inputs.check_depth(depth)
    # Check values integrity
    CMYK = inputs.check_CMYK(CMYK)
    if not isinstance(formula, CMYKFormula):
        raise TypeError("formula must be a CMYKFormula member!")

    RGB = cmyk_kernels.CMYK_to_RGB_approx(CMYK, formula)
    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, output=output)
