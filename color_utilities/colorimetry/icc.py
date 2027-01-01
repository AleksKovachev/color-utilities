"""Conversions with ICC profiles: between CMYK and L*a*b*, between any two profiles or color spaces, with DeviceLink \
    profiles, the simulation of a print, and the colors of NamedColor profiles"""
# pylint: disable=invalid-name
from os import PathLike

from .._internal import icc_profiles, inputs, outputs
from .._kernels import colorimetry as colorimetry_kernels
from .._kernels import icc as icc_kernels
from .._kernels import icc_conversions as conversion_kernels
from .._kernels.cie import XYZ_to_Lab
from .._kernels.transfer_functions import checks
from ..data.color_spaces import COLOR_SPACES as CS
from ..options import ColorSpace, ICCRenderingIntent, IndependentSpace, LStarOut, RGBOut, ScaleOut
from ..settings import settings
from ..types import AnyColor, CMYKColor, HexOrTuple, NumericColor, TupleTriplet

__all__ = ["Lab_to_CMYK", "CMYK_to_Lab", "convert_with_profiles", "simulate_print", "convert_with_device_link",
           "get_named_colors", "get_named_device_colors"]


def Lab_to_CMYK(
    *LAB: NumericColor,
    profile: str | PathLike | bytes = icc_profiles.DEFAULT_CMYK_PROFILE,
    intent = ICCRenderingIntent.RELATIVE_COLORIMETRIC,
    black_point_compensation: bool = True,
    output = ScaleOut.ROUND) -> CMYKColor:
    """### Returns the inks that print a CIE L*a*b* color, from the ICC profile of the press

    ### Args:
        `LAB` (NumericColor): L*a*b* color with the ICC D50 white in 3 consecutive int or float values, or list/tuple \
            containing the same values. L* = 100 is the white of the paper.
        `profile` (str | PathLike | bytes, optional): The CMYK profile of the press and the paper: the path of an .icc \
            or .icm file, or its contents. It's read once, so a file that changes later isn't read again. The \
            profiles installed on Windows are in C:/Windows/System32/spool/drivers/color. Defaults to the library's \
            own, for European offset printing on coated paper (FOGRA39).
        `intent` (ICCRenderingIntent, optional): What happens to the colors that the press can't print, see \
            `ICCRenderingIntent`. Defaults to RELATIVE_COLORIMETRIC.
        `black_point_compensation` (bool, optional): Whether the black of the source becomes the black of the \
            target, so the details in the shadows stay. All colors change a little with it, the dark ones the most. \
            `ABSOLUTE_COLORIMETRIC` doesn't use it. Defaults to True, as in Adobe's applications.
            Without it, a printable color keeps its exact L*, a* and b*.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Raises:
        OSError: If the file of the profile can't be read
        ValueError: If the profile is damaged, isn't for CMYK colors, or has no data for this direction

    ### Returns:
        CMYKColor: Cyan, Magenta, Yellow, Key

    ### References:
        - ICC.1:2022: https://www.color.org/specification/ICC.1-2022-05.pdf
        - Adobe Systems' Implementation of Black Point Compensation: https://archive.color.org/files/AdobeBPC.pdf
    """
    LAB = inputs.check_Lab(LAB)
    profile = icc_profiles.check_ICC_profile(profile, color_space="CMYK")
    if not isinstance(intent, ICCRenderingIntent):
        raise TypeError("intent must be an ICCRenderingIntent member!")

    convert = conversion_kernels.get_conversion(
        IndependentSpace.LAB, profile, intent, black_point_compensation, settings.matrix_source)
    return outputs.return_scale(convert(LAB), output)


def CMYK_to_Lab(
    *CMYK: NumericColor,
    profile: str | PathLike | bytes = icc_profiles.DEFAULT_CMYK_PROFILE,
    intent = ICCRenderingIntent.RELATIVE_COLORIMETRIC,
    black_point_compensation: bool = True,
    output = LStarOut.DIRECT) -> TupleTriplet:
    """### Returns the CIE L*a*b* values of printed inks, from the ICC profile of the press

    ### Args:
        `CMYK` (NumericColor): Consecutive values either int in range 0-100 or float in range 0-1 \
            or a CMYK list/tuple(C, M, Y, K) with the same values.
        `profile` (str | PathLike | bytes, optional): The CMYK profile of the press and the paper: the path of an .icc \
            or .icm file, or its contents. It's read once, so a file that changes later isn't read again. The \
            profiles installed on Windows are in C:/Windows/System32/spool/drivers/color. Defaults to the library's \
            own, for European offset printing on coated paper (FOGRA39).
        `intent` (ICCRenderingIntent, optional): Which table of the profile is used, see `ICCRenderingIntent`. \
            `ABSOLUTE_COLORIMETRIC` gives the measured color of the print, with the color of the paper. The others \
            are relative to the paper, whose L* is 100. Defaults to RELATIVE_COLORIMETRIC.
        `black_point_compensation` (bool, optional): Whether the black of the press becomes L* = 0. False gives the \
            color as it was measured. `ABSOLUTE_COLORIMETRIC` doesn't use it. Defaults to True, as in Adobe's \
            applications.
        `output` (LStarOut, optional): The output format, see `LStarOut`.

    ### Raises:
        OSError: If the file of the profile can't be read
        ValueError: If the profile is damaged, isn't for CMYK colors, or has no data for this direction

    ### Returns:
        TupleTriplet: L*, a*, b* with the ICC D50 white

    ### References:
        - ICC.1:2022: https://www.color.org/specification/ICC.1-2022-05.pdf
        - Adobe Systems' Implementation of Black Point Compensation: https://archive.color.org/files/AdobeBPC.pdf
    """
    CMYK = inputs.check_CMYK(CMYK)
    profile = icc_profiles.check_ICC_profile(profile, color_space="CMYK")
    if not isinstance(intent, ICCRenderingIntent):
        raise TypeError("intent must be an ICCRenderingIntent member!")

    convert = conversion_kernels.get_conversion(
        profile, IndependentSpace.LAB, intent, black_point_compensation, settings.matrix_source)
    return outputs.return_LStar(convert(CMYK), output)


def convert_with_profiles(
    *color: AnyColor,
    source: str | PathLike | bytes | ColorSpace | IndependentSpace,
    target: str | PathLike | bytes | ColorSpace | IndependentSpace,
    intent = ICCRenderingIntent.RELATIVE_COLORIMETRIC,
    black_point_compensation: bool = True,
    abstract_profile: str | PathLike | bytes | None = None,
    depth: int | None = None,
    target_depth: int | None = None,
    source_options: dict | None = None,
    target_options: dict | None = None,
    output: RGBOut | ScaleOut | LStarOut | None = None) -> HexOrTuple:
    """### Converts a color between any two devices, each given by its ICC profile or by a color space of the library

    ### Usage:
        * `convert_with_profiles("c86432", source=ColorSpace.SRGB, target="my_monitor.icm")`
        * `convert_with_profiles(17, 68, 85, 6, source="CoatedFOGRA39.icc", target="USWebCoatedSWOP.icc")`

    ### Args:
        `color` (AnyColor): The values of the color in the color space of the source, consecutive or as a list/tuple: \
            R, G, B as ints in range 0-255, floats in range 0-1 or a hex string, L*, a*, b* or X, Y, Z in their usual \
            ranges, and for all other color spaces (gray, CMYK, up to 15 inks, ...) ints in range 0-100 or floats in \
            range 0-1. A gray of 0 is black.
        `source` (str | PathLike | bytes | ColorSpace | IndependentSpace): What the color is converted from: the path \
            of an ICC profile of the class Input, Display, Output or ColorSpace, or its contents, an RGB `ColorSpace` \
            of the library, or `IndependentSpace.LAB` for L*a*b* with the ICC D50 white. A file is read once, so one \
            that changes later isn't read again. The profiles installed on Windows are in \
            C:/Windows/System32/spool/drivers/color.
        `target` (str | PathLike | bytes | ColorSpace | IndependentSpace): What to convert the color to, as for `source`
        `intent` (ICCRenderingIntent, optional): What happens to the colors that the target can't show, see \
            `ICCRenderingIntent`. Defaults to RELATIVE_COLORIMETRIC.
        `black_point_compensation` (bool, optional): Whether the black of the source becomes the black of the \
            target, so the details in the shadows stay. All colors change a little with it, the dark ones the most. \
            `ABSOLUTE_COLORIMETRIC` doesn't use it. Defaults to True, as in Adobe's applications.
        `abstract_profile` (str | PathLike | bytes | None, optional): An ICC profile of the class Abstract, which \
            changes the colors on the way, for example their contrast. Defaults to None.
        `depth` (int | None, optional): The bit depth of int and hex R, G, B values of the source, also passed to the \
            transfer function of a `ColorSpace`. None reads them as 8-bit. Defaults to None.
        `target_depth` (int | None, optional): The same for the target. None uses `depth`. Defaults to None.
        `source_options` (dict | None, optional): Only for a `ColorSpace`: the options of the source's transfer \
            function, listed in the `ColorSpace` docstring. Defaults to None.
        `target_options` (dict | None, optional): The same for the target. Defaults to None.
        `output` (RGBOut | ScaleOut | LStarOut | None, optional): The output format: `RGBOut` for RGB, `LStarOut` for \
            L*a*b* and `ScaleOut` for the others. None gives rounded values, but unrounded ones for L*a*b* and XYZ. \
            Defaults to None.

    ### Raises:
        OSError: If the file of a profile can't be read
        ValueError: If a profile is damaged, is of another class, or has no data for its side of the conversion

    ### Returns:
        HexOrTuple: The color in the color space of the target

    ### References:
        - ICC.1:2022: https://www.color.org/specification/ICC.1-2022-05.pdf
        - Adobe Systems' Implementation of Black Point Compensation: https://archive.color.org/files/AdobeBPC.pdf
    """
    depth = None if depth is None else inputs.check_depth(depth)
    target_depth = depth if target_depth is None else inputs.check_depth(target_depth)
    source, source_space = inputs.check_ICC_side(source, "source")
    target, target_space = inputs.check_ICC_side(target, "target")
    source_options, target_options = dict(source_options or {}), dict(target_options or {})
    for side, options, side_depth, name in ((source, source_options, depth, "source_options"),
                                            (target, target_options, target_depth, "target_options")):
        if isinstance(side, ColorSpace):
            if side_depth is not None:
                options["depth"] = side_depth
            if options:
                checks.check_options(CS[side].transfer_kernel, options)
        elif options:
            raise TypeError(f"{name} are the options of the transfer function of a ColorSpace, and that side isn't one!")
    # A color outside the gamut of a color space has values outside 0-1, and a device has none
    limits = None if isinstance(source, ColorSpace) else (0, 1)
    color = inputs.check_ICC_color(color, source_space, depth or 8, limits)
    if not isinstance(intent, ICCRenderingIntent):
        raise TypeError("intent must be an ICCRenderingIntent member!")
    if abstract_profile is not None:
        abstract_profile = icc_profiles.check_ICC_profile(abstract_profile, ("Abstract",))

    convert = conversion_kernels.get_conversion(
        source, target, intent, black_point_compensation, settings.matrix_source, abstract_profile,
        tuple(sorted(source_options.items())), tuple(sorted(target_options.items())))
    return outputs.return_ICC_color(convert(color), target_space, output, target_depth or 8)


def simulate_print(
    *color: AnyColor,
    profile: str | PathLike | bytes = icc_profiles.DEFAULT_CMYK_PROFILE,
    color_space = ColorSpace.SRGB,
    intent = ICCRenderingIntent.RELATIVE_COLORIMETRIC,
    black_point_compensation: bool = True,
    simulate_paper_color: bool = False,
    simulate_black_ink: bool = True,
    depth: int | None = None,
    output = RGBOut.ROUND,
    options: dict | None = None) -> HexOrTuple:
    """### Returns what an RGB color looks like when it's printed, from the ICC profile of the press (a soft proof)

    The color is converted to the inks and back, as with `Proof Colors` in Adobe Photoshop. `get_DeltaE2000` tells \
        how far the result is from the wanted color.

    By default, the paper stays the white of the screen, since the eye adapts to it, and black becomes the dark gray \
        that the press really prints. The two `simulate_` options are the ones of Photoshop's proof setup.

    ### Usage:
        * `simulate_print("0000ff")`
        * `simulate_print("ffffff", profile="USNewsprintSNAP2007.icc", simulate_paper_color=True)`

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `profile` (str | PathLike | bytes, optional): The profile of the press or the printer and its paper, for CMYK, \
            RGB or other colors: the path of an .icc or .icm file, or its contents. It's read once, so a file that \
            changes later isn't read again. The profiles installed on Windows are in \
            C:/Windows/System32/spool/drivers/color. Defaults to the library's own, for European offset printing on \
            coated paper (FOGRA39).
        `color_space` (ColorSpace, optional): The color space of the color and of the result. Printed colors outside \
            it, such as pure cyan for sRGB, are clipped to it. Defaults to SRGB.
        `intent` (ICCRenderingIntent, optional): What happens to the colors that the press can't print, see \
            `ICCRenderingIntent`. It's for the conversion to the inks only. Defaults to RELATIVE_COLORIMETRIC.
        `black_point_compensation` (bool, optional): Whether the black of the color space becomes the black of the \
            press, so the details in the shadows stay. It's for the conversion to the inks only. \
            `ABSOLUTE_COLORIMETRIC` doesn't use it. Defaults to True, as in Adobe's applications.
        `simulate_paper_color` (bool, optional): Whether white becomes the color of the paper, as when the \
            print is held next to the screen. The black is then the printed one too, whatever `simulate_black_ink` \
            says. Defaults to False.
        `simulate_black_ink` (bool, optional): Whether the black of the press looks as light as it's printed. False \
            shows it as the black of the screen, and hides how much darker the wanted color is. Defaults to True.
        `depth` (int | None, optional): The bit depth of the input and output RGB values, also passed to the transfer \
            function of the color space. None reads ints as 8-bit and gives 8-bit output. Defaults to None.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `options` (dict | None, optional): The options of the color space's transfer function, \
            such as {"EI": 1600}. The `ColorSpace` docstring lists the ones of each color space, \
            and any other raises a TypeError. Defaults to None.

    ### Raises:
        OSError: If the file of the profile can't be read
        ValueError: If the profile is damaged, is of another class, or has no data for one of the two directions

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - ICC.1:2022: https://www.color.org/specification/ICC.1-2022-05.pdf
        - Adobe Systems' Implementation of Black Point Compensation: https://archive.color.org/files/AdobeBPC.pdf
        - Photoshop's proofing options: https://helpx.adobe.com/ca/photoshop/using/proofing-colors.html
    """
    profile = icc_profiles.check_ICC_profile(profile)
    color_space = colorimetry_kernels.check_colorimetry(color_space=color_space)[2]
    if not isinstance(intent, ICCRenderingIntent):
        raise TypeError("intent must be an ICCRenderingIntent member!")
    options = dict(options or {})  # A copy, so the caller's dictionary keeps its contents
    # None reads ints as 8-bit, gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        options["depth"] = depth
    if options:
        checks.check_options(CS[color_space].transfer_kernel, options)
    # Values outside 0-1 are colors outside the gamut (see Gamut.KEEP)
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)
    RGB = conversion_kernels.simulate_print(
        RGB, color_space, profile, intent, black_point_compensation, simulate_paper_color, simulate_black_ink,
        settings.matrix_source, tuple(sorted(options.items())))
    return outputs.return_RGB(RGB, normalized_input=True, depth=8 if depth is None else depth, output=output)


def convert_with_device_link(
    *color: AnyColor,
    profile: str | PathLike | bytes,
    depth: int = 8,
    target_depth: int | None = None,
    output: RGBOut | ScaleOut | LStarOut | None = None) -> HexOrTuple:
    """### Converts a color with a DeviceLink profile, which goes straight from one device to another

    The maker of the profile has chosen the rendering intent and whether the black point is compensated.

    ### Args:
        `color` (AnyColor): The values of the color in the first color space of the profile, as for \
            `convert_with_profiles`
        `profile` (str | PathLike | bytes): The path of an ICC profile of the class DeviceLink, or its contents. It's \
            read once, so a file that changes later isn't read again.
        `depth` (int): The bit depth of int and hex R, G, B values of the first device. Defaults to 8-bit (range 0-255)
        `target_depth` (int | None, optional): The same for the second device. None uses `depth`. Defaults to None.
        `output` (RGBOut | ScaleOut | LStarOut | None, optional): The output format, as for `convert_with_profiles`. \
            Defaults to None.

    ### Raises:
        OSError: If the file of the profile can't be read
        ValueError: If the profile is damaged or of another class

    ### Returns:
        HexOrTuple: The color in the second color space of the profile

    ### References:
        - ICC.1:2022, 8.6: https://www.color.org/specification/ICC.1-2022-05.pdf
    """
    depth = inputs.check_depth(depth)
    target_depth = depth if target_depth is None else inputs.check_depth(target_depth)
    profile = icc_profiles.check_ICC_profile(profile, ("DeviceLink",))
    contents = icc_profiles.get_ICC_profile(profile)
    color = inputs.check_ICC_color(color, contents.color_space, depth)

    convert = conversion_kernels.get_device_link(profile)
    # In a DeviceLink profile, the connection space is the color space of the second device
    return outputs.return_ICC_color(convert(color), contents.connection_space, output, target_depth)


def get_named_colors(
    profile: str | PathLike | bytes,
    intent = ICCRenderingIntent.RELATIVE_COLORIMETRIC,
    output = LStarOut.DIRECT) -> dict[str, TupleTriplet]:
    """### Returns the CIE L*a*b* values of all colors in a NamedColor profile, such as a book of spot colors, by name

    ### Usage:
        * `get_named_colors("spot_colors.icc")["Reflex Blue C"]`

    ### Args:
        `profile` (str | PathLike | bytes): The path of an ICC profile of the class NamedColor, or its contents. It's \
            read once, so a file that changes later isn't read again.
        `intent` (ICCRenderingIntent, optional): `ABSOLUTE_COLORIMETRIC` gives the measured colors, with the color of \
            the paper. The others are all relative to the paper, whose L* is 100. Defaults to RELATIVE_COLORIMETRIC.
        `output` (LStarOut, optional): The output format, see `LStarOut`.

    ### Raises:
        OSError: If the file of the profile can't be read
        ValueError: If the profile is damaged or of another class

    ### Returns:
        dict[str, TupleTriplet]: L*, a*, b* with the ICC D50 white of each color

    ### References:
        - ICC.1:2022, 8.9 and 10.17: https://www.color.org/specification/ICC.1-2022-05.pdf
    """
    contents = icc_profiles.get_ICC_profile(icc_profiles.check_ICC_profile(profile, ("NamedColor",)))
    if not isinstance(intent, ICCRenderingIntent):
        raise TypeError("intent must be an ICCRenderingIntent member!")
    return {color.name: outputs.return_LStar(XYZ_to_Lab(
        icc_kernels.get_named_color_XYZ(contents, color, intent), icc_kernels.D50), output)
            for color in contents.named_colors}


def get_named_device_colors(
    profile: str | PathLike | bytes,
    depth: int = 8,
    output: RGBOut | ScaleOut | LStarOut | None = None) -> dict[str, HexOrTuple]:
    """### Returns the values that a device needs for all colors in a NamedColor profile, by name, such as their inks

    They're for the one device that the profile was made for. For another one, convert the values of \
        `get_named_colors` with its profile: `Lab_to_CMYK`.

    ### Args:
        `profile` (str | PathLike | bytes): The path of an ICC profile of the class NamedColor, or its contents. It's \
            read once, so a file that changes later isn't read again.
        `depth` (int): The bit depth of R, G, B. Defaults to 8-bit (range 0-255)
        `output` (RGBOut | ScaleOut | LStarOut | None, optional): The output format, as for `convert_with_profiles`. \
            Defaults to None.

    ### Raises:
        OSError: If the file of the profile can't be read
        ValueError: If the profile is damaged, is of another class, or has no values for a device

    ### Returns:
        dict[str, HexOrTuple]: The values of each color, in the color space of the profile

    ### References:
        - ICC.1:2022, 8.9 and 10.17: https://www.color.org/specification/ICC.1-2022-05.pdf
    """
    contents = icc_profiles.get_ICC_profile(icc_profiles.check_ICC_profile(profile, ("NamedColor",)))
    depth = inputs.check_depth(depth)
    if not all(color.device_codes for color in contents.named_colors):
        raise ValueError(f"The ICC profile {contents.description!r} has no values for a device, only L*a*b* or XYZ!")
    return {color.name: outputs.return_ICC_color([code / 0xFFFF for code in color.device_codes], contents.color_space,
                                                 output, depth) for color in contents.named_colors}
