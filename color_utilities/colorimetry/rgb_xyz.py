"""Conversions between RGB and XYZ, and from one RGB color space to another"""
# pylint: disable=invalid-name, unpacking-non-sequence
from .matrices import get_conversion_matrix, get_working_space_matrix, get_working_space_matrix_custom
from .._internal import inputs, outputs
from .._kernels import colorimetry as colorimetry_kernels
from .._kernels import gamut as gamut_kernels
from ..data.color_spaces import COLOR_SPACES as CS
from ..options import RGBOut, ScaleOut, Adaptation, ColorSpace, Gamut, GamutMapping, Illuminant, Observer
from ..types import AnyColor, HexOrTuple, NumericColor, Triplet, TupleTriplet

__all__ = ["RGB_to_XYZ", "RGB_to_XYZ_custom", "XYZ_to_RGB", "XYZ_to_RGB_custom", "RGB_to_RGB"]


def RGB_to_XYZ(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = ScaleOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its XYZ values (where Y is Luminance)

    #### `RGB_to_XYZ_custom` does the same for a white given as X, Y, Z values instead of an illuminant.

    ### Args:
        `color` (AnyColor): String "decade", "#facade", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, also passed to the transfer \
            function. None reads ints as 8-bit and leaves the transfer function its own default depth. \
            Defaults to None.
        `illuminant` (Illuminant): The illuminant for the output XYZ values. Defaults to D65.
        `observer` (Observer): The observer of the output XYZ values. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3, \
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `sRGB`, `Rec709`, `Rec2020`, `PQ`, \
              `ROMM`, `ECI`, `SMPTE_240M` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        TupleTriplet: X, Y, Z

    ### References:
        - Bruce Lindbloom, the RGB to XYZ matrix: http://www.brucelindbloom.com/index.html?Eqn_RGB_XYZ_Matrix.html
        - Bruce Lindbloom, the chromatic adaptation equations: http://brucelindbloom.com/index.html?Eqn_ChromAdapt.html
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
        - The references of the color space's transfer function, in the `transfer_functions` package
    """

    illuminant, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        illuminant=illuminant, observer=observer, color_space=color_space, adaptation=adaptation)
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        kwargs["depth"] = depth

    # Check color integrity. Values outside 0-1 are colors outside the gamut (see Gamut.KEEP).
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)

    # Convert to Linear RGB
    R, G, B = CS[color_space]["transfer function"](RGB, decode=True, output=RGBOut.NORMALIZED, **kwargs)

    # Published matrix of the color space, adapted to the illuminant when needed
    matrix = get_working_space_matrix(color_space, illuminant, observer, adaptation)

    X, Y, Z = ((R * matrix[i][0]) + (G * matrix[i][1]) + (B * matrix[i][2]) for i in range(3))
    return outputs.return_scale((X, Y, Z), output)


def RGB_to_XYZ_custom(
    *color: AnyColor,
    white: Triplet,
    depth: int | None = None,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = ScaleOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its XYZ values for a white given as X, Y, Z

    #### For a white that isn't an Illuminant member, such as a measured one. RGB white always gives exactly \
        `white`, so even the color space's own white is adapted to (see `colorimetry.get_working_space_matrix_custom`).

    ### Args:
        `color` (AnyColor): String "decade", "#facade", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `white` (Triplet): Keyword only. The X, Y, Z values of the output white, in any scale: \
            (95.047, 100, 108.883) and (0.95047, 1, 1.08883) are the same white.
        `depth` (int | None, optional): The bit depth of the input RGB values, also passed to the transfer \
            function. None reads ints as 8-bit and leaves the transfer function its own default depth. \
            Defaults to None.
        `observer` (Observer): The observer of `white`. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3, \
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `sRGB`, `Rec709`, `Rec2020`, `PQ`, \
              `ROMM`, `ECI`, `SMPTE_240M` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`). The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        TupleTriplet: X, Y, Z

    ### References:
        - Bruce Lindbloom, the RGB to XYZ matrix: http://www.brucelindbloom.com/index.html?Eqn_RGB_XYZ_Matrix.html
        - Bruce Lindbloom, the chromatic adaptation equations: http://brucelindbloom.com/index.html?Eqn_ChromAdapt.html
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
        - The references of the color space's transfer function, in the `transfer_functions` package
    """
    _, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        observer=observer, color_space=color_space, adaptation=adaptation)
    # None reads ints as 8-bit and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        kwargs["depth"] = depth

    # Check color integrity. Values outside 0-1 are colors outside the gamut (see Gamut.KEEP).
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)

    # Convert to Linear RGB
    R, G, B = CS[color_space]["transfer function"](RGB, decode=True, output=RGBOut.NORMALIZED, **kwargs)

    # Published matrix of the color space, adapted to the white
    matrix = get_working_space_matrix_custom(color_space, white, observer, adaptation)

    X, Y, Z = ((R * matrix[i][0]) + (G * matrix[i][1]) + (B * matrix[i][2]) for i in range(3))
    return outputs.return_scale((X, Y, Z), output)


def XYZ_to_RGB(
    *XYZ: NumericColor,
    big_float: bool = True,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes XYZ color and returns its RGB values in any color space

    #### `XYZ_to_RGB_custom` does the same for a white given as X, Y, Z values instead of an illuminant.

    ### Args:
        `XYZ` (NumericColor): XYZ value in 3 consecutive int(0, 100), float(0, 100) or float(0, 1)  \
            or list/tuple containing the same
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `depth` (int | None, optional): The bit depth of the output RGB values, also passed to the transfer \
            function. None gives 8-bit output and leaves the transfer function its own default depth. \
            Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input XYZ color. Defaults to D65.
        `observer` (Observer, optional): The observer of the input XYZ color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3, \
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `sRGB`, `Rec709`, `Rec2020`, `PQ`, \
              `ROMM`, `ECI`, `SMPTE_240M` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If `gamut` isn't a Gamut member or `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the color space's range and a `HEX`, `HEXP` or \
            `ROUND` output. With `GamutMapping.EDGE_SEEKER`, for a color space it can't map into.

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - Bruce Lindbloom, the RGB to XYZ matrix: http://www.brucelindbloom.com/index.html?Eqn_RGB_XYZ_Matrix.html
        - Bruce Lindbloom, the chromatic adaptation equations: http://brucelindbloom.com/index.html?Eqn_ChromAdapt.html
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
        - The references of the color space's transfer function, in the `transfer_functions` package
        - The references of `GamutMapping`, for `Gamut.MAP`
    """
    # Refine arguments to be the correct type and form
    illuminant, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        illuminant=illuminant, observer=observer, color_space=color_space, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        kwargs["depth"] = depth

    # Check values integrity
    X, Y, Z = inputs.check_XYZ(XYZ, normalized=True, big_float=big_float)

    # Published matrix of the color space, adapted to the illuminant when needed
    matrix = get_working_space_matrix(color_space, illuminant, observer, adaptation, to_xyz=False)

    # Get the conversion matrix
    RGB = [(X * matrix[i][0]) + (Y * matrix[i][1]) + (Z * matrix[i][2]) for i in range(3)]
    # CLIP: out-of-gamut values below the color space's lowest linear value (0 for most) are raised
    # to it here, and the encoded values are clipped to 0-1 by apply_gamut, so linear values above 1
    # (the highlights of scene-referred spaces) are still encoded
    if gamut == Gamut.CLIP:
        lowest = CS[color_space].get("linear minimum", 0.0)
        RGB = [max(c, lowest) for c in RGB]

    # Apply gamma. MAP maps the linear values first.
    RGB = gamut_kernels.encode_linear_RGB(RGB, color_space, gamut, mapping, adaptation, **kwargs)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=8 if depth is None else depth)

    return outputs.return_RGB(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)


def XYZ_to_RGB_custom(
    *XYZ: NumericColor,
    white: Triplet,
    big_float: bool = True,
    depth: int | None = None,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes XYZ color for a white given as X, Y, Z values and returns its RGB values in any color space

    #### For a white that isn't an Illuminant member, such as a measured one. `white` always gives exactly \
        RGB white, so even the color space's own white is adapted from \
        (see `colorimetry.get_working_space_matrix_custom`).

    ### Args:
        `XYZ` (NumericColor): XYZ value in 3 consecutive int(0, 100), float(0, 100) or float(0, 1)  \
            or list/tuple containing the same
        `white` (Triplet): Keyword only. The X, Y, Z values of the input white, in any scale: \
            (95.047, 100, 108.883) and (0.95047, 1, 1.08883) are the same white.
        `big_float` (bool, optional): Whether the input XYZ values are floats in range 0-100. Defaults to True.
        `depth` (int | None, optional): The bit depth of the output RGB values, also passed to the transfer \
            function. None gives 8-bit output and leaves the transfer function its own default depth. \
            Defaults to None.
        `observer` (Observer, optional): The observer of `white`. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3, \
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * SRGB and DISPLAY_P3: `pure_gamma`
            * REC_601_525, REC_709 and REC_2020: `bt1886`, `LW`, `LB`
            * The color spaces with a power curve (the transfer functions `sRGB`, `Rec709`, `Rec2020`, `PQ`, \
              `ROMM`, `ECI`, `SMPTE_240M` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    RGB colors define 2° colorimetry, so 10° XYZ values are an estimate (ICC White Paper 55, see \
        `colorimetry.estimate_10_degrees`). The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If `gamut` isn't a Gamut member or `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the color space's range and a `HEX`, `HEXP` or \
            `ROUND` output. With `GamutMapping.EDGE_SEEKER`, for a color space it can't map into.

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - Bruce Lindbloom, the RGB to XYZ matrix: http://www.brucelindbloom.com/index.html?Eqn_RGB_XYZ_Matrix.html
        - Bruce Lindbloom, the chromatic adaptation equations: http://brucelindbloom.com/index.html?Eqn_ChromAdapt.html
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
        - The references of the color space's transfer function, in the `transfer_functions` package
        - The references of `GamutMapping`, for `Gamut.MAP`
    """
    # Refine arguments to be the correct type and form
    _, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        observer=observer, color_space=color_space, adaptation=adaptation)
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    # None gives 8-bit output and leaves the transfer function its own default depth
    if depth is not None:
        depth = inputs.check_depth(depth)
        kwargs["depth"] = depth

    # Check values integrity
    X, Y, Z = inputs.check_XYZ(XYZ, normalized=True, big_float=big_float)

    # Published matrix of the color space, adapted to the white
    matrix = get_working_space_matrix_custom(color_space, white, observer, adaptation, to_xyz=False)

    RGB = [(X * matrix[i][0]) + (Y * matrix[i][1]) + (Z * matrix[i][2]) for i in range(3)]
    # CLIP: out-of-gamut values below the color space's lowest linear value (0 for most) are raised
    # to it here, and the encoded values are clipped to 0-1 by apply_gamut, so linear values above 1
    # (the highlights of scene-referred spaces) are still encoded
    if gamut == Gamut.CLIP:
        lowest = CS[color_space].get("linear minimum", 0.0)
        RGB = [max(c, lowest) for c in RGB]

    # Apply gamma. MAP maps the linear values first.
    RGB = gamut_kernels.encode_linear_RGB(RGB, color_space, gamut, mapping, adaptation, **kwargs)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=8 if depth is None else depth)

    return outputs.return_RGB(RGB, depth=8 if depth is None else depth, normalized_input=True, clamp=False, output=output)


def RGB_to_RGB(
    *color: AnyColor,
    source: ColorSpace,
    target: ColorSpace,
    depth: int | None = None,
    target_depth: int | None = None,
    adaptation = Adaptation.BRADFORD,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    source_options: dict | None = None,
    target_options: dict | None = None,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts an RGB color from one color space to another, for example sRGB to Adobe RGB or \
        Rec. 709 to Rec. 2020

    #### The values are decoded with the source's transfer function, converted with one matrix from \
        the source's linear RGB to the target's (see `colorimetry.get_conversion_matrix`), and \
        encoded with the target's. With `settings.matrix_source` set to `PUBLISHED`, the matrix a \
        document prints for the pair is used when there is one, for example ITU-R BT.2087's from \
        Rec. 709 to Rec. 2020. It keeps its document's chromatic adaptation, whatever `adaptation` says.

    ### Args:
        `color` (AnyColor): String "decade", "#facade", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `source` (ColorSpace): The color space of the input values
        `target` (ColorSpace): The color space of the output values
        `depth` (int | None, optional): The bit depth of the input RGB values, also passed to the source's transfer \
            function. None reads ints as 8-bit and leaves the transfer function its own default depth. \
            Defaults to None.
        `target_depth` (int | None, optional): The bit depth of the output RGB values, also passed to the target's \
            transfer function. None uses `depth`. Defaults to None.
        `adaptation` (Adaptation, optional): The adaptation method from the source's white to the target's, also \
            used by `Gamut.MAP`. Defaults to BRADFORD.
        `gamut` (Gamut, optional): What a color outside the target's range gets, see `Gamut`. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `source_options` (dict | None, optional): The options of the source's transfer function, as for the \
            `kwargs` of `RGB_to_XYZ` (listed in the `ColorSpace` docstring). Defaults to None.
        `target_options` (dict | None, optional): The options of the target's transfer function, as for the \
            `kwargs` of `XYZ_to_RGB`. Defaults to None.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If an argument isn't a member of its enum, or a transfer function doesn't take an option

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - The references of `colorimetry.get_conversion_matrix`
        - The references of the two color spaces' transfer functions, in the `transfer_functions` package
        - The references of `GamutMapping`, for `Gamut.MAP`
    """
    _, _, source, adaptation, _ = colorimetry_kernels.check_colorimetry(color_space=source, adaptation=adaptation)
    target = colorimetry_kernels.check_colorimetry(color_space=target)[2]
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    # Copies, so the caller's dictionaries keep their contents
    source_options, target_options = dict(source_options or {}), dict(target_options or {})
    # None reads ints as 8-bit (and gives 8-bit output) and leaves the transfer functions their own default depths
    if depth is not None:
        depth = inputs.check_depth(depth)
        source_options["depth"] = depth
    target_depth = depth if target_depth is None else inputs.check_depth(target_depth)
    if target_depth is not None:
        target_options["depth"] = target_depth

    # Check color integrity. Values outside 0-1 are colors outside the gamut (see Gamut.KEEP).
    RGB = inputs.check_color(color, depth=8 if depth is None else depth, normalized=True, limits=None)
    linear = CS[source]["transfer function"](RGB, decode=True, output=RGBOut.NORMALIZED, **source_options)

    matrix = get_conversion_matrix(source, target, adaptation)
    RGB = [(linear[0] * matrix[i][0]) + (linear[1] * matrix[i][1]) + (linear[2] * matrix[i][2]) for i in range(3)]
    # CLIP raises values below the target's lowest linear value, as in XYZ_to_RGB
    if gamut == Gamut.CLIP:
        lowest = CS[target].get("linear minimum", 0.0)
        RGB = [max(c, lowest) for c in RGB]

    # Apply gamma. MAP maps the linear values first.
    RGB = gamut_kernels.encode_linear_RGB(RGB, target, gamut, mapping, adaptation, **target_options)
    out_depth = 8 if target_depth is None else target_depth
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=out_depth)
    return outputs.return_RGB(RGB, depth=out_depth, normalized_input=True, clamp=False, output=output)
