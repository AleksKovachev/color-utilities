"""Conversions between RGB and two hue models made for image analysis research: HCL (Sarifuddin and Missaoui) for \
    finding images by their colors, and IHLS (Hanbury and Serra) for image processing and analysis. For choosing \
    and changing colors, use the hue models of `hue_models` or OkLCh.
"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import degrees, inf, isfinite, radians

from ._internal import inputs, numeric, outputs
from ._kernels import gamut as gamut_kernels
from ._kernels import research_models as research_kernels
from .options import RGBOut, HueOut, Gamut, GamutMapping
from .settings import settings
from .types import AnyColor, HexOrTuple, HueTriplet, NumericColor, TupleTriplet

__all__ = ["RGB_to_HCL", "HCL_to_RGB", "RGB_to_IHLS", "IHLS_to_RGB"]


def RGB_to_HCL(
    *color: AnyColor,
    gamma: int | float = 3,
    Y0: int | float = 100,
    depth: int = 8,
    output = HueOut.DIRECT) -> TupleTriplet:
    """### Takes an RGB color and returns its HCL (Hue, Chroma, Luminance) representation \
        according to Sarifuddin and Missaoui (2005) method.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255 \
                or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `gamma` (int | float, optional): The paper's correction factor, which scales C and L up as the share \
            of white grows, 0 or more. Defaults to 3, the paper's value.
        `Y0` (int | float, optional): Divides `gamma`, above 0: only gamma / Y0 matters. Defaults to 100, \
            the paper's value.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format of H, see `HueOut`. C and L aren't scaled: their \
            range depends on `gamma` and `Y0`, and only `ROUND` rounds them. With the defaults and 8 bits, \
            C is up to 170 and L up to about 135.

    #### N/B: This is Sarifuddin & Missaoui's HCL, calculated directly from RGB. It isn't CIE LCh(uv) or \
        LCh(ab), the polar forms of CIELUV and CIELAB, which some libraries also call HCL.

    ### Returns:
        TupleTriplet: Hue (degrees), Chroma, Luminance

    ### Raises:
        TypeError: If `gamma` or `Y0` isn't an int or a float
        ValueError: If `gamma` is below 0, `Y0` isn't above 0, or gamma / Y0 is so large that C or L \
            overflows (from about 700 with 8 bits, a little less at higher depths)

    #### N/B : Don't compare the results with the colour science library! While the formula is the same, their return \
        value for Hue is in radians ~[-pi, pi] while this one is in degrees [0, 359]

    ### References:
        - https://en.wikipedia.org/wiki/HCL_color_space
        - https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
        - The author's code: https://www.mathworks.com/matlabcentral/fileexchange/133897-rgb2hcl
    """
    gamma, Y0 = inputs.check_numbers((gamma, Y0), 2, "gamma and Y0")
    inputs.check_limits((gamma,), ((0, inf),), ("gamma",))
    if Y0 <= 0:
        raise ValueError(f"Y0 must be above 0, got {Y0}!")

    # Check color integrity
    if output in {HueOut.NORMALIZED, HueOut.HALF_NORMALIZED}:
        R, G, B = inputs.check_color(color, depth=depth, normalized=True)
    else:
        R, G, B = inputs.check_color(color, depth=depth)

    H, C, L = research_kernels.RGB_to_HCL(R, G, B, gamma, Y0)
    # No source limits gamma, but floats do: a gray with an infinite Q gives inf * 0 = NaN for C
    if not (isfinite(C) and isfinite(L)):
        raise ValueError(f"gamma / Y0 = {gamma / Y0} is too large for this color: C or L overflows!")

    # 0-360 degrees like the other hue outputs: red 0, yellow 60, green 120, cyan 180, blue 240,
    # magenta 300 (the paper's figure 3-d). A tiny negative angle gives 360.0, which is 0.
    H = float(numeric.wrap_hue(degrees(H)))

    match output:
        case HueOut.ROUND:
            return numeric.round_half_up(H) % 360, numeric.round_half_up(C), numeric.round_half_up(L)
        case HueOut.NORMALIZED:
            return H/360, C, L
        case HueOut.HALF_NORMALIZED:
            return H, C, L
        case HueOut.DIRECT:
            return H, C, L
        case _:
            raise TypeError("Wrong output type!")


def HCL_to_RGB(
    *HCL: NumericColor,
    gamma: int | float = 3,
    Y0: int | float = 100,
    exact: bool = True,
    depth: int = 8,
    big_float: bool = True,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes an HCL color (Sarifuddin and Missaoui (2005) method) and returns its RGB representation.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HCL` (NumericColor): Hue, Chroma, Luminance either H in int range 0-359, CL range 0-255, \
                H in int range 0-359, CL float in range 0-1 or floats range 0-1 or a tuple/list with the same values.
        `gamma` (int | float, optional): The paper's correction factor, which scales C and L up as the share \
            of white grows, 0 or more. Defaults to 3, the paper's value.
        `Y0` (int | float, optional): Divides `gamma`, above 0: only gamma / Y0 matters. Defaults to 100, \
            the paper's value.
        `exact` (bool, optional): Whether to find Q exactly (RGB -> HCL -> RGB returns the same color to \
            within 1e-12). False uses the author's one-step estimate, which takes about 40% less time but is \
            off by up to 0.055 of an 8-bit code. Defaults to True.
        `depth` (int | float): The bit depth of the output RGB values, which also sets the scale of int (and \
            big float) C and L, as `RGB_to_HCL` gives them for the same depth. Defaults to 8-bit (range 0-255)
        `big_float` (bool, optional): Whether float C and L are in range 0-255 (and a float H in degrees) \
            rather than in range 0-1 (H too, when it's a float). Defaults to True.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: This is Sarifuddin & Missaoui's HCL, calculated directly from RGB. It isn't CIE LCh(uv) or \
        LCh(ab), the polar forms of CIELUV and CIELAB, which some libraries also call HCL.

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### Raises:
        TypeError: If `gamma` or `Y0` isn't an int or a float
        ValueError: If `gamma` is below 0, `Y0` isn't above 0, or gamma / Y0 is so large that Q overflows \
            (from about 700)

    ### References:
        - https://en.wikipedia.org/wiki/HCL_color_space
        - https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
        - The author's code: https://www.mathworks.com/matlabcentral/fileexchange/133902-hcl2rgb
    """
    gamma, Y0 = inputs.check_numbers((gamma, Y0), 2, "gamma and Y0")
    inputs.check_limits((gamma,), ((0, inf),), ("gamma",))
    if Y0 <= 0:
        raise ValueError(f"Y0 must be above 0, got {Y0}!")

    H, C, L = inputs.check_HCL(HCL, big_float=big_float, depth=depth)

    try:
        RGB = research_kernels.HCL_to_RGB(H, C, L, gamma, Y0, exact)
    except (OverflowError, ZeroDivisionError):
        raise ValueError(f"gamma / Y0 = {gamma / Y0} is too large for this color: Q overflows!") from None

    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, output=output)


def RGB_to_IHLS(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
    """### Takes an RGB color and returns its IHLS (Improved HLS: Hue, Luminance, Saturation) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either int in range 0-255 or \
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue (degrees), Luminance, Saturation

    #### N/B: The Hue differs from the one of HSL, HSV, HSI and the get_hue function by up to about 1.1 degrees, \
        so the rounded values differ for most colors.

    ### References:
        - https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
        - https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf
    """
    # Check color integrity
    R, G, B = inputs.check_color(color, normalized=True, depth=depth)
    H, Y, S = research_kernels.RGB_to_IHLS(R, G, B)

    return outputs.return_HSW((degrees(H), Y*100, S*100), output=output)


def IHLS_to_RGB(
    *HYS: NumericColor,
    depth: int = 8,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts IHLS (Improved HLS: Hue, Luminance, Saturation) values to RGB
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HYS` (NumericColor): Hue, Luminance, Saturation in either int range H 0-360, LS range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int, optional): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `gamut` (Gamut, optional): What to do with a combination outside the RGB range, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the RGB range and a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
        - https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf
    """
    depth = inputs.check_depth(depth)
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    # Check values integrity
    H, Y, S = inputs.check_HSW(HYS, output=HueOut.HALF_NORMALIZED)
    RGB = research_kernels.IHLS_to_RGB(radians(H), Y, S)
    # MAP takes the values as sRGB
    if gamut == Gamut.MAP:
        RGB = gamut_kernels.map_encoded_sRGB(RGB, mapping, settings.matrix_source)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=depth)
    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, clamp=False, output=output)
