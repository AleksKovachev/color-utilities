"""This is a collection of useful functions for working with colors"""
# pylint: disable=invalid-name
# converters is imported first: the modules import each other in a loop that only resolves when it
# starts at converters, color_utils or internal_helpers. The internal_helpers functions
# are internal, reachable as color_utilities.internal_helpers.
from color_utilities import (converters, transfer_functions, color_spaces, color_utils,
                             xyz_helpers, xyz_data, constants, types, color_class)
# The settings object takes the name of its module, so the module is reached under another name
from color_utilities import settings as settings_module
from color_utilities.converters import *
from color_utilities.transfer_functions import *
from color_utilities.color_spaces import *
from color_utilities.color_utils import *
from color_utilities.xyz_helpers import *
from color_utilities.xyz_data import *
from color_utilities.constants import *
from color_utilities.types import *
from color_utilities.settings import *
from color_utilities.color_class import *

__all__ = [
    *transfer_functions.__all__, *color_spaces.__all__, *color_utils.__all__,
    *converters.__all__, *xyz_helpers.__all__, *xyz_data.__all__,
    *constants.__all__, *types.__all__, *settings_module.__all__, *color_class.__all__,
    "HSV_to_HSI", "HSV_to_HSP", "HSL_to_HSI", "HSL_to_HSP", "HSI_to_HSV", "HSI_to_HSL",
    "HSI_to_HSP", "HSP_to_HSV", "HSP_to_HSL", "HSP_to_HSI", "RGB_to_Lab", "Lab_to_RGB",
    "RGB_to_LChab", "LChab_to_RGB", "RGB_to_Luv", "Luv_to_RGB", "RGB_to_LChuv", "LChuv_to_RGB",
    "RGB_to_Oklab", "Oklab_to_RGB", "RGB_to_OkLCh", "OkLCh_to_RGB",
    "RGB_to_Yxy", "Yxy_to_RGB", "sRGB_to_AdobeRGB", "AdobeRGB_to_sRGB"]
del settings_module

# TODOs:
# Make the CMYK calculations more accurate by converting through XYZ with ICC profiles of the inks and
#   paper (rendering intents, black point compensation)

#* Combo functions
def HSV_to_HSI(*HSV: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSV values to HSI

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Intensity
    """
    return RGB_to_HSI(HSV_to_RGB(*HSV, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSV_to_HSP(*HSV: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSV values to HSP

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Perceived brightness
    """
    return RGB_to_HSP(HSV_to_RGB(*HSV, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSL_to_HSI(*HSL: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSL values to HSI

    ### Args:
        `HSL` (NumericColor): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Intensity
    """
    return RGB_to_HSI(HSL_to_RGB(*HSL, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSL_to_HSP(*HSL: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSL values to HSP

    ### Args:
        `HSL` (NumericColor): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Perceived brightness
    """
    return RGB_to_HSP(HSL_to_RGB(*HSL, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSI_to_HSV(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSI values to HSV

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Value
    """
    return RGB_to_HSV(HSI_to_RGB(*HSI, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSI_to_HSL(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSI values to HSL

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Lightness
    """
    return RGB_to_HSL(HSI_to_RGB(*HSI, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSI_to_HSP(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSI values to HSP

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Perceived brightness
    """
    return RGB_to_HSP(HSI_to_RGB(*HSI, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSP_to_HSV(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSP values to HSV

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Value
    """
    return RGB_to_HSV(HSP_to_RGB(*HSP, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSP_to_HSL(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSP values to HSL

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Lightness
    """
    return RGB_to_HSL(HSP_to_RGB(*HSP, output=RGBOut.NORMALIZED), depth=8, output=output)


def HSP_to_HSI(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSP values to HSI

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Intensity
    """
    return RGB_to_HSI(HSP_to_RGB(*HSP, output=RGBOut.NORMALIZED), depth=8, output=output)


def RGB_to_Lab(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its CIE L*ab values

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the output L*ab color. Defaults to ICC_D50, \
            the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (Observer, optional): The observer of the output L*ab. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`.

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
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `xyz_helpers.estimate_10_degrees`).

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        TupleTriplet: L* > 0 (white=100, more for brighter colors), a* and b* with no fixed range

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    white = {"illuminant": illuminant, "observer": observer, "adaptation": adaptation}
    xyz_val = RGB_to_XYZ(*color, depth=depth, color_space=color_space, output=ScaleOut.DIRECT, **white, **kwargs)
    return XYZ_to_Lab(
        xyz_val, xyz_illuminant=illuminant, lab_illuminant=illuminant, observer=observer, adaptation=adaptation, output=output)


def Lab_to_RGB(
    *LAB: NumericColor,
    depth: int | None = None,
    illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes CIE L*ab color and returns its RGB values in any color space

    ### Args:
        `LAB` (NumericColor): L*ab color in 3 consecutive int or float values, L* > 0 (white=100), \
            a* and b* with no fixed range, or list/tuple containing the same values
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input L*ab color. Defaults to ICC_D50, \
            the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (Observer, optional): The observer of the input L*ab. Defaults to DEG_2.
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
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `xyz_helpers.estimate_10_degrees`).

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    # The L*a*b* values are relative to the white of `illuminant`, so decode them with that white
    white = {"observer": observer, "adaptation": adaptation}
    xyz_val = Lab_to_XYZ(*LAB, lab_illuminant=illuminant, xyz_illuminant=illuminant, **white)
    return XYZ_to_RGB(xyz_val, depth=depth, illuminant=illuminant, color_space=color_space, gamut=gamut,
                      mapping=mapping, output=output, **white, **kwargs)


def RGB_to_LChab(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its CIE LCh(ab) values (lightness, chroma, hue)

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the output LCh color. Defaults to ICC_D50, \
            as in `RGB_to_Lab`.
        `observer` (Observer, optional): The observer of the output LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`. `ROUND` gives the hue in range 0-359.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        TupleTriplet: L* (white=100), C*ab (0 or more) and hab in degrees (0-360, 360 excluded). See `Lab_to_LChab`.
    """
    white = {"illuminant": illuminant, "observer": observer, "adaptation": adaptation}
    lab = RGB_to_Lab(*color, depth=depth, color_space=color_space, output=LStarOut.DIRECT, **white, **kwargs)
    return Lab_to_LChab(lab, output=output)


def LChab_to_RGB(
    *LCH: NumericColor,
    depth: int | None = None,
    illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes a CIE LCh(ab) color and returns its RGB values in any color space

    ### Args:
        `LCH` (NumericColor): L*, C*ab and hab in 3 consecutive int or float values, or list/tuple containing \
            the same: L* 0 or more (white=100), C*ab 0 or more, and hab in degrees (any angle)
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input LCh color. Defaults to ICC_D50, \
            as in `Lab_to_RGB`.
        `observer` (Observer, optional): The observer of the input LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    lab = LChab_to_Lab(*LCH, output=LStarOut.DIRECT)
    return Lab_to_RGB(lab, depth=depth, illuminant=illuminant, observer=observer, adaptation=adaptation,
                      color_space=color_space, gamut=gamut, mapping=mapping, output=output, **kwargs)


def RGB_to_Luv(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its CIE L*u*v* (CIELUV) values

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the output L*u*v* color. Defaults to D65.
        `observer` (Observer, optional): The observer of the output L*u*v* color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        TupleTriplet: L* (white=100), u* and v* with no fixed range. See `XYZ_to_Luv`.
    """
    white = {"illuminant": illuminant, "observer": observer, "adaptation": adaptation}
    xyz_val = RGB_to_XYZ(*color, depth=depth, color_space=color_space, output=ScaleOut.DIRECT, **white, **kwargs)
    return XYZ_to_Luv(xyz_val, xyz_illuminant=illuminant, luv_illuminant=illuminant, observer=observer,
                      adaptation=adaptation, output=output)


def Luv_to_RGB(
    *LUV: NumericColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes a CIE L*u*v* (CIELUV) color and returns its RGB values in any color space

    ### Args:
        `LUV` (NumericColor): L*u*v* color in 3 consecutive int or float values, L* 0 or more (white=100), \
            u* and v* with no fixed range, or list/tuple containing the same values
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input L*u*v* color. Defaults to D65.
        `observer` (Observer, optional): The observer of the input L*u*v* color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # The L*u*v* values are relative to the white of `illuminant`, so decode them with that white
    white = {"observer": observer, "adaptation": adaptation}
    xyz_val = Luv_to_XYZ(*LUV, luv_illuminant=illuminant, xyz_illuminant=illuminant, **white)
    return XYZ_to_RGB(xyz_val, depth=depth, illuminant=illuminant, color_space=color_space, gamut=gamut,
                      mapping=mapping, output=output, **white, **kwargs)


def RGB_to_LChuv(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LStarOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its CIE LCh(uv) values (lightness, chroma, hue)

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the output LCh color. Defaults to D65, \
            as in `RGB_to_Luv`.
        `observer` (Observer, optional): The observer of the output LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LStarOut, optional): The output format, see `LStarOut`. `ROUND` gives the hue in range 0-359.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        TupleTriplet: L* (white=100), C*uv (0 or more) and huv in degrees (0-360, 360 excluded). See `Luv_to_LChuv`.
    """
    white = {"illuminant": illuminant, "observer": observer, "adaptation": adaptation}
    luv = RGB_to_Luv(*color, depth=depth, color_space=color_space, output=LStarOut.DIRECT, **white, **kwargs)
    return Luv_to_LChuv(luv, output=output)


def LChuv_to_RGB(
    *LCH: NumericColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes a CIE LCh(uv) color and returns its RGB values in any color space

    ### Args:
        `LCH` (NumericColor): L*, C*uv and huv in 3 consecutive int or float values, or list/tuple containing \
            the same: L* 0 or more (white=100), C*uv 0 or more, and huv in degrees (any angle)
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input LCh color. Defaults to D65, \
            as in `Luv_to_RGB`.
        `observer` (Observer, optional): The observer of the input LCh color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    luv = LChuv_to_Luv(*LCH, output=LStarOut.DIRECT)
    return Luv_to_RGB(luv, depth=depth, illuminant=illuminant, observer=observer, adaptation=adaptation,
                      color_space=color_space, gamut=gamut, mapping=mapping, output=output, **kwargs)


def RGB_to_Oklab(
    *color: AnyColor,
    depth: int | None = None,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its Oklab values

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `adaptation` (Adaptation): The adaptation method from the color space's white to Oklab's white \
            (`Illuminant.CSS_D65`). For the D65 color spaces, it only bridges the rounding of D65's values. \
            Defaults to BRADFORD.
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        TupleTriplet: L, a, b as floats: L is 0 at black and 1 at white. See `XYZ_to_Oklab`.
    """
    # Oklab is relative to CSS_D65 and the 2° observer
    white = {"illuminant": Illuminant.CSS_D65, "observer": Observer.DEG_2, "adaptation": adaptation}
    xyz_val = RGB_to_XYZ(*color, depth=depth, color_space=color_space, output=ScaleOut.NORMALIZED, **white, **kwargs)
    return XYZ_to_Oklab(xyz_val, big_float=False, xyz_illuminant=Illuminant.CSS_D65, adaptation=adaptation)


def Oklab_to_RGB(
    *OKLAB: NumericColor,
    depth: int | None = None,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes an Oklab color and returns its RGB values in any color space

    ### Args:
        `OKLAB` (NumericColor): L, a, b in 3 consecutive int or float values, or list/tuple containing the same: \
            L 0 or more (0 at black, 1 at white), a and b with no fixed range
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
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    white = {"illuminant": Illuminant.CSS_D65, "observer": Observer.DEG_2, "adaptation": adaptation}
    xyz_val = Oklab_to_XYZ(*OKLAB, xyz_illuminant=Illuminant.CSS_D65, adaptation=adaptation, output=ScaleOut.NORMALIZED)
    return XYZ_to_RGB(xyz_val, big_float=False, depth=depth, color_space=color_space, gamut=gamut, mapping=mapping,
                      output=output, **white, **kwargs)


def RGB_to_OkLCh(
    *color: AnyColor,
    depth: int | None = None,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its OkLCh values (lightness, chroma, hue)

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `adaptation` (Adaptation): The adaptation method from the color space's white to Oklab's white \
            (`Illuminant.CSS_D65`). For the D65 color spaces, it only bridges the rounding of D65's values. \
            Defaults to BRADFORD.
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        TupleTriplet: L, C, h as floats: L is 0 at black and 1 at white, h in degrees. See `Oklab_to_OkLCh`.
    """
    oklab = RGB_to_Oklab(*color, depth=depth, adaptation=adaptation, color_space=color_space, **kwargs)
    return Oklab_to_OkLCh(oklab)


def OkLCh_to_RGB(
    *OKLCH: NumericColor,
    depth: int | None = None,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes an OkLCh color and returns its RGB values in any color space

    ### Args:
        `OKLCH` (NumericColor): L, C and h in 3 consecutive int or float values, or list/tuple containing the \
            same: L 0 or more (0 at black, 1 at white), C 0 or more, and h in degrees (any angle)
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
        `kwargs`: The options of the color space's transfer function, listed in the `ColorSpace` docstring

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    oklab = OkLCh_to_Oklab(*OKLCH)
    return Oklab_to_RGB(oklab, depth=depth, adaptation=adaptation, color_space=color_space, gamut=gamut,
                        mapping=mapping, output=output, **kwargs)


def RGB_to_Yxy(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = ScaleOut.DIRECT,
    **kwargs) -> YxyTriplet:
    """### Takes an RGB color in any color space and returns its Yxy values (where Y is Luminance)

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `RGB_to_XYZ`. \
            None reads ints as 8-bit. Defaults to None.
        `illuminant` (Illuminant): The illuminant for the output Yxy values. Defaults to D65.
        `observer` (Observer): The observer of the output Yxy values. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD.
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (ScaleOut, optional): The output format of Y, see `ScaleOut`. The scale is 0-100. \
            x and y are always in range 0-1, and aren't rounded.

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
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `xyz_helpers.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        YxyTriplet: Y, x, y

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    white = {"illuminant": illuminant, "observer": observer}
    xyz_ = RGB_to_XYZ(*color, depth=depth, adaptation=adaptation, color_space=color_space,
                      output=ScaleOut.NORMALIZED, **white, **kwargs)
    return XYZ_to_Yxy(xyz_, big_float=False, output=output, **white)


def Yxy_to_RGB(
    *Yxy: NumericColor,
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
    """### Takes a Yxy color and returns its RGB values in any color space

    ### Args:
        `Yxy` (NumericColor): Y as an int(0, 100), float(0, 100) or float(0, 1), and x, y in range 0-1, \
            in 3 consecutive values or a list/tuple containing the same
        `big_float` (bool, optional): Whether a float Y is on the 0-100 scale (an int Y always is). Defaults to True.
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `XYZ_to_RGB`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input Yxy color. Defaults to D65.
        `observer` (Observer, optional): The observer of the input Yxy color. Defaults to DEG_2.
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
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see \
        `xyz_helpers.estimate_10_degrees`).

    The adaptation methods are described in the Adaptation enum.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - ICC White Paper 55, the 10° estimate: \
            https://color.org/whitepapers/ICC_White_Paper_55_Profiling_with_D65_+_10deg.pdf
    """
    xyz_val = Yxy_to_XYZ(*Yxy, big_float=big_float, output=ScaleOut.NORMALIZED)
    return XYZ_to_RGB(
        xyz_val,
        big_float=False,
        depth=depth,
        illuminant=illuminant,
        observer=observer,
        adaptation=adaptation,
        color_space=color_space,
        gamut=gamut,
        mapping=mapping,
        output=output,
        **kwargs)


def sRGB_to_AdobeRGB(
    *color: AnyColor,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes an sRGB color and returns its Adobe RGB representation

    ### Args:
        `color` (AnyColor): String "decade", "#facade", consecutive values either int in range 0-255 or \
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `gamut` (Gamut, optional): What a color outside the Adobe RGB range gets, see `Gamut`. Some sRGB \
            colors are just outside it (red has G = -0.000076), so `KEEP` with a float output keeps \
            sRGB -> Adobe RGB -> sRGB exact. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # Both color spaces have the D65 white, so no adaptation takes place
    white = {"illuminant": Illuminant.D65, "observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
    xyz_val = RGB_to_XYZ(*color, depth=8, color_space=ColorSpace.SRGB, output=ScaleOut.NORMALIZED, **white)
    return XYZ_to_RGB(xyz_val, big_float=False, color_space=ColorSpace.ADOBE_RGB, gamut=gamut, mapping=mapping,
                      output=output, **white)


def AdobeRGB_to_sRGB(
    *color: AnyColor,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes an Adobe RGB color and returns its sRGB representation

    ### Args:
        `color` (AnyColor): String "add1c7", "#effec7", consecutive values either int in range 0-255 or \
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `gamut` (Gamut, optional): What a color outside the sRGB range gets, see `Gamut`. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # Both color spaces have the D65 white, so no adaptation takes place
    white = {"illuminant": Illuminant.D65, "observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
    xyz_val = RGB_to_XYZ(*color, color_space=ColorSpace.ADOBE_RGB, output=ScaleOut.NORMALIZED, **white)
    return XYZ_to_RGB(xyz_val, big_float=False, depth=8, color_space=ColorSpace.SRGB, gamut=gamut, mapping=mapping,
                      output=output, **white)
