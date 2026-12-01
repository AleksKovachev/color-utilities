"""This is a collection of useful functions for working with colors"""
# converters is imported first: the modules import each other in a loop that only resolves when it
# starts at converters, color_utils, additionals or internal_helpers. The internal_helpers functions
# are internal, reachable as color_utilities.internal_helpers.
from color_utilities import (converters, transfer_functions, color_spaces, color_utils, additionals,
                             xyz_helpers, xyz_data, constants, types)
from color_utilities.converters import *
from color_utilities.transfer_functions import *
from color_utilities.color_spaces import *
from color_utilities.color_utils import *
from color_utilities.additionals import *
from color_utilities.xyz_helpers import *
from color_utilities.xyz_data import *
from color_utilities.constants import *
from color_utilities.types import *

__all__ = [
    *transfer_functions.__all__, *color_spaces.__all__, *color_utils.__all__,
    *additionals.__all__, *converters.__all__, *xyz_helpers.__all__, *xyz_data.__all__,
    *constants.__all__, *types.__all__,
    "hsv_to_hsi", "hsv_to_hsp", "hsl_to_hsi", "hsl_to_hsp", "hsi_to_hsv", "hsi_to_hsl",
    "hsi_to_hsp", "hsp_to_hsv", "hsp_to_hsl", "hsp_to_hsi", "rgb_to_lab", "lab_to_rgb",
    "rgb_to_yxy", "yxy_to_rgb", "srgb_to_adobe_rgb", "adobe_rgb_to_srgb"]

# TODOs:
# Include all illuminants from additionals.py in the code.
# Make the CMYK calculations more accurate by going through XYZ values
# Add YCbCr, CIE HCLab and the other one
# Try PyTest. Do Unit Tests

#* Combo functions
def hsv_to_hsi(*HSV: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSV values to HSI

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Intensity
    """
    return rgb_to_hsi(hsv_to_rgb(*HSV, output=RGBOut.NORMALIZED), depth=8, output=output)


def hsv_to_hsp(*HSV: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSV values to HSP

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Perceived brightness
    """
    return rgb_to_hsp(hsv_to_rgb(*HSV, output=RGBOut.NORMALIZED), depth=8, output=output)


def hsl_to_hsi(*HSL: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSL values to HSI

    ### Args:
        `HSL` (NumericColor): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Intensity
    """
    return rgb_to_hsi(hsl_to_rgb(*HSL, output=RGBOut.NORMALIZED), depth=8, output=output)


def hsl_to_hsp(*HSL: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSL values to HSP

    ### Args:
        `HSL` (NumericColor): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Perceived brightness
    """
    return rgb_to_hsp(hsl_to_rgb(*HSL, output=RGBOut.NORMALIZED), depth=8, output=output)


def hsi_to_hsv(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSI values to HSV

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Value
    """
    return rgb_to_hsv(hsi_to_rgb(*HSI, output=RGBOut.NORMALIZED), depth=8, output=output)


def hsi_to_hsl(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSI values to HSL

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Lightness
    """
    return rgb_to_hsl(hsi_to_rgb(*HSI, output=RGBOut.NORMALIZED), depth=8, output=output)


def hsi_to_hsp(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSI values to HSP

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Perceived brightness
    """
    return rgb_to_hsp(hsi_to_rgb(*HSI, output=RGBOut.NORMALIZED), depth=8, output=output)


def hsp_to_hsv(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSP values to HSV

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Value
    """
    return rgb_to_hsv(hsp_to_rgb(*HSP, output=RGBOut.NORMALIZED), depth=8, output=output)


def hsp_to_hsl(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSP values to HSL

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Lightness
    """
    return rgb_to_hsl(hsp_to_rgb(*HSP, output=RGBOut.NORMALIZED), depth=8, output=output)


def hsp_to_hsi(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet:
    """### Convert HSP values to HSI

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue, Saturation, Intensity
    """
    return rgb_to_hsi(hsp_to_rgb(*HSP, output=RGBOut.NORMALIZED), depth=8, output=output)


def rgb_to_lab(
    *color: AnyColor,
    depth: int | None = None,
    illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    output = LabOut.DIRECT,
    **kwargs) -> TupleTriplet:
    """### Takes an RGB color in any color space and returns its CIE L*ab values

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `rgb_to_xyz`. \
            None reads ints as 8-bit. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the output L*ab color. Defaults to ICC_D50, \
            the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (Observer, optional): The observer of the output L*ab. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The color space of the input R, G, B values. Defaults to SRGB.
        `output` (LabOut, optional): The output format, see `LabOut`.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3,
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * The color spaces with a power curve (the transfer functions `srgb`, `rec709`, `rec2020`, `pq`,
              `romm`, `eci`, `smpte240m` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see
    `xyz_helpers.estimate_10_degrees`).

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        TupleTriplet: L in range(0, 100), a* and b* with no fixed range
    """
    white = {"illuminant": illuminant, "observer": observer, "adaptation": adaptation}
    xyz_val = rgb_to_xyz(*color, depth=depth, color_space=color_space, output=ScaleOut.DIRECT, **white, **kwargs)
    return xyz_to_lab(
        xyz_val, xyz_illuminant=illuminant, lab_illuminant=illuminant, observer=observer, adaptation=adaptation, output=output)


def lab_to_rgb(
    *LAB: NumericColor,
    depth: int | None = None,
    illuminant = Illuminant.ICC_D50,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes CIE L*ab color and returns its RGB values in any color space

    ### Args:
        `LAB` (NumericColor): L*ab color in 3 consecutive int or float values in range
            L* (0, 100), a* and b* (no fixed range) or list/tuple containing the same values
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `xyz_to_rgb`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input L*ab color. Defaults to ICC_D50, \
            the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (Observer, optional): The observer of the input L*ab. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3,
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * The color spaces with a power curve (the transfer functions `srgb`, `rec709`, `rec2020`, `pq`,
              `romm`, `eci`, `smpte240m` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see
    `xyz_helpers.estimate_10_degrees`).

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # The L*a*b* values are relative to the white of `illuminant`, so decode them with that white
    white = {"observer": observer, "adaptation": adaptation}
    xyz_val = lab_to_xyz(*LAB, lab_illuminant=illuminant, xyz_illuminant=illuminant, **white)
    return xyz_to_rgb(xyz_val, depth=depth, illuminant=illuminant, color_space=color_space, gamut=gamut,
                      output=output, **white, **kwargs)


def rgb_to_yxy(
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
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `depth` (int | None, optional): The bit depth of the input RGB values, as in `rgb_to_xyz`. \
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
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3,
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * The color spaces with a power curve (the transfer functions `srgb`, `rec709`, `rec2020`, `pq`,
              `romm`, `eci`, `smpte240m` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see
    `xyz_helpers.estimate_10_degrees`).

    ### Available adaptation matrices (Adaptation members):
        * XYZ_SCALING
        * BRADFORD      >>> The default. Recommended by the ICC.
        * VON_KRIES
        * FAIRCHILD
        * CAT02
        * SHARP
        * CMCCAT2000
        * CAT02_BRILL2008
        * CAT16
        * BIANCO2010
        * PC_BIANCO2010
        * HUNT_POINTER_ESTEVEZ

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        YxyTriplet: Y, x, y
    """
    white = {"illuminant": illuminant, "observer": observer}
    xyz_ = rgb_to_xyz(*color, depth=depth, adaptation=adaptation, color_space=color_space,
                      output=ScaleOut.NORMALIZED, **white, **kwargs)
    return xyz_to_yxy(xyz_, big_float=False, output=output, **white)


def yxy_to_rgb(
    *Yxy: NumericColor,
    big_float: bool = True,
    depth: int | None = None,
    illuminant = Illuminant.D65,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    color_space = ColorSpace.SRGB,
    gamut = Gamut.CLIP,
    output = RGBOut.ROUND,
    **kwargs) -> HexOrTuple:
    """### Takes a Yxy color and returns its RGB values in any color space

    ### Args:
        `Yxy` (NumericColor): Y as an int(0, 100), float(0, 100) or float(0, 1), and x, y in range 0-1,
            in 3 consecutive values or a list/tuple containing the same
        `big_float` (bool, optional): Whether a float Y is in range 0-100 (an int Y always is). Defaults to True.
        `depth` (int | None, optional): The bit depth of the output RGB values, as in `xyz_to_rgb`. \
            None gives 8-bit output. Defaults to None.
        `illuminant` (Illuminant, optional): The illuminant of the input Yxy color. Defaults to D65.
        `observer` (Observer, optional): The observer of the input Yxy color. Defaults to DEG_2.
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (ColorSpace, optional): The target color space of the RGB color. Defaults to SRGB.
        `gamut` (Gamut, optional): What a color outside the color space's range gets, see `Gamut`. \
            Defaults to CLIP.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

        `kwargs`: The options of the color space's transfer function, described in the \
            `ColorSpace` docstring. An option the transfer function doesn't take raises a \
            TypeError. Only these color spaces have options:
            * ARRI_WIDE_GAMUT_3: `EI`, `firmware`, `linear`
            * F_GAMUT, N_GAMUT, S_GAMUT, S_GAMUT3, S_GAMUT3_CINE, VENICE_S_GAMUT3,
              VENICE_S_GAMUT3_CINE and V_GAMUT: `reflection`, `norm_range`
            * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4: `black_offset`
            * REDWIDEGAMUTRGB: `method`
            * FILMLIGHT_E_GAMUT: `w`, `g`, `o`
            * RIMM: `exposure`
            * ERIMM: `exp_min`, `exp_max`
            * The color spaces with a power curve (the transfer functions `srgb`, `rec709`, `rec2020`, `pq`,
              `romm`, `eci`, `smpte240m` and `gamma_function`): `negatives`, for `Gamut.KEEP`

    The illuminants and observers are described in the Illuminant and Observer enums.
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see
    `xyz_helpers.estimate_10_degrees`).

    ### Available adaptation matrices (Adaptation members):
        * XYZ_SCALING
        * BRADFORD      >>> The default. Recommended by the ICC.
        * VON_KRIES
        * FAIRCHILD
        * CAT02
        * SHARP
        * CMCCAT2000
        * CAT02_BRILL2008
        * CAT16
        * BIANCO2010
        * PC_BIANCO2010
        * HUNT_POINTER_ESTEVEZ

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    xyz_val = yxy_to_xyz(*Yxy, big_float=big_float, output=ScaleOut.NORMALIZED)
    return xyz_to_rgb(
        xyz_val,
        big_float=False,
        depth=depth,
        illuminant=illuminant,
        observer=observer,
        adaptation=adaptation,
        color_space=color_space,
        gamut=gamut,
        output=output,
        **kwargs)


def srgb_to_adobe_rgb(*color: AnyColor, gamut = Gamut.CLIP, output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes an sRGB color and returns its Adobe RGB representation

    ### Args:
        `color` (AnyColor): String "decade", "#facade", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `gamut` (Gamut, optional): What a color outside the Adobe RGB range gets, see `Gamut`. Some sRGB \
            colors are just outside it (red has G = -0.000076), so `KEEP` with a float output keeps \
            sRGB -> Adobe RGB -> sRGB exact. Defaults to CLIP.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # Both color spaces have the D65 white, so no adaptation takes place
    white = {"illuminant": Illuminant.D65, "observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
    xyz_val = srgb_to_xyz(*color, output=ScaleOut.NORMALIZED, **white)
    return xyz_to_rgb(
        xyz_val, big_float=False, color_space=ColorSpace.ADOBE_RGB, gamut=gamut, output=output, **white)


def adobe_rgb_to_srgb(*color: AnyColor, gamut = Gamut.CLIP, output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes an Adobe RGB color and returns its sRGB representation

    ### Args:
        `color` (AnyColor): String "add1c7", "#effec7", consecutive values either int in range 0-255 or
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `gamut` (Gamut, optional): What a color outside the sRGB range gets, see `Gamut`. Defaults to CLIP.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: Red, Green, Blue
    """
    # Both color spaces have the D65 white, so no adaptation takes place
    white = {"illuminant": Illuminant.D65, "observer": Observer.DEG_2, "adaptation": Adaptation.BRADFORD}
    xyz_val = rgb_to_xyz(*color, color_space=ColorSpace.ADOBE_RGB, output=ScaleOut.NORMALIZED, **white)
    return xyz_to_srgb(xyz_val, big_float=False, gamut=gamut, output=output, **white)
