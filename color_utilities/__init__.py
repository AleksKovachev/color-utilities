"""This is a collection of useful functions for working with colors"""
from color_utilities.internal_helpers import *
from color_utilities.transfer_functions import *
from color_utilities.color_spaces import color_spaces
from color_utilities.color_utils import *
from color_utilities.additionals import (ILLUMINANT_WHITEPOINTS, T4200K, T6800K, wp_4200K, wp_6800K,
                                        COLOR_SPACE_MATRICES, color_space_props, LIGHT_SOURCES)
from color_utilities.converters import *
from color_utilities.xyz import *
from color_utilities.constants import *
from color_utilities.types import *

# TODOs:
# Include all illuminants from additionals.py in the code.
# Make xyz_to_rgb and rgb_to_xyz functions work with any color depth
# Make the CMYK calculations more accurate by going through XYZ values
# Add YCbCr, CIE HCLab and the other one
# Try PyTest. Do Unit Tests

#* Combo functions
def hsv_to_hsi(*HSV, output: HueOut = HueOut.ROUND):
    """### Convert HSV values to HSI
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSV` (int | float | tuple | list): Hue, Saturation, Intensity either H in int range 0-359, SV range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (str, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, I) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, I) where the values are H in range 0-359, SI in range 0-1
        *     round returns a tuple(H, S, I) where the values are integers. H in range 0-359, SI in range 0-100
        *     direct returns a tuple(H, S, I) where the values are floats. H in range 0-359, SI in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueOut: Hue, Saturation, Intensity
    """
    return rgb_to_hsi(hsv_to_rgb(*HSV, output=RGBOut.NORMALIZED), depth=8, output=output)


def hsv_to_hsp(*HSV, depth: int = 8, output: HueOut = HueOut.ROUND):
    """### Convert HSV values to HSI
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (int | float | tuple | list): Hue, Saturation, Intensity either H in int range 0-359, SV range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (str, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, P) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, P) where the values are H in range 0-359, SP in range 0-1
        *     round returns a tuple(H, S, P) where the values are integers. H in range 0-359, SP in range 0-100
        *     direct returns a tuple(H, S, P) where the values are floats. H in range 0-359, SP in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueOut: Hue, Saturation, Perceived brightness
    """
    return rgb_to_hsp(hsv_to_rgb(*HSV, output=RGBOut.NORMALIZED), depth=depth, output=output)


def hsl_to_hsi(*HSL, depth: int = 8, output: HueOut = HueOut.ROUND):
    """### Convert HSL values to HSI
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (int | float | tuple | list): Hue, Saturation, Intensity either H in int range 0-359, SL range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (str, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, I) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, I) where the values are H in range 0-359, SI in range 0-1
        *     round returns a tuple(H, S, I) where the values are integers. H in range 0-359, SI in range 0-100
        *     direct returns a tuple(H, S, I) where the values are floats. H in range 0-359, SI in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueOut: Hue, Saturation, Intensity
    """
    return rgb_to_hsi(hsl_to_rgb(*HSL, output=RGBOut.NORMALIZED), depth=depth, output=output)


def hsl_to_hsp(*HSL, depth: int = 8, output: HueOut = HueOut.ROUND):
    """### Convert HSV values to HSI
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (int | float | tuple | list): Hue, Saturation, Intensity either H in int range 0-359, SL range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (str, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, P) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, P) where the values are H in range 0-359, SP in range 0-1
        *     round returns a tuple(H, S, P) where the values are integers. H in range 0-359, SP in range 0-100
        *     direct returns a tuple(H, S, P) where the values are floats. H in range 0-359, SP in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueOut: Hue, Saturation, Perceived brightness
    """
    return rgb_to_hsp(hsl_to_rgb(*HSL, output=RGBOut.NORMALIZED), depth=depth, output=output)


def hsi_to_hsv(*HSI, output: HueOut = HueOut.ROUND) -> Color_out_hsw:
    """### Convert HSI values to HSV
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (int | float | tuple | list): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (str, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, V) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, V) where the values are H in range 0-359, SV in range 0-1
        *     round returns a tuple(H, S, V) where the values are integers. H in range 0-359, SV in range 0-100
        *     direct returns a tuple(H, S, V) where the values are floats. H in range 0-359, SV in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueOut: Hue, Saturation, Value
    """
    return rgb_to_hsv(hsi_to_rgb(*HSI, output=RGBOut.NORMALIZED), depth=8, output=output)


def hsi_to_hsl(*HSI, depth: int = 8, output: HueOut = HueOut.ROUND):
    """### Convert HSI values to HSL
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (int | float | tuple | list): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (str, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, L) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, L) where the values are H in range 0-359, SL in range 0-1
        *     round returns a tuple(H, S, L) where the values are integers. H in range 0-359, SL in range 0-100
        *     direct returns a tuple(H, S, L) where the values are floats. H in range 0-359, SL in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueOut: Hue, Saturation, Lightneses
    """
    return rgb_to_hsl(hsi_to_rgb(*HSI, output=RGBOut.NORMALIZED), depth=depth, output=output)


def hsi_to_hsp(*HSI, depth: int = 8, output: HueOut = HueOut.ROUND):
    """### Convert HSI values to HSL
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (int | float | tuple | list): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (str, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, P) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, P) where the values are H in range 0-359, SP in range 0-1
        *     round returns a tuple(H, S, P) where the values are integers. H in range 0-359, SP in range 0-100
        *     direct returns a tuple(H, S, P) where the values are floats. H in range 0-359, SP in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueOut: Hue, Saturation, Perceived brightness
    """
    return rgb_to_hsp(hsi_to_rgb(*HSI, output=RGBOut.NORMALIZED), depth=depth, output=output)


def hsp_to_hsv(*HSP, depth: int = 8, output: HueOut = HueOut.ROUND):
    """### Convert HSP values to HSV
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (int | float | tuple | list): Hue, Saturation, Intensity either H in int range 0-359, SP range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (str, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, V) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, V) where the values are H in range 0-359, SV in range 0-1
        *     round returns a tuple(H, S, V) where the values are integers. H in range 0-359, SV in range 0-100
        *     direct returns a tuple(H, S, V) where the values are floats. H in range 0-359, SV in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueOut: Hue, Saturation, Value
    """
    return rgb_to_hsv(hsp_to_rgb(*HSP, output=RGBOut.NORMALIZED), depth=depth, output=output)


def hsp_to_hsl(*HSP, depth: int = 8, output: HueOut = HueOut.ROUND):
    """### Convert HSI values to HSL
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (int | float | tuple | list): Hue, Saturation, Intensity either H in int range 0-359, SP range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (str, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, L) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, L) where the values are H in range 0-359, SL in range 0-1
        *     round returns a tuple(H, S, L) where the values are integers. H in range 0-359, SL in range 0-100
        *     direct returns a tuple(H, S, L) where the values are floats. H in range 0-359, SL in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueOut: Hue, Saturation, Lightneses
    """
    return rgb_to_hsl(hsp_to_rgb(*HSP, output=RGBOut.NORMALIZED), depth=depth, output=output)


def hsp_to_hsi(*HSP, depth: int = 8, output: HueOut = HueOut.ROUND):
    """### Convert HSP values to HSI
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HSI` (int | float | tuple | list): Hue, Saturation, Intensity either H in int range 0-359, SP range 0-100
                                    or float range 0-1 or a tuple/list with the same values
        `output` (str, optional): Either "normalized", "half-normalized", "round" or "direct"
        *     normalized returns a tuple(H, S, I) where the values are floats in range 0-1
        *     half-normalized returns a tuple(H, S, I) where the values are H in range 0-359, SI in range 0-1
        *     round returns a tuple(H, S, I) where the values are integers. H in range 0-359, SI in range 0-100
        *     direct returns a tuple(H, S, I) where the values are floats. H in range 0-359, SI in range 0-100
        *     In any invalid case the "direct" approach will be used

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueOut: Hue, Saturation, Intensity
    """
    return rgb_to_hsi(hsp_to_rgb(*HSP, output=RGBOut.NORMALIZED), depth=depth, output=output)


def rgb_to_lab(
    *color: str | tuple | list,
    illuminant: str = "ICC D50",
    observer: str | int | float = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    round_: bool = False):
    """### Takes RGB color and returns its CIE L*ab values

    ### Args:
        `color` (str | tuple | list): String "dec0de", "#0ff1ce", consecutive values either
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `illuminant` (str, optional): The iluminant of the output L*ab color. Defaults to 'ICC D50', \
            the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (int[2 | 10] | str, optional): The observer viewing angle for the output L*ab. Defaults to "2".
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `round_` (bool, optional): Returns rounded values as integers. Defaults to False.

    ### Illuminants | Lighting type:

        `A`   : Incandescent/tungsten
        `B`   : Old direct sunlight at noon
        `C`   : Old daylight
        `D50` : ICC profile PCS. Used for printing and used by Photoshop.
        `D55` : Mid-morning daylight
        `D65` : Daylight, sRGB, Adobe RGB. Simulates noon daylight with correlated color temperature of 6504 K.
        `D75` : North sky daylight
        `E`   : Equal energy
        `FL1` : Daylight Fluorescent
        `FL2` : Cool fluorescent
        `FL3` : White Fluorescent
        `FL4` : Warm White Fluorescent
        `FL5` : Daylight Fluorescent
        `FL6` : Lite White Fluorescent
        `FL7` : Daylight fluorescent, D65 simulator
        `FL8` : Sylvania F40, D50 simulator
        `FL9` : Cool White Fluorescent
        `FL10`: Ultralume 50, Philips TL85
        `FL11`: Ultralume 40, Philips TL84
        `FL12`: Ultralume 30, Philips TL83
        `CIE D65`, `ICC D50`: D65 and D50 exactly as printed by CIE 015:2018 and ICC.1:2022
        `CSS D50`: D50 as CSS Color 4 defines it (2° only)
        `ACES`, `DCI-P3`, `BLACKMAGIC WIDE GAMUT`: White points of those color spaces (2° only)

    ### Observers can either be `2`° or `10`°
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see
    `xyz.estimate_10_degrees`).

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        tuple[int, int, int] | tuple[float, float, float]: L in range(0, 100), a* and b* with no fixed range
    """
    xyz_val = rgb_to_xyz(*color, illuminant=illuminant, observer=observer, adaptation=adaptation, output=ScaleOut.DIRECT)
    return xyz_to_lab(
        xyz_val, xyz_illuminant=illuminant, lab_illuminant=illuminant, observer=observer, adaptation=adaptation, round_=round_)


def lab_to_rgb(
    *LAB: tuple | list,
    illuminant: str = "ICC D50",
    observer: str | int | float = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    output: RGBOut = RGBOut.ROUND):
    """### Takes CIE L*ab color and returns its sRGB values

    ### Args:
        `LAB` (int, float, tuple, list): L*ab color in 3 consecutive int or float values in range
            L* (0, 100), a* and b* (no fixed range) or list/tuple containing the same values
        `illuminant` (str, optional): The iluminant of the input L*ab color. Defaults to 'ICC D50', \
            the ICC PCS white used by Photoshop and other ICC applications.
        `observer` (int[2 | 10] | str, optional): The observer viewing angle for the input L*ab. Defaults to "2".
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `output` (str, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffed
        *     hexp returns a hex string color in the form of #dec1de
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Illuminants | Lighting type:

        `A`   : Incandescent/tungsten
        `B`   : Old direct sunlight at noon
        `C`   : Old daylight
        `D50` : ICC profile PCS. Used for printing and used by Photoshop.
        `D55` : Mid-morning daylight
        `D65` : Daylight, sRGB, Adobe RGB. Simulates noon daylight with correlated color temperature of 6504 K.
        `D75` : North sky daylight
        `E`   : Equal energy
        `FL1` : Daylight Fluorescent
        `FL2` : Cool fluorescent
        `FL3` : White Fluorescent
        `FL4` : Warm White Fluorescent
        `FL5` : Daylight Fluorescent
        `FL6` : Lite White Fluorescent
        `FL7` : Daylight fluorescent, D65 simulator
        `FL8` : Sylvania F40, D50 simulator
        `FL9` : Cool White Fluorescent
        `FL10`: Ultralume 50, Philips TL85
        `FL11`: Ultralume 40, Philips TL84
        `FL12`: Ultralume 30, Philips TL83
        `CIE D65`, `ICC D50`: D65 and D50 exactly as printed by CIE 015:2018 and ICC.1:2022
        `CSS D50`: D50 as CSS Color 4 defines it (2° only)
        `ACES`, `DCI-P3`, `BLACKMAGIC WIDE GAMUT`: White points of those color spaces (2° only)

    ### Observers can either be `2`° or `10`°
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see
    `xyz.estimate_10_degrees`).

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Returns:
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    # The L*a*b* values are relative to the white of `illuminant`, so decode them with that white
    xyz_val = lab_to_xyz(*LAB, lab_illuminant=illuminant, xyz_illuminant=illuminant, observer=observer, adaptation=adaptation)
    return xyz_to_rgb(xyz_val, illuminant=illuminant, observer=observer, adaptation=adaptation, output=output)


def rgb_to_yxy(
    *color: str | tuple | list,
    illuminant: str = "D65",
    observer: int | float | str = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    output: ScaleOut = ScaleOut.DIRECT):
    """### Takes an 8-bit sRGB color and returns its Yxy values (where Y is Luminance)

    ### Args:
        `color` (str | tuple | list): String "dec0de", "#0ff1ce", consecutive values either
                in int range 0-255 or in float range 0-1 or a list/tuple (r, g, b) in same ranges
        `illuminant` (str): The illuminant for the output Yxy values. Defaults to "D65".
        `observer` (str | int | float): The observer angle for the illuminant of the Yxy values. Defaults to "2".
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD.
        `output` (str, optional): Either "normalized", "round" or "direct". x and y are always in range 0-1
        * normalized returns a tuple(Y, x, y) where Y is a float in range 0-1
        * round returns a tuple(Y, x, y) where Y is an integer in range 0-100 and x, y aren't rounded
        * direct returns a tuple(Y, x, y) where Y is a float in range 0-100

    ### Illuminants | Lighting type:

        `A`   : Incandescent/tungsten
        `B`   : Old direct sunlight at noon
        `C`   : Old daylight
        `D50` : ICC profile PCS. Used for printing and used by Photoshop.
        `D55` : Mid-morning daylight
        `D65` : Daylight, sRGB, Adobe RGB. Simulates noon daylight with correlated color temperature of 6504 K.
        `D75` : North sky daylight
        `E`   : Equal energy
        `FL1` : Daylight Fluorescent
        `FL2` : Cool fluorescent
        `FL3` : White Fluorescent
        `FL4` : Warm White Fluorescent
        `FL5` : Daylight Fluorescent
        `FL6` : Lite White Fluorescent
        `FL7` : Daylight fluorescent, D65 simulator
        `FL8` : Sylvania F40, D50 simulator
        `FL9` : Cool White Fluorescent
        `FL10`: Ultralume 50, Philips TL85
        `FL11`: Ultralume 40, Philips TL84
        `FL12`: Ultralume 30, Philips TL83
        `CIE D65`, `ICC D50`: D65 and D50 exactly as printed by CIE 015:2018 and ICC.1:2022
        `CSS D50`: D50 as CSS Color 4 defines it (2° only)
        `ACES`, `DCI-P3`, `BLACKMAGIC WIDE GAMUT`: White points of those color spaces (2° only)

    ### Observers can either be `2`° or `10`°
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see
    `xyz.estimate_10_degrees`).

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
        tuple[float, float, float] | tuple[int, int, int]: Yxy
    """
    xyz_ = rgb_to_xyz(*color, illuminant=illuminant, observer=observer, adaptation=adaptation, output=ScaleOut.NORMALIZED)
    return xyz_to_yxy(xyz_, big_float=False, illuminant=illuminant, observer=observer, output=output)


def yxy_to_rgb(
    *Yxy: int | float | tuple | list,
    big_float: bool = True,
    illuminant: str = "D65",
    observer: str | int | float = "2",
    adaptation: Adaptation = Adaptation.BRADFORD,
    color_space: str = "sRGB",
    output: RGBOut = RGBOut.ROUND):
    """### Takes XYZ color and returns its sRGB values

    ### Args:
        `Yxy` (int, float, tuple, list): Y as an int(0, 100), float(0, 100) or float(0, 1), and x, y in range 0-1,
            in 3 consecutive values or a list/tuple containing the same
        `big_float` (bool, optional): Wether a float Y is in range 0-100 (an int Y always is). Defaults to True.
        `illuminant` (str, optional): The iluminant of the input Yxy color. Defaults to 'D65'
        `observer` (int[2 | 10] | str, optional): The observer viewing angle - 2° (CIE 1931) or 10° (CIE 1964). Defaults to None (2).
        `adaptation` (Adaptation): The adaptation method to be used for illuminant conversions. Defaults to BRADFORD
        `color_space` (str, optional): The target color space in which the Yxy color will be converted. Defaults to sRGB.
        `output` (str, optional): Either "hex", "hexp", "normalized", "round" or "direct"
        *     hex returns a hex string color in the form of c0ffed
        *     hexp returns a hex string color in the form of #dec1de
        *     normalized returns a tuple(R, G, B) where the values are floats in range 0-1
        *     round returns a tuple(R, G, B) where the values are integers in range 0-255
        *     direct returns a tuple(R, G, B) where the values are floats in range 0-255
        *     In any invalid case the "direct" approach will be used

    ### Illuminants | Lighting type:

        `A`   : Incandescent/tungsten
        `B`   : Old direct sunlight at noon
        `C`   : Old daylight
        `D50` : ICC profile PCS `used for printing`
        `D55` : Mid-morning daylight
        `D65` : Daylight, sRGB, Adobe RGB. Simulates noon daylight with correlated color temperature of 6504 K.
        `D75` : North sky daylight
        `E`   : Equal energy
        `FL1` : Daylight Fluorescent
        `FL2` : Cool fluorescent
        `FL3` : White Fluorescent
        `FL4` : Warm White Fluorescent
        `FL5` : Daylight Fluorescent
        `FL6` : Lite White Fluorescent
        `FL7` : Daylight fluorescent, D65 simulator
        `FL8` : Sylvania F40, D50 simulator
        `FL9` : Cool White Fluorescent
        `FL10`: Ultralume 50, Philips TL85
        `FL11`: Ultralume 40, Philips TL84
        `FL12`: Ultralume 30, Philips TL83
        `CIE D65`, `ICC D50`: D65 and D50 exactly as printed by CIE 015:2018 and ICC.1:2022
        `CSS D50`: D50 as CSS Color 4 defines it (2° only)
        `ACES`, `DCI-P3`, `BLACKMAGIC WIDE GAMUT`: White points of those color spaces (2° only)

    ### Observers can either be `2`° or `10`°
    RGB colors define 2° colorimetry, so 10° values are an estimate (ICC White Paper 55, see
    `xyz.estimate_10_degrees`).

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
        str | tuple[int, int, int] | tuple[float, float, float]: Red, Green, Blue
    """
    xyz_val = yxy_to_xyz(*Yxy, big_float=big_float, output=ScaleOut.NORMALIZED)
    return xyz_to_rgb(
        xyz_val,
        big_float=False,
        illuminant=illuminant,
        observer=observer,
        adaptation=adaptation,
        color_space=color_space,
        output=output)
