"""Conversions between RGB and the hue models: HSL, HLS, HSV, HSI and HSP, and between two hue models"""
# pylint: disable=invalid-name, unpacking-non-sequence
from numpy import ndarray

from ._internal import arrays, inputs, numeric, outputs
from ._kernels import gamut as gamut_kernels
from ._kernels import hue_models as hue_kernels
from .options import Adaptation, ColorSpace, Gamut, GamutMapping, HueOut, Negatives, RGBOut
from .settings import settings
from .types import AnyColor, HexOrTuple, HueTriplet, NumericColor

__all__ = [
    "RGB_to_HSL", "RGB_to_HLS", "HLS_to_RGB", "HSL_to_RGB", "RGB_to_HSV", "HSV_to_RGB",
    "HSV_to_HSL", "HSL_to_HSV", "RGB_to_HSI", "HSI_to_RGB", "RGB_to_HSP", "HSP_to_RGB",
    "HSV_to_HSI", "HSV_to_HSP", "HSL_to_HSI", "HSL_to_HSP", "HSI_to_HSV", "HSI_to_HSL",
    "HSI_to_HSP", "HSP_to_HSV", "HSP_to_HSL", "HSP_to_HSI"]


def RGB_to_HSL(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Takes an RGB color and returns its HSL (Hue, Saturation, Lightness) representation

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values \
                either int in range 0-255 or float in range 0-1 or an \
                RGB list/tuple(R, G, B) with the same values, or a numpy array \
                of many colors, such as an image, which gives an array of the same shape
        `depth` (int): The bit depth of the input RGB values, with ints in range 0-(2^depth - 1). \
            Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Lightness

    ### References:
        - Wikipedia, HSL and HSV, from RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#From_RGB
        - CSS Color 4, 7.2 (rgbToHsl): https://www.w3.org/TR/css-color-4/#rgb-to-hsl
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(RGB_to_HSL, color[0], depth=depth, output=output)
    # Check color integrity
    RGB = inputs.check_color(color, normalized=True, depth=depth)
    HSL = hue_kernels.RGB_to_HSL(RGB)

    return outputs.return_HSW(HSL, normalized_input=True, output=output)


def RGB_to_HLS(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Takes an RGB color and returns its HLS (Hue, Lightness, Saturation) representation

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values \
                either int in range 0-255 or float in range 0-1 or an \
                RGB list/tuple(R, G, B) with the same values, or a numpy array \
                of many colors, such as an image, which gives an array of the same shape
        `depth` (int): The bit depth of the input RGB values, with ints in range 0-(2^depth - 1). \
            Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Lightness, Saturation

    ### References:
        - Python's colorsys module, rgb_to_hls: https://github.com/python/cpython/blob/3.13/Lib/colorsys.py
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(RGB_to_HLS, color[0], depth=depth, output=output)
    # Check color integrity
    RGB = inputs.check_color(color, normalized=True, depth=depth)
    HLS = hue_kernels.RGB_to_HLS(RGB)

    return outputs.return_HSW(HLS, normalized_input=True, output=output)


def HLS_to_RGB(*HLS: NumericColor, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Converts HLS values to RGB

    ### Args:
        `HLS` (NumericColor): Hue, Lightness, Saturation in either int range H 0-359, LS range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `depth` (int): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - Python's colorsys module, hls_to_rgb: https://github.com/python/cpython/blob/3.13/Lib/colorsys.py
        - https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_RGB
    """
    if len(HLS) == 1 and isinstance(HLS[0], ndarray):
        return arrays.convert_array(HLS_to_RGB, HLS[0], depth=depth, output=output)
    depth = inputs.check_depth(depth)

    # Check values integrity
    HLS = inputs.check_HSW(HLS, output=HueOut.NORMALIZED)
    RGB = hue_kernels.HLS_to_RGB(HLS)

    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, output=output)


def HSL_to_RGB(*HSL: NumericColor, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Converts HSL values to RGB

    ### Args:
        `HSL` (NumericColor): hue, saturation, lightness either in int H range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `depth` (int): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - Wikipedia, HSL and HSV: https://en.wikipedia.org/wiki/HSL_and_HSV
    """
    if len(HSL) == 1 and isinstance(HSL[0], ndarray):
        return arrays.convert_array(HSL_to_RGB, HSL[0], depth=depth, output=output)
    depth = inputs.check_depth(depth)

    # Check values integrity
    HSL = inputs.check_HSW(HSL, output=HueOut.NORMALIZED)
    RGB = hue_kernels.HSL_to_RGB(HSL)

    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, output=output)


def RGB_to_HSV(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Takes an RGB color and returns its HSV (Hue, Saturation, Value) representation

    ### Args:
        `color` (AnyColor): String "add1c7", "#effec7", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values, or a numpy array \
                of many colors, such as an image, which gives an array of the same shape
        `depth` (int): The bit depth of the input RGB values, with ints in range 0-(2^depth - 1). \
            Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Value

    ### References:
        - Smith, "Color Gamut Transform Pairs", SIGGRAPH 1978: http://alvyray.com/Papers/CG/color78.pdf
        - Wikipedia, HSL and HSV, from RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#From_RGB
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(RGB_to_HSV, color[0], depth=depth, output=output)
    # Check color integrity
    RGB = inputs.check_color(color, normalized=True, depth=depth)
    HSV = hue_kernels.RGB_to_HSV(RGB)

    return outputs.return_HSW(HSV, normalized_input=True, output=output)


def HSV_to_RGB(*HSV: NumericColor, depth: int = 8, output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Converts HSV values to RGB

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100, \
            float range 0-1 or H in int range 0-359, SV in float range 0-1 or a tuple/list with the same values, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `depth` (int): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - Smith, "Color Gamut Transform Pairs", SIGGRAPH 1978: http://alvyray.com/Papers/CG/color78.pdf
        - Smith & Lyons, "HWB", JGT 1996: http://alvyray.com/Papers/CG/HWB_JGTv208.pdf
    """
    if len(HSV) == 1 and isinstance(HSV[0], ndarray):
        return arrays.convert_array(HSV_to_RGB, HSV[0], depth=depth, output=output)
    depth = inputs.check_depth(depth)

    # Check values integrity
    HSV = inputs.check_HSW(HSV, output=HueOut.NORMALIZED)
    RGB = hue_kernels.HSV_to_RGB(HSV)

    return outputs.return_RGB(RGB, normalized_input=True, output=output, depth=depth)


def HSV_to_HSL(*HSV: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSV values to HSL

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Lightness

    ### References:
        - Joblove & Greenberg (SIGGRAPH 1978): https://doi.org/10.1145/965139.807362
        - CSS Color 4, 7.2 (rgbToHsl): https://www.w3.org/TR/css-color-4/#rgb-to-hsl
    """
    if len(HSV) == 1 and isinstance(HSV[0], ndarray):
        return arrays.convert_array(HSV_to_HSL, HSV[0], output=output)
    # Check values integrity
    HSV = inputs.check_HSW(HSV, output=HueOut.NORMALIZED)
    HSL = hue_kernels.HSV_to_HSL(HSV)

    return outputs.return_HSW(HSL, normalized_input=True, output=output)


def HSL_to_HSV(*HSL: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSL to HSV values

    ### Args:
        `HSL` (NumericColor): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Value

    ### References:
        - Wikipedia, HSL and HSV, HSL to HSV: https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_HSV
    """
    if len(HSL) == 1 and isinstance(HSL[0], ndarray):
        return arrays.convert_array(HSL_to_HSV, HSL[0], output=output)
    # Check values integrity
    HSL = inputs.check_HSW(HSL, output=HueOut.NORMALIZED)
    HSV = hue_kernels.HSL_to_HSV(HSL)

    return outputs.return_HSW(HSV, normalized_input=True, output=output)


def RGB_to_HSI(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Takes an RGB color and returns its HSI (Hue, Saturation, Intensity) representation

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values, or a numpy array \
                of many colors, such as an image, which gives an array of the same shape
        `depth` (int): The bit depth of the input RGB values, with ints in range 0-(2^depth - 1). \
            Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Intensity

    ### References:
        - Wikipedia, HSL and HSV, the intensity: https://en.wikipedia.org/wiki/HSL_and_HSV#Lightness
        - Wikipedia, HSL and HSV, the HSI saturation: https://en.wikipedia.org/wiki/HSL_and_HSV#Saturation
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(RGB_to_HSI, color[0], depth=depth, output=output)
    # Check color integrity
    RGB = inputs.check_color(color, normalized=True, depth=depth)
    HSI = hue_kernels.RGB_to_HSI(RGB)

    return outputs.return_HSW(HSI, normalized_input=True, output=output)


def HSI_to_RGB(
    *HSI: NumericColor,
    depth: int = 8,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Converts HSI values to RGB

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `depth` (int): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `gamut` (Gamut, optional): What to do with a color brighter than R, G and B allow, see `Gamut`. \
            Not every intensity fits every hue and saturation: (0, 1.0, 0.9) needs R = 2.7. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Raises:
        TypeError: If `gamut` isn't a Gamut member or `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the RGB range and a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - Wikipedia, HSL and HSV, HSI to RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#HSI_to_RGB
    """
    if len(HSI) == 1 and isinstance(HSI[0], ndarray):
        return arrays.convert_array(HSI_to_RGB, HSI[0], depth=depth, gamut=gamut, mapping=mapping, output=output)
    depth = inputs.check_depth(depth)
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")

    # Check values integrity
    HSI = inputs.check_HSW(HSI, output=HueOut.NORMALIZED)
    RGB = hue_kernels.HSI_to_RGB(HSI)
    # MAP takes the values as sRGB
    if gamut == Gamut.MAP:
        RGB = gamut_kernels.map_encoded_RGB(
            RGB, ColorSpace.SRGB, Adaptation.BRADFORD, mapping, settings.matrix_source, negatives=Negatives.MIRROR)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=depth)

    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, clamp=False, output=output)


def RGB_to_HSP(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Takes an sRGB color and returns its HSP (Hue, Saturation, Perceived brightness) representation.
    #### This is not an actual color representation! The Hue and Saturation are being calculated the same \
            way as in HSV. The perceived brightness is being calculated using the Weighted Euclidean Norm of the R, G, B

    ### Args:
        `color` (AnyColor): String "c0ffed", "#dec1de", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values, or a numpy array \
                of many colors, such as an image, which gives an array of the same shape
        `depth` (int): The bit depth of the input RGB values, with ints in range 0-(2^depth - 1). \
            Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Perceived brightness

    ### References:
        - http://alienryderflex.com/hsp.html
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(RGB_to_HSP, color[0], depth=depth, output=output)
    # Check color integrity
    RGB = inputs.check_color(color, depth=depth, normalized=True)
    HSP = hue_kernels.RGB_to_HSP(RGB)

    return outputs.return_HSW(HSP, normalized_input=True, output=output)


def HSP_to_RGB(
    *HSP: NumericColor,
    depth: int = 8,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Takes an HSP color and returns RGB values.

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `depth` (int): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `gamut` (Gamut, optional): What to do with a color brighter than R, G and B allow, see `Gamut`. Not every \
            perceived brightness fits every hue and saturation: (240, 100, 90) needs B = 2.7. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    The weights 0.299, 0.587 and 0.114 are those of ITU-R BT.601 luma, but HSP applies them to squared values.

    ### Raises:
        TypeError: If `gamut` isn't a Gamut member or `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the RGB range and a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple | ndarray: Red, Green, Blue

    ### References:
        - http://alienryderflex.com/hsp.html
        - ITU-R BT.601-7, 2.5.1, the weights: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
    """
    if len(HSP) == 1 and isinstance(HSP[0], ndarray):
        return arrays.convert_array(HSP_to_RGB, HSP[0], depth=depth, gamut=gamut, mapping=mapping, output=output)
    depth = inputs.check_depth(depth)
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")

    # Check values integrity
    HSP = inputs.check_HSW(HSP, output=HueOut.NORMALIZED)
    RGB = hue_kernels.HSP_to_RGB(HSP)
    # MAP takes the values as sRGB
    if gamut == Gamut.MAP:
        RGB = gamut_kernels.map_encoded_RGB(
            RGB, ColorSpace.SRGB, Adaptation.BRADFORD, mapping, settings.matrix_source, negatives=Negatives.MIRROR)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=depth)

    return outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)


def HSV_to_HSI(*HSV: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSV values to HSI

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Intensity
    """
    if len(HSV) == 1 and isinstance(HSV[0], ndarray):
        return arrays.convert_array(HSV_to_HSI, HSV[0], output=output)
    # Check values integrity
    HSV = inputs.check_HSW(HSV, output=HueOut.NORMALIZED)
    RGB = hue_kernels.HSV_to_RGB(HSV)
    HSI = hue_kernels.RGB_to_HSI(RGB)

    return outputs.return_HSW(HSI, normalized_input=True, output=output)


def HSV_to_HSP(*HSV: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSV values to HSP

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `HSV` (NumericColor): Hue, Saturation, Value either H in int range 0-359, SV range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Perceived brightness
    """
    if len(HSV) == 1 and isinstance(HSV[0], ndarray):
        return arrays.convert_array(HSV_to_HSP, HSV[0], output=output)
    # Check values integrity
    HSV = inputs.check_HSW(HSV, output=HueOut.NORMALIZED)
    RGB = hue_kernels.HSV_to_RGB(HSV)
    HSP = hue_kernels.RGB_to_HSP(RGB)

    return outputs.return_HSW(HSP, normalized_input=True, output=output)


def HSL_to_HSI(*HSL: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSL values to HSI

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `HSL` (NumericColor): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Intensity
    """
    if len(HSL) == 1 and isinstance(HSL[0], ndarray):
        return arrays.convert_array(HSL_to_HSI, HSL[0], output=output)
    # Check values integrity
    HSL = inputs.check_HSW(HSL, output=HueOut.NORMALIZED)
    RGB = hue_kernels.HSL_to_RGB(HSL)
    HSI = hue_kernels.RGB_to_HSI(RGB)

    return outputs.return_HSW(HSI, normalized_input=True, output=output)


def HSL_to_HSP(*HSL: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSL values to HSP

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `HSL` (NumericColor): Hue, Saturation, Lightness either H in int range 0-359, SL range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Perceived brightness
    """
    if len(HSL) == 1 and isinstance(HSL[0], ndarray):
        return arrays.convert_array(HSL_to_HSP, HSL[0], output=output)
    # Check values integrity
    HSL = inputs.check_HSW(HSL, output=HueOut.NORMALIZED)
    RGB = hue_kernels.HSL_to_RGB(HSL)
    HSP = hue_kernels.RGB_to_HSP(RGB)

    return outputs.return_HSW(HSP, normalized_input=True, output=output)


def HSI_to_HSV(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSI values to HSV

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Value
    """
    if len(HSI) == 1 and isinstance(HSI[0], ndarray):
        return arrays.convert_array(HSI_to_HSV, HSI[0], output=output)
    # Check values integrity
    HSI = inputs.check_HSW(HSI, output=HueOut.NORMALIZED)
    # Not every intensity fits every hue and saturation, so the color can be outside the RGB range
    RGB = numeric.clip_RGB(hue_kernels.HSI_to_RGB(HSI))
    HSV = hue_kernels.RGB_to_HSV(RGB)

    return outputs.return_HSW(HSV, normalized_input=True, output=output)


def HSI_to_HSL(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSI values to HSL

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Lightness
    """
    if len(HSI) == 1 and isinstance(HSI[0], ndarray):
        return arrays.convert_array(HSI_to_HSL, HSI[0], output=output)
    # Check values integrity
    HSI = inputs.check_HSW(HSI, output=HueOut.NORMALIZED)
    # Not every intensity fits every hue and saturation, so the color can be outside the RGB range
    RGB = numeric.clip_RGB(hue_kernels.HSI_to_RGB(HSI))
    HSL = hue_kernels.RGB_to_HSL(RGB)

    return outputs.return_HSW(HSL, normalized_input=True, output=output)


def HSI_to_HSP(*HSI: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSI values to HSP

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `HSI` (NumericColor): Hue, Saturation, Intensity either H in int range 0-359, SI range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Perceived brightness
    """
    if len(HSI) == 1 and isinstance(HSI[0], ndarray):
        return arrays.convert_array(HSI_to_HSP, HSI[0], output=output)
    # Check values integrity
    HSI = inputs.check_HSW(HSI, output=HueOut.NORMALIZED)
    # Not every intensity fits every hue and saturation, so the color can be outside the RGB range
    RGB = numeric.clip_RGB(hue_kernels.HSI_to_RGB(HSI))
    HSP = hue_kernels.RGB_to_HSP(RGB)

    return outputs.return_HSW(HSP, normalized_input=True, output=output)


def HSP_to_HSV(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSP values to HSV

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Value
    """
    if len(HSP) == 1 and isinstance(HSP[0], ndarray):
        return arrays.convert_array(HSP_to_HSV, HSP[0], output=output)
    # Check values integrity
    HSP = inputs.check_HSW(HSP, output=HueOut.NORMALIZED)
    # Not every perceived brightness fits every hue and saturation, so the color can be outside the RGB range
    RGB = numeric.clip_RGB(hue_kernels.HSP_to_RGB(HSP))
    HSV = hue_kernels.RGB_to_HSV(RGB)

    return outputs.return_HSW(HSV, normalized_input=True, output=output)


def HSP_to_HSL(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSP values to HSL

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Lightness
    """
    if len(HSP) == 1 and isinstance(HSP[0], ndarray):
        return arrays.convert_array(HSP_to_HSL, HSP[0], output=output)
    # Check values integrity
    HSP = inputs.check_HSW(HSP, output=HueOut.NORMALIZED)
    # Not every perceived brightness fits every hue and saturation, so the color can be outside the RGB range
    RGB = numeric.clip_RGB(hue_kernels.HSP_to_RGB(HSP))
    HSL = hue_kernels.RGB_to_HSL(RGB)

    return outputs.return_HSW(HSL, normalized_input=True, output=output)


def HSP_to_HSI(*HSP: NumericColor, output = HueOut.ROUND) -> HueTriplet | ndarray:
    """### Convert HSP values to HSI

    For two color forms without a function of their own, use `convert`.

    ### Args:
        `HSP` (NumericColor): Hue, Saturation, Perceived brightness either H in int range 0-359, SP range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values, or a numpy array \
                                    of many colors, such as an image, which gives an array of the same shape
        `output` (HueOut, optional): The output format, see `HueOut`.

    ### Returns:
        HueTriplet | ndarray: Hue, Saturation, Intensity
    """
    if len(HSP) == 1 and isinstance(HSP[0], ndarray):
        return arrays.convert_array(HSP_to_HSI, HSP[0], output=output)
    # Check values integrity
    HSP = inputs.check_HSW(HSP, output=HueOut.NORMALIZED)
    # Not every perceived brightness fits every hue and saturation, so the color can be outside the RGB range
    RGB = numeric.clip_RGB(hue_kernels.HSP_to_RGB(HSP))
    HSI = hue_kernels.RGB_to_HSI(RGB)

    return outputs.return_HSW(HSI, normalized_input=True, output=output)
