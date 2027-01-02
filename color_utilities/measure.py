"""Measurements of RGB colors: the brightness and the hue"""
# pylint: disable=invalid-name, unpacking-non-sequence
import numpy
from numpy import ndarray

from ._internal import arrays, inputs, numeric, outputs
from ._kernels import hue_models as hue_kernels
from ._kernels.transfer_functions import display as display_kernels
from .data.constants import CIE_E, CIE_K, YCBCR_WEIGHTS
from .options import BrightnessMethod, Negatives, ScaleOut, YCbCrStandard
from .types import AnyColor

__all__ = ["get_color_brightness", "get_hue"]


def get_color_brightness(
    *color: AnyColor,
    depth: int = 8,
    method = BrightnessMethod.CIE_LIGHTNESS,
    output = ScaleOut.DIRECT) -> int | float | ndarray:
    """### Get the brightness value of a color

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255 \
                or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values, or a numpy array \
                of many colors, such as an image, which gives an array with one value for each color
        `depth` (int): The bit depth of the input RGB values, with ints in range 0-(2^depth - 1). \
            Defaults to 8-bit (range 0-255)
        `method` (BrightnessMethod, optional): How to measure the brightness. Defaults to CIE_LIGHTNESS (L*).
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Available methods (BrightnessMethod members):\n
        * `HSV_VALUE`: The Maximum of the RGB Values (Value in HSV)
        * `HSI_INTENSITY`: The Average of the RGB Values (Intensity in HSI)
        * `HSL_LIGHTNESS`: The Average of the Smallest and Largest RGB Values (Lightness in HSL)
        * `HSP_BRIGHTNESS`: Perceived brightness (P in HSP). Weighted Euclidean Norm of the [R, G, B] Vector
        * `HSP_BRIGHTNESS_OLD`: Perceived brightness old (P in HSP in Darel Rex Finley's formula)
        * `EUCLIDEAN_NORM`: Euclidean Norm of the [R, G, B] Vector
        * `GEOMETRIC_MEAN`: Geometric Mean of the R, G, B Components
        * `LUMA_BT709`: Luma, ITU-R BT.709 / Rec.709 / sRGB (HDTV)
        * `LUMA_SMPTE_240M`: Luma, SMPTE 240M
        * `LUMA_BT2020`: Luma, ITU-R BT.2020 / Rec.2020 (UHDTV, HDR)
        * `RELATIVE_LUMINANCE`: Luminance (Y) sRGB
        * `CIE_LIGHTNESS`: Perceived Lightness (L*) from L*ab
        * `PDF_GRAY`: Gray in PDF and PostScript (DeviceRGB to DeviceGray): 0.3 R + 0.59 G + 0.11 B

    ### Raises:
        TypeError: If `method` isn't a BrightnessMethod member

    ### Returns:
        int | float | ndarray: How bright the color is on the scale 0-100 | 0-1

    ### References:
        - Wikipedia, HSL and HSV, lightness (V, I, L and luma): https://en.wikipedia.org/wiki/HSL_and_HSV#Lightness
        - HSP, the HSP_BRIGHTNESS and HSP_BRIGHTNESS_OLD weights: http://alienryderflex.com/hsp.html
        - ITU-R BT.709-6, item 3.2 (LUMA_BT709): \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
        - ITU-T H.273, Table 4, value 7 (LUMA_SMPTE_240M): https://www.itu.int/rec/T-REC-H.273
        - ITU-R BT.2020-2, Table 4 (LUMA_BT2020): \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
        - CSS Color 4, 11.3 (RELATIVE_LUMINANCE): https://www.w3.org/TR/css-color-4/#calculating-luminance
        - CIE 015:2018, 8.2.1 (CIE_LIGHTNESS): https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - ISO 32000-1:2008 (PDF 1.7), 10.3.2 (PDF_GRAY): \
            https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
        - Adobe PostScript Language Reference, 3rd edition, 7.2.1 (PDF_GRAY): \
            https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            get_color_brightness, color[0], depth=depth, method=method, output=output)
    if not isinstance(method, BrightnessMethod):
        raise TypeError("method must be a BrightnessMethod member!")

    R, G, B = inputs.check_color(color, normalized=True, depth=depth)
    is_array = isinstance(R, ndarray)

    # Brightness calculation methods comparison:
    #+ https://medium.com/random-noise/methods-for-measuring-color-lightness-in-python-84df593d0786
    #+ HSP system: http://alienryderflex.com/hsp.html
    match method:
        # V (value) from HSV
        case BrightnessMethod.HSV_VALUE:
            brightness = numpy.max((R, G, B), axis=0) if is_array else max(R, G, B)
        # I (intensity) from HSI
        case BrightnessMethod.HSI_INTENSITY:
            brightness = (R + G + B) / 3
        # L (lightness) from HSL
        case BrightnessMethod.HSL_LIGHTNESS:
            if is_array:
                brightness = (numpy.min((R, G, B), axis=0) + numpy.max((R, G, B), axis=0)) / 2
            else:
                brightness = (min(R, G, B) + max(R, G, B)) / 2
        # P (perceived brightness) from HSP / RMS. Weighted Euclidean Norm (ITU-R BT.601 / Rec.601)
        case BrightnessMethod.HSP_BRIGHTNESS:
            Kr, Kg, Kb = YCBCR_WEIGHTS[YCbCrStandard.BT_601]
            brightness = ((Kr * R ** 2) + (Kg * G ** 2) + (Kb * B ** 2)) ** 0.5
        # P (perceived brightness) from HSP old
        case BrightnessMethod.HSP_BRIGHTNESS_OLD:
            brightness = ((0.241 * R ** 2) + (0.691 * G ** 2) + (0.068 * B ** 2)) ** 0.5
        # Euclidean Norm of the [R, G, B] Vector, divided by the norm of white (sqrt(3)) so white is 1
        case BrightnessMethod.EUCLIDEAN_NORM:
            brightness = ((R ** 2 + G ** 2 + B ** 2) / 3) ** 0.5
        # Geometric Mean of the R, G, B Components. It is 0 when any of them is 0.
        case BrightnessMethod.GEOMETRIC_MEAN:
            brightness = (R * G * B) ** (1 / 3)
        # Luma, ITU-R BT.709-6, item 3.2 / Rec.709 / sRGB (HDTV)
        case BrightnessMethod.LUMA_BT709:
            Kr, Kg, Kb = YCBCR_WEIGHTS[YCbCrStandard.BT_709]
            brightness = (Kr * R) + (Kg * G) + (Kb * B)
        # Luma, SMPTE_240M / ITU-T H.273
        case BrightnessMethod.LUMA_SMPTE_240M:
            Kr, Kg, Kb = YCBCR_WEIGHTS[YCbCrStandard.SMPTE_240M]
            brightness = (Kr * R) + (Kg * G) + (Kb * B)
        # Luma, ITU-R BT.2020-2, Table 4 / Rec.2020 (UHDTV, HDR)
        case BrightnessMethod.LUMA_BT2020:
            Kr, Kg, Kb = YCBCR_WEIGHTS[YCbCrStandard.BT_2020]
            brightness = (Kr * R) + (Kg * G) + (Kb * B)
        # Relative luminance (Y) of the linear sRGB values, and L* (from L*ab) of that Y.
        # The weights of Y are those of BT.709 luma: sRGB has the same primaries and white.
        case BrightnessMethod.RELATIVE_LUMINANCE | BrightnessMethod.CIE_LIGHTNESS:
            R, G, B = display_kernels.sRGB((R, G, B), decode=True, negatives=Negatives.MIRROR)
            Kr, Kg, Kb = YCBCR_WEIGHTS[YCbCrStandard.BT_709]
            Y = (Kr * R) + (Kg * G) + (Kb * B)
            if method == BrightnessMethod.RELATIVE_LUMINANCE:
                brightness = Y
            elif is_array:
                brightness = numpy.where(Y <= CIE_E, Y * CIE_K, Y ** (1 / 3) * 116 - 16) / 100
            else:
                brightness = (Y * CIE_K if Y <= CIE_E else Y ** (1 / 3) * 116 - 16) / 100
        # Gray in PDF (ISO 32000-1, 10.3.2) and PostScript (PLRM 7.2.1), on the encoded values
        case BrightnessMethod.PDF_GRAY:
            brightness = (0.3 * R) + (0.59 * G) + (0.11 * B)

    result = outputs.return_scale((brightness,), output)
    return result[:, 0] if is_array else result[0]


def get_hue(*color: AnyColor, depth: int = 8, output = ScaleOut.DIRECT) -> int | float | ndarray:
    """### Takes a color and returns its Hue

    ### Args:
        `color` (AnyColor): String "add1c7", "#effec7", consecutive values either int in range 0-255 or \
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values, or a numpy array \
                of many colors, such as an image, which gives an array with one value for each color
        `depth` (int): The bit depth of the input RGB values, with ints in range 0-(2^depth - 1). \
            Defaults to 8-bit (range 0-255)
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-360 degrees: \
            `ROUND` gives 0-359 and `DIRECT` 0-360 (360 excluded).

    ### Returns:
        int | float | ndarray: Hue in the range given by `output`: an int for `ROUND`, a float for the others. \
            A gray has no hue and gets 0.

    ### References:
        - Wikipedia, HSL and HSV, hue and chroma: https://en.wikipedia.org/wiki/HSL_and_HSV#Hue_and_chroma
        - CSS Color 4, 7.2 (rgbToHsl): https://www.w3.org/TR/css-color-4/#rgb-to-hsl
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(get_hue, color[0], depth=depth, output=output)
    # Check color integrity
    RGB = inputs.check_color(color, normalized=True, depth=depth)
    H = hue_kernels.get_hue(RGB)

    # Rounding can reach 360 (1.0 normalized), which is the same hue as 0. Wrap in the output's own scale.
    H = outputs.return_scale((H,), output, scales=360)
    if isinstance(H, ndarray):
        return numeric.wrap_hue_array(H[:, 0], 1 if output == ScaleOut.NORMALIZED else 360)
    H, = H
    return numeric.wrap_hue(H, 1) if output == ScaleOut.NORMALIZED else numeric.wrap_hue(H)
