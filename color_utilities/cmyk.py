"""Approximate conversions between RGB and CMYK, without color management"""
# pylint: disable=invalid-name, unpacking-non-sequence

# TODO: Make the CMYK calculations more accurate by converting through XYZ with ICC profiles of the
#   inks and paper (rendering intents, black point compensation)

from ._internal import inputs, outputs
from ._kernels import cmyk as cmyk_kernels
from .options import RGBOut, ScaleOut, CMYKFormula
from .types import AnyColor, HexOrTuple, NumericColor, CMYKColor

__all__ = ["RGB_to_CMYK_approx", "CMYK_to_RGB_approx"]


def RGB_to_CMYK_approx(*color: AnyColor, depth: int = 8, formula = CMYKFormula.MULTIPLICATIVE,
                       output = ScaleOut.ROUND) -> CMYKColor:
    """### Takes a color and returns its approximate CMYK (Cyan, Magenta, Yellow, Key) representation

    #### N/B: This is a device CMYK formula without color management. It works on the RGB values \
        directly, so no white point, inks or paper are involved. Color-managed applications \
        convert through an ICC output profile, so their results differ and depend on the output device.

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `formula` (CMYKFormula, optional): MULTIPLICATIVE or POSTSCRIPT (see CMYKFormula). Defaults to MULTIPLICATIVE.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. The scale is 0-100.

    ### Returns:
        CMYKColor: Cyan, Magenta, Yellow, Key

    ### References:
        - Adobe PostScript Language Reference, 3rd edition, 7.2.3 (the POSTSCRIPT formula): \
            https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        - ISO 32000-1:2008 (PDF 1.7), 10.3.4 (the POSTSCRIPT formula): \
            https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
    """
    # Check color integrity
    RGB = inputs.check_color(color, normalized=True, depth=depth)
    if not isinstance(formula, CMYKFormula):
        raise TypeError("formula must be a CMYKFormula member!")

    return outputs.return_scale(cmyk_kernels.RGB_to_CMYK_approx(RGB, formula), output)


def CMYK_to_RGB_approx(*CMYK: NumericColor, depth: int = 8, formula = CMYKFormula.MULTIPLICATIVE,
                       output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts CMYK to approximate RGB values

    #### N/B: This is a device CMYK formula without color management. It works on the CMYK values \
        directly, so no white point, inks or paper are involved. Color-managed applications \
        convert through an ICC output profile, so their results differ and depend on the output device.

    ### Args:
        `CMYK` (NumericColor): Consecutive values either int in range 0-100 or float in range 0-1 \
            or a CMYK list/tuple(C, M, Y, K) with the same values.
        `depth` (int): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `formula` (CMYKFormula, optional): MULTIPLICATIVE or POSTSCRIPT (see CMYKFormula). Defaults to MULTIPLICATIVE.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - Adobe PostScript Language Reference, 3rd edition, 7.2.4 (the POSTSCRIPT formula): \
            https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        - ISO 32000-1:2008 (PDF 1.7), 10.3.5 (the POSTSCRIPT formula): \
            https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
    """
    depth = inputs.check_depth(depth)
    # Check values integrity
    CMYK = inputs.check_CMYK(CMYK)
    if not isinstance(formula, CMYKFormula):
        raise TypeError("formula must be a CMYKFormula member!")

    RGB = cmyk_kernels.CMYK_to_RGB_approx(CMYK, formula)
    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, output=output)
