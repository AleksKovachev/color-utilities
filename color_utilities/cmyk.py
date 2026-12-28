"""Conversions between RGB and CMYK, without color management"""
# pylint: disable=invalid-name, unpacking-non-sequence

# TODO: Make the CMYK calculations more accurate by converting through XYZ with ICC profiles of the
#   inks and paper (rendering intents, black point compensation)

from ._internal import inputs, outputs
from .options import RGBOut, ScaleOut, CMYKFormula
from .types import AnyColor, HexOrTuple, NumericColor, CMYKColor

__all__ = ["RGB_to_CMYK", "CMYK_to_RGB"]


def RGB_to_CMYK(*color: AnyColor, depth: int = 8, formula = CMYKFormula.MULTIPLICATIVE,
                output = ScaleOut.ROUND) -> CMYKColor:
    """### Takes a color and returns its CMYK (Cyan, Magenta, Yellow, Key) representation

    #### N/B: This is a device CMYK formula without color management. It works on the RGB values \
        directly, so no white point, inks or paper are involved. Color-managed applications \
        convert through an ICC output profile, so their results differ and depend on the output device.

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either \
                int in range 0-255 or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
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
    R, G, B = inputs.check_color(color, normalized=True, depth=depth)

    # Calculate the black key
    K = 1 - max(R, G, B)

    if formula == CMYKFormula.POSTSCRIPT:
        # PostScript Language Reference 7.2.3 and ISO 32000-1 10.3.4, with black generation and
        # undercolor removal equal to K. Their clamps to 0-1 never apply here: 0 <= 1 - R - K <= 1.
        C, M, Y = (1 - R) - K, (1 - G) - K, (1 - B) - K
    elif formula != CMYKFormula.MULTIPLICATIVE:
        raise TypeError("formula must be a CMYKFormula member!")
    # Black (K = 1) is all key: there's no color left for C, M and Y, and 1 - K would be 0
    elif K == 1:
        C = M = Y = 0.0
    else:
        # Calculate the cyan
        C = (1 - R - K) / (1 - K)

        # Calculate the magenta
        M = (1 - G - K) / (1 - K)

        # Calculate the yellow
        Y = (1 - B - K) / (1 - K)

    return outputs.return_scale((C, M, Y, K), output)


def CMYK_to_RGB(*CMYK: NumericColor, formula = CMYKFormula.MULTIPLICATIVE, output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts CMYK to RGB values

    #### N/B: This is a device CMYK formula without color management. It works on the CMYK values \
        directly, so no white point, inks or paper are involved. Color-managed applications \
        convert through an ICC output profile, so their results differ and depend on the output device.

    ### Args:
        `CMYK` (NumericColor): Consecutive values either int in range 0-100 or float in range 0-1 \
            or a CMYK list/tuple(C, M, Y, K) with the same values.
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
    # Check values integrity
    CMYK = inputs.check_numbers(CMYK, 4, "C, M, Y, K")

    # Normalized values: ints are percentages (0-100), floats are already normalized (0-1)
    if all(isinstance(i, int) for i in CMYK):
        C, M, Y, K = (i / 100 for i in CMYK)
    elif all(isinstance(i, float) for i in CMYK):
        C, M, Y, K = CMYK
    else:
        raise TypeError("All elements should be the same type: int (0-100) or float (0-1)!")
    if not all(0 <= i <= 1 for i in (C, M, Y, K)):
        raise ValueError("CMYK values must be in range 0-100 (int) or 0-1 (float)!")

    # Calculate R, G, B
    if formula == CMYKFormula.POSTSCRIPT:
        # PostScript Language Reference 7.2.4 and ISO 32000-1 10.3.5
        R, G, B = (1 - min(1, i + K) for i in (C, M, Y))
    elif formula == CMYKFormula.MULTIPLICATIVE:
        R = (1 - C) * (1 - K)
        G = (1 - M) * (1 - K)
        B = (1 - Y) * (1 - K)
    else:
        raise TypeError("formula must be a CMYKFormula member!")

    return outputs.return_RGB((R, G, B), normalized_input=True, output=output)
