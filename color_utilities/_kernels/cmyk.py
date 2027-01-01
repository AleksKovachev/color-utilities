"""The math of the approximate CMYK formulas on normalized floats, with no checks and no formatting

The functions also take one array for each value of a color, for many colors at once, and return the same form.
"""
# pylint: disable=invalid-name
from numpy import maximum, minimum, ndarray, where

from ..options import CMYKFormula
from ..types import CMYKColor, Triplet


def RGB_to_CMYK_approx(RGB: Triplet, formula: CMYKFormula) -> tuple[float, float, float, float]:
    """### Returns the CMYK values of an RGB color, without color management

    ### Args:
        `RGB` (Triplet): Red, Green, Blue in range 0-1
        `formula` (CMYKFormula): The formula, see `CMYKFormula`

    ### Returns:
        tuple[float, float, float, float]: Cyan, Magenta, Yellow, Key, in range 0-1

    ### References:
        - Adobe PostScript Language Reference, 3rd edition, 7.2.3 (the POSTSCRIPT formula): \
            https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        - ISO 32000-1:2008 (PDF 1.7), 10.3.4 (the POSTSCRIPT formula): \
            https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
    """
    R, G, B = RGB
    # The black key
    is_array = isinstance(R, ndarray)
    K = 1 - (maximum(maximum(R, G), B) if is_array else max(R, G, B))

    if formula is CMYKFormula.POSTSCRIPT:
        # PostScript Language Reference 7.2.3 and ISO 32000-1 10.3.4, with black generation and
        # undercolor removal equal to K. Their clamps to 0-1 never apply here: 0 <= 1 - R - K <= 1.
        return (1 - R) - K, (1 - G) - K, (1 - B) - K, K
    # Black (K = 1) is all key: there's no color left for C, M and Y, and 1 - K would be 0
    if is_array:
        color = where(K == 1, 1, 1 - K)     # Without the black, and never 0
        return (1 - R - K) / color, (1 - G - K) / color, (1 - B - K) / color, K
    if K == 1:
        return 0.0, 0.0, 0.0, K
    return (1 - R - K) / (1 - K), (1 - G - K) / (1 - K), (1 - B - K) / (1 - K), K


def CMYK_to_RGB_approx(CMYK: CMYKColor, formula: CMYKFormula) -> tuple[float, float, float]:
    """### Returns the R, G, B values of a CMYK color, without color management

    ### Args:
        `CMYK` (CMYKColor): Cyan, Magenta, Yellow, Key, in range 0-1
        `formula` (CMYKFormula): The formula, see `CMYKFormula`

    ### Returns:
        tuple[float, float, float]: Red, Green, Blue, in range 0-1

    ### References:
        - Adobe PostScript Language Reference, 3rd edition, 7.2.4 (the POSTSCRIPT formula): \
            https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        - ISO 32000-1:2008 (PDF 1.7), 10.3.5 (the POSTSCRIPT formula): \
            https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
    """
    C, M, Y, K = CMYK
    if formula is CMYKFormula.POSTSCRIPT:
        # PostScript Language Reference 7.2.4 and ISO 32000-1 10.3.5
        if isinstance(K, ndarray):
            return 1 - minimum(1, C + K), 1 - minimum(1, M + K), 1 - minimum(1, Y + K)
        return 1 - min(1, C + K), 1 - min(1, M + K), 1 - min(1, Y + K)
    return (1 - C) * (1 - K), (1 - M) * (1 - K), (1 - Y) * (1 - K)
