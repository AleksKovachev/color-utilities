"""The math of CMYK on normalized floats, with no checks and no formatting"""
# pylint: disable=invalid-name
from ..options import CMYKFormula


def RGB_to_CMYK(R: float, G: float, B: float, formula: CMYKFormula) -> tuple[float, float, float, float]:
    """### Returns the CMYK values of an RGB color, without color management

    ### Args:
        `R` (float): Red in range 0-1
        `G` (float): Green in range 0-1
        `B` (float): Blue in range 0-1
        `formula` (CMYKFormula): The formula, see `CMYKFormula`

    ### Returns:
        tuple[float, float, float, float]: Cyan, Magenta, Yellow, Key, in range 0-1

    ### References:
        - Adobe PostScript Language Reference, 3rd edition, 7.2.3 (the POSTSCRIPT formula): \
            https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        - ISO 32000-1:2008 (PDF 1.7), 10.3.4 (the POSTSCRIPT formula): \
            https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
    """
    # The black key
    K = 1 - max(R, G, B)

    if formula is CMYKFormula.POSTSCRIPT:
        # PostScript Language Reference 7.2.3 and ISO 32000-1 10.3.4, with black generation and
        # undercolor removal equal to K. Their clamps to 0-1 never apply here: 0 <= 1 - R - K <= 1.
        return (1 - R) - K, (1 - G) - K, (1 - B) - K, K
    # Black (K = 1) is all key: there's no color left for C, M and Y, and 1 - K would be 0
    if K == 1:
        return 0.0, 0.0, 0.0, K
    return (1 - R - K) / (1 - K), (1 - G - K) / (1 - K), (1 - B - K) / (1 - K), K


def CMYK_to_RGB(C: float, M: float, Y: float, K: float, formula: CMYKFormula) -> tuple[float, float, float]:
    """### Returns the R, G, B values of a CMYK color, without color management

    ### Args:
        `C` (float): Cyan in range 0-1
        `M` (float): Magenta in range 0-1
        `Y` (float): Yellow in range 0-1
        `K` (float): Key in range 0-1
        `formula` (CMYKFormula): The formula, see `CMYKFormula`

    ### Returns:
        tuple[float, float, float]: Red, Green, Blue, in range 0-1

    ### References:
        - Adobe PostScript Language Reference, 3rd edition, 7.2.4 (the POSTSCRIPT formula): \
            https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        - ISO 32000-1:2008 (PDF 1.7), 10.3.5 (the POSTSCRIPT formula): \
            https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
    """
    if formula is CMYKFormula.POSTSCRIPT:
        # PostScript Language Reference 7.2.4 and ISO 32000-1 10.3.5
        return 1 - min(1, C + K), 1 - min(1, M + K), 1 - min(1, Y + K)
    return (1 - C) * (1 - K), (1 - M) * (1 - K), (1 - Y) * (1 - K)
