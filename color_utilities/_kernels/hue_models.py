"""The math of the hue models on normalized floats, with no checks and no formatting"""
# pylint: disable=invalid-name
from .._internal import numeric


def get_hue(R: float, G: float, B: float) -> float:
    """### Returns the hue of a color, in turns

    ### Args:
        `R` (float): Red in range 0-1
        `G` (float): Green in range 0-1
        `B` (float): Blue in range 0-1

    ### Returns:
        float: The hue in range 0-1 (1 excluded). A gray has no hue and gets 0.

    ### References:
        - Wikipedia, HSL and HSV, hue and chroma: https://en.wikipedia.org/wiki/HSL_and_HSV#Hue_and_chroma
        - CSS Color 4, 7.2 (rgbToHsl): https://www.w3.org/TR/css-color-4/#rgb-to-hsl
    """
    # Get the minimum, maximum and their delta
    Cmax = max(R, G, B)
    Cmin = min(R, G, B)
    delta = Cmax - Cmin

    if delta == 0:
        return 0.0
    # Calculate Hue depending on the color wheel degree of the given color
    if R == Cmax:
        H = 60 * (((G - B) / delta) % 6)
    elif G == Cmax:
        H = 60 * (((B - R) / delta) + 2)
    else:
        H = 60 * (((R - G) / delta) + 4)

    # Float noise like -1e-17 % 6 = 6.0 can reach 360 degrees (1.0 in turns), which is the same hue as 0
    return numeric.wrap_hue(numeric.wrap_hue(H) / 360, 1)


def HSL_to_RGB(H: float, S: float, L: float) -> tuple[float, float, float]:
    """### Returns the R, G, B values of an HSL color

    ### Args:
        `H` (float): Hue in turns, range 0-1 (1 excluded)
        `S` (float): Saturation in range 0-1
        `L` (float): Lightness in range 0-1

    ### Returns:
        tuple[float, float, float]: Red, Green, Blue in range 0-1

    ### References:
        - Wikipedia, HSL and HSV, HSL to RGB: https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_RGB
    """
    # Find Chroma
    C = (1 - abs(2 * L - 1)) * S
    # Find a point (R1, G1, B1) along the bottom three faces of the RGB cube, with the same hue and chroma
    # as our color (using the intermediate value X for the second largest component of this color)
    H6 = H * 6  # The 60-degree region of the hue, in range 0-6 (6 excluded)
    X = C * (1 - abs(H6 % 2 - 1))
    m = L - C / 2

    if H6 < 1:
        R, G, B = C, X, 0
    elif H6 < 2:
        R, G, B = X, C, 0
    elif H6 < 3:
        R, G, B = 0, C, X
    elif H6 < 4:
        R, G, B = 0, X, C
    elif H6 < 5:
        R, G, B = X, 0, C
    else:
        R, G, B = C, 0, X

    # Match lightness
    return R + m, G + m, B + m
