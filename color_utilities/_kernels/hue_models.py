"""The math of the hue models on normalized floats, with no checks and no formatting"""
# pylint: disable=invalid-name
from .. import internal_helpers as ih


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
    return ih.wrap_hue(ih.wrap_hue(H) / 360, 1)
