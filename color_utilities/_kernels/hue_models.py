"""The math of the hue models on normalized floats, with no checks and no formatting"""
# pylint: disable=invalid-name
from math import sqrt
from typing import Final

from numpy import array, ndarray
from numpy.linalg import inv

from .._internal import numeric

MATRIX_RGB_TO_YC1C2: Final[ndarray] = array((
    (0.2126, 0.7152, 0.0722),
    (1, -0.5, -0.5),
    (0, -sqrt(3) / 2, sqrt(3) / 2)))
MATRIX_YC1C2_TO_RGB: Final[ndarray] = inv(MATRIX_RGB_TO_YC1C2)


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
        - The same page, with half the chroma: https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_RGB_alternative
        - CSS Color 4, 7.1 (hslToRgb): https://www.w3.org/TR/css-color-4/#hsl-to-rgb
    """
    H6 = H * 6  # The 60-degree region of the hue, in range 0-6 (6 excluded)
    # The smallest and the largest of R, G and B are half the chroma below and above the lightness,
    # and the hue sets where the middle one is between them. Adding to L directly rounds less than
    # building the color from 0 and shifting it to match the lightness.
    half_chroma = S * min(L, 1 - L)
    smallest = L - half_chroma
    largest = L + half_chroma
    middle = L + half_chroma * (1 - 2 * abs(H6 % 2 - 1))

    if H6 < 1:
        return largest, middle, smallest
    if H6 < 2:
        return middle, largest, smallest
    if H6 < 3:
        return smallest, largest, middle
    if H6 < 4:
        return smallest, middle, largest
    if H6 < 5:
        return middle, smallest, largest
    return largest, smallest, middle
