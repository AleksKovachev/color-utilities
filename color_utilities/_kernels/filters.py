"""The color matrices of the CSS filter functions (Filter Effects Level 1), with no checks and no formatting"""
# pylint: disable=invalid-name
from math import cos, radians, sin

from ..types import Triplet, TupleTriplet


def apply_color_matrix(RGB: Triplet, matrix: tuple) -> TupleTriplet:
    """### Multiplies normalized R, G, B by a 3x3 matrix and clamps the result to range 0-1

    Filter Effects clamps the result of every filter primitive to the allowed range.

    ### Args:
        `RGB` (Triplet): R, G, B in range 0-1
        `matrix` (tuple): 3 rows of 3 coefficients

    ### Returns:
        TupleTriplet: The new R, G, B as floats in range 0-1

    ### References:
        - Filter Effects 1, the filter primitives overview: \
            https://www.w3.org/TR/filter-effects-1/#FilterPrimitivesOverviewIntro
    """
    return tuple(min(max(sum(coefficient * channel for coefficient, channel in zip(row, RGB)), 0.0), 1.0)
                 for row in matrix)


def get_saturate_matrix(amount: float) -> tuple:
    """### The feColorMatrix "saturate" matrix of Filter Effects Level 1

    The coefficients 0.213, 0.715 and 0.072 are luminance weights. Each row adds up to 1, so greys stay grey.

    ### Args:
        `amount` (float): 0 gives grey, 1 leaves the color as it is and values above 1 oversaturate it

    ### Returns:
        tuple: 3 rows of 3 coefficients

    ### References:
        - Filter Effects 1, feColorMatrix "saturate": \
            https://www.w3.org/TR/filter-effects-1/#attr-valuedef-type-saturate
    """
    return ((0.213 + 0.787 * amount, 0.715 - 0.715 * amount, 0.072 - 0.072 * amount),
            (0.213 - 0.213 * amount, 0.715 + 0.285 * amount, 0.072 - 0.072 * amount),
            (0.213 - 0.213 * amount, 0.715 - 0.715 * amount, 0.072 + 0.928 * amount))


def get_hue_rotate_matrix(degrees: float) -> tuple:
    """### The feColorMatrix "hueRotate" matrix of Filter Effects Level 1

    It rotates the color around the grey axis while keeping its luminance. Each row adds up to 1, so greys \
        stay grey.

    ### Args:
        `degrees` (float): The rotation angle

    ### Returns:
        tuple: 3 rows of 3 coefficients

    ### References:
        - Filter Effects 1, feColorMatrix "hueRotate": \
            https://www.w3.org/TR/filter-effects-1/#attr-valuedef-type-huerotate
    """
    cos_angle, sin_angle = cos(radians(degrees)), sin(radians(degrees))
    luminance = (0.213, 0.715, 0.072)
    cos_part = ((0.787, -0.715, -0.072), (-0.213, 0.285, -0.072), (-0.213, -0.715, 0.928))
    sin_part = ((-0.213, -0.715, 0.928), (0.143, 0.140, -0.283), (-0.787, 0.715, 0.072))
    return tuple(tuple(base + cos_angle * cos_value + sin_angle * sin_value
                       for base, cos_value, sin_value in zip(luminance, cos_row, sin_row))
                 for cos_row, sin_row in zip(cos_part, sin_part))
