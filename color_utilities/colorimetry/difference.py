"""Color differences: CIEDE2000 and deltaEOK"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import dist, inf

import numpy
from numpy import ndarray

from .._internal import arrays, inputs
from .._kernels import difference as difference_kernels
from ..settings import settings
from ..types import NumericColor

__all__ = ["get_DeltaE2000", "get_DeltaE_OK"]


def get_DeltaE2000(
    LAB1: NumericColor,
    LAB2: NumericColor,
    kL: int | float = 1,
    kC: int | float = 1,
    kH: int | float = 1) -> float | ndarray:
    """### Returns the CIEDE2000 color difference (delta E00) of two CIE L*a*b* colors

    How different the two colors look: 0 for the same color, and more the more they differ. \
        CSS Color 4 takes 2 as a difference just big enough to see. The order of the colors doesn't \
        matter. Both colors need the same white and observer.

    ### Args:
        `LAB1` (NumericColor): The first L*a*b* color, a tuple/list of 3 int or float values: L* 0 \
            or more (white=100; below 0 only for imaginary colors), a* and b* with no fixed range. Or a \
            numpy array of many colors, such as an image, which gives an array with one value for each color.
        `LAB2` (NumericColor): The second L*a*b* color, in the same form. Two arrays need the same shape, and each \
            color is compared with the one at its place in the other array. A single color is compared with each \
            color of an array.
        `kL` (int | float, optional): The weight of the lightness difference, above 0. A larger value makes it \
            count less, for an industry that judges lightness differences differently. Defaults to 1.
        `kC` (int | float, optional): The same for the chroma difference, above 0. Defaults to 1.
        `kH` (int | float, optional): The same for the hue difference, above 0. Defaults to 1.

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If a color doesn't have 3 values, a value is NaN or infinite, a weight isn't \
            above 0, two arrays have different shapes, or an L* is below 0 while \
            `settings.allow_imaginary_colors` is False

    ### Returns:
        float | ndarray: The difference, 0 or more

    ### References:
        - CIE 015:2018, 8.3.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Sharma, Wu and Dalal 2005, the implementation notes and test data: \
            https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/
        - CSS Color 4, 14.2.1, a difference of 2 as just big enough to see: \
            https://www.w3.org/TR/css-color-4/#GMA-Binary-local-MINDE
    """
    if isinstance(LAB1, ndarray) or isinstance(LAB2, ndarray):
        return arrays.convert_array(get_DeltaE2000, LAB1, LAB2, kL=kL, kC=kC, kH=kH)
    LAB1, LAB2 = inputs.check_Lab(LAB1), inputs.check_Lab(LAB2)
    weights = inputs.check_numbers((kL, kC, kH), 3, "kL, kC, kH")
    if not all(i > 0 for i in weights):
        raise ValueError(f"kL, kC and kH must be above 0, got {weights}!")

    return difference_kernels.get_DeltaE2000(LAB1, LAB2, *weights)


def get_DeltaE_OK(OKLAB1: NumericColor, OKLAB2: NumericColor) -> float | ndarray:
    """### Returns the deltaEOK color difference of two Oklab colors, as CSS Color 4 defines it

    How different the two colors look: 0 for the same color, and about 0.02 for a difference just \
        big enough to see (CSS's gamut mapping uses that). The order of the colors doesn't matter.

    ### Args:
        `OKLAB1` (NumericColor): The first Oklab color, a tuple/list of 3 int or float values: L 0 or \
            more (0 at black, 1 at white; below 0 only for imaginary colors), a and b with no fixed range. Or a \
            numpy array of many colors, such as an image, which gives an array with one value for each color.
        `OKLAB2` (NumericColor): The second Oklab color, in the same form. Arrays work as in `get_DeltaE2000`.

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If a color doesn't have 3 values, a value is NaN or infinite, two arrays have different \
            shapes, or an L is below 0 while `settings.allow_imaginary_colors` is False

    ### Returns:
        float | ndarray: The difference, 0 or more

    ### References:
        - CSS Color 4, 20.3: https://www.w3.org/TR/css-color-4/#color-difference-OK
    """
    if isinstance(OKLAB1, ndarray) or isinstance(OKLAB2, ndarray):
        return arrays.convert_array(get_DeltaE_OK, OKLAB1, OKLAB2)
    OKLAB1 = inputs.check_numbers(OKLAB1, 3, "L, a, b")
    OKLAB2 = inputs.check_numbers(OKLAB2, 3, "L, a, b")
    if not settings.allow_imaginary_colors:
        for OKLAB in (OKLAB1, OKLAB2):
            inputs.check_limits((OKLAB[0],), ((0, inf),), ("L",))

    # deltaEOK = (dL^2 + da^2 + db^2)^(1/2), the Euclidean distance in Oklab
    if isinstance(OKLAB1[0], ndarray) or isinstance(OKLAB2[0], ndarray):
        return numpy.sqrt(sum((i - j) ** 2 for i, j in zip(OKLAB1, OKLAB2)))
    return dist(OKLAB1, OKLAB2)
