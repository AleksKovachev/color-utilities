"""Color differences: CIEDE2000, the older formulas CIE 1994, CMC(l:c) and CIE 1976, and deltaEOK"""
# pylint: disable=invalid-name
from math import inf

from numpy import ndarray

from .._internal import arrays, inputs
from .._kernels import difference as difference_kernels
from ..options import CMCWeights
from ..settings import settings
from ..types import NumericColor

__all__ = ["get_DeltaE2000", "get_DeltaE1994", "get_DeltaE_CMC", "get_DeltaE1976", "get_DeltaE_OK"]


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


def get_DeltaE1994(
    reference: NumericColor,
    sample: NumericColor,
    kL: int | float = 1,
    kC: int | float = 1,
    kH: int | float = 1) -> float | ndarray:
    """### Returns the CIE 1994 color difference (delta E94) of two CIE L*a*b* colors

    An older formula, which the CIE replaced with CIEDE2000 (`get_DeltaE2000`). It's for comparing with older \
        results and for standards that ask for it. The order of the colors matters: the chroma of the reference \
        decides how much the differences in chroma and hue count. Both colors need the same white and observer.

    #### N/B: For textiles, some other programs change two more numbers of the formula, which the CIE doesn't give, \
        so their results differ a little from the ones with a `kL` of 2.

    ### Args:
        `reference` (NumericColor): The L*a*b* color to compare with, such as the color that was ordered. The form \
            is the same as in `get_DeltaE2000`, and so are arrays.
        `sample` (NumericColor): The L*a*b* color that is compared, in the same form
        `kL` (int | float, optional): The weight of the lightness difference, above 0. A larger value makes it \
            count less. 2 is usual for textiles. Defaults to 1.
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
        - CIE 015:2018, A.5: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, the numbers for textiles: http://www.brucelindbloom.com/Eqn_DeltaE_CIE94.html
    """
    if isinstance(reference, ndarray) or isinstance(sample, ndarray):
        return arrays.convert_array(get_DeltaE1994, reference, sample, kL=kL, kC=kC, kH=kH)
    reference, sample = inputs.check_Lab(reference), inputs.check_Lab(sample)
    weights = inputs.check_numbers((kL, kC, kH), 3, "kL, kC, kH")
    if not all(i > 0 for i in weights):
        raise ValueError(f"kL, kC and kH must be above 0, got {weights}!")

    return difference_kernels.get_DeltaE1994(reference, sample, *weights)


def get_DeltaE_CMC(
    reference: NumericColor,
    sample: NumericColor,
    weights = CMCWeights.ACCEPTABILITY) -> float | ndarray:
    """### Returns the CMC(l:c) color difference of two CIE L*a*b* colors

    An older formula, made for textiles by the Colour Measurement Committee of the Society of Dyers and \
        Colourists. It's in some ISO standards, but the CIE recommends CIEDE2000 (`get_DeltaE2000`) instead. The \
        order of the colors matters: the lightness, chroma and hue of the reference decide how much each \
        difference counts. Both colors need the same white and observer.

    ### Args:
        `reference` (NumericColor): The L*a*b* color to compare with, such as the color that was ordered. The form \
            is the same as in `get_DeltaE2000`, and so are arrays.
        `sample` (NumericColor): The L*a*b* color that is compared, in the same form
        `weights` (CMCWeights, optional): ACCEPTABILITY, which is CMC(2:1), or PERCEPTIBILITY, which is CMC(1:1) \
            (see `CMCWeights`). Name them with the result, since each gives other values. Defaults to ACCEPTABILITY.

    ### Raises:
        TypeError: If a value isn't a number, or `weights` isn't a CMCWeights member
        ValueError: If a color doesn't have 3 values, a value is NaN or infinite, two arrays have different \
            shapes, or an L* is below 0 while `settings.allow_imaginary_colors` is False

    ### Returns:
        float | ndarray: The difference, 0 or more

    ### References:
        - CIE 015:2018, A.6: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, the uses of the weights: http://www.brucelindbloom.com/Eqn_DeltaE_CMC.html
    """
    if isinstance(reference, ndarray) or isinstance(sample, ndarray):
        return arrays.convert_array(get_DeltaE_CMC, reference, sample, weights=weights)
    reference, sample = inputs.check_Lab(reference), inputs.check_Lab(sample)
    if not isinstance(weights, CMCWeights):
        raise TypeError("weights must be a CMCWeights member!")

    return difference_kernels.get_DeltaE_CMC(reference, sample, *weights.value)


def get_DeltaE1976(LAB1: NumericColor, LAB2: NumericColor) -> float | ndarray:
    """### Returns the CIE 1976 color difference (delta E*ab) of two CIE L*a*b* colors, their distance in L*a*b*

    The oldest and simplest of the formulas, which the CIE replaced with CIEDE2000 (`get_DeltaE2000`). It's for \
        comparing with older results. For saturated colors, it's larger than the difference that is seen. The order \
        of the colors doesn't matter. Both colors need the same white and observer.

    The distance in L*u*v* (delta E*uv) has the same formula, so two L*u*v* colors give it.

    ### Args:
        `LAB1` (NumericColor): The first L*a*b* color. The form is the same as in `get_DeltaE2000`, and so are arrays.
        `LAB2` (NumericColor): The second L*a*b* color, in the same form

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If a color doesn't have 3 values, a value is NaN or infinite, two arrays have different \
            shapes, or an L* is below 0 while `settings.allow_imaginary_colors` is False

    ### Returns:
        float | ndarray: The difference, 0 or more

    ### References:
        - CIE 015:2018, 8.2.1.3 (L*a*b*) and 8.2.2.3 (L*u*v*): \
            https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    if isinstance(LAB1, ndarray) or isinstance(LAB2, ndarray):
        return arrays.convert_array(get_DeltaE1976, LAB1, LAB2)
    LAB1, LAB2 = inputs.check_Lab(LAB1), inputs.check_Lab(LAB2)

    return difference_kernels.get_distance(LAB1, LAB2)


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

    return difference_kernels.get_distance(OKLAB1, OKLAB2)
