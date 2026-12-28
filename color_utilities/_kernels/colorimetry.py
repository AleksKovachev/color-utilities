"""The check of the illuminants, observers, color spaces and adaptation methods, which reads the data tables"""
# pylint: disable=invalid-name
from ..constants import Adaptation, ColorSpace, Illuminant, Observer
from ..data.color_spaces import COLOR_SPACES as CS
from ..data.illuminants import ILLUMINANTS


def check_colorimetry(
    *,
    illuminant: Illuminant | None = None,
    observer: Observer | None = None,
    color_space: ColorSpace | None = None,
    adaptation: Adaptation | None = None) -> tuple:
    """### Checks that the arguments are members of their enums, and that the illuminant has values \
        for the observer

    ### Args:
        `illuminant` (Illuminant): The illuminant
        `observer` (Observer): The observer
        `color_space` (ColorSpace): The color space
        `adaptation` (Adaptation): The adaptation method

    ### All arguments default to None so the function can be used for any combination of them

    ### Raises:
        TypeError: If an argument isn't a member of its enum
        ValueError: If the illuminant has no values for the observer

    ### Returns:
        tuple: Always 5 values: (illuminant, observer, color_space, adaptation, rgb_illum), where rgb_illum is \
            the illuminant of the chosen color_space. With the 10° observer, ICC_D50 and CSS_D50 become D50, \
            and CSS_D65 becomes D65. Arguments that weren't given (and rgb_illum without a color_space) are None.
    """
    if illuminant is not None and not isinstance(illuminant, Illuminant):
        raise TypeError(f"Illuminant must be an Illuminant member, one of: {[i.name for i in Illuminant]}")
    if observer is not None and not isinstance(observer, Observer):
        raise TypeError(f"Observer must be an Observer member, one of: {[i.name for i in Observer]}")
    if adaptation is not None and not isinstance(adaptation, Adaptation):
        raise TypeError(f"Adaptation must be an Adaptation member, one of: {[i.name for i in Adaptation]}")
    if color_space is not None and not isinstance(color_space, ColorSpace):
        raise TypeError("Color space must be a ColorSpace member!")

    if illuminant is not None:
        # ICC_D50, CSS_D50 and CSS_D65 are D50 and D65 rounded for the 2° observer. For 10°,
        # use the 10° values of D50 and D65.
        if observer is Observer.DEG_10 and illuminant in (Illuminant.ICC_D50, Illuminant.CSS_D50):
            illuminant = Illuminant.D50
        if observer is Observer.DEG_10 and illuminant is Illuminant.CSS_D65:
            illuminant = Illuminant.D65
        # Not every illuminant has values for the 10° observer. Without an observer, any illuminant
        # passes (the 2° table has them all).
        if illuminant not in ILLUMINANTS[observer or Observer.DEG_2]:
            raise ValueError(f"Illuminant {illuminant.name} has no {observer.value}° values! "
                             f"Please choose from:\n{[i.name for i in ILLUMINANTS[observer]]}")

    rgb_illum = None if color_space is None else CS[color_space]["illuminant"]
    return illuminant, observer, color_space, adaptation, rgb_illum
