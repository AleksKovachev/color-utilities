"""The checks of the options of the transfer functions

The kernels never call them. The public transfer functions check their own options, and the conversions check the \
    ones they pass on with `check_options`: once per call, before any kernel runs.
"""
# pylint: disable=invalid-name
from collections.abc import Callable
from functools import partial
from math import e, exp, inf, log
from typing import Final

from ..._internal import inputs
from ...data.arri_logc3 import DATA_ALEXA_LOG_C_CURVE_CONVERSION
from ...options import Negatives

# The only depths of the transfer functions whose standard limits them
SUPPORTED_DEPTHS: Final[dict[str, tuple[int, ...]]] = {
    "ACESproxy": (10, 12), "ECI": (8, 16), "ERIMM": (8, 12, 16), "Rec2020": (10, 12), "RIMM": (8, 12, 16),
    "ROMM": (8, 12, 16), "scRGB": (16,)}


def check_negatives(negatives: Negatives) -> None:
    """Raises a TypeError if `negatives` isn't a Negatives member"""
    if not isinstance(negatives, Negatives):
        raise TypeError("negatives must be a Negatives member!")


# The numbers are compared directly, which also refuses NaN: check_numbers takes longer than a whole curve
def check_gamma(gamma: int | float) -> None:
    """Raises a ValueError if the exponent of `gamma_function` isn't a finite number above 0"""
    if not 0 < gamma < inf:
        raise ValueError(f"gamma = {gamma} must be a finite number above 0!")


def check_exposure(exposure: int | float) -> None:
    """Raises a ValueError if the maximum exposure of `RIMM` isn't a finite number of 0.018 or more"""
    # The clipping point has to be on the power segment of the curve, which starts at 0.018
    if not 0.018 <= exposure < inf:
        raise ValueError(f"exposure = {exposure} must be a finite number of 0.018 or more!")


def check_exposure_range(exp_min: float, exp_max: float) -> None:
    """Raises a ValueError if `ERIMM` has no curve between the two exposures"""
    # Linear values up to e * exp_min have a straight line, and the logarithm goes from there to exp_max
    if not (0 < exp_min and e * exp_min <= exp_max < inf):
        raise ValueError(f"exp_min = {exp_min} must be above 0, and exp_max = {exp_max} at least {e:.5f} times as large!")


def check_black_offset(black_offset: float) -> None:
    """Raises a ValueError if the black offset of `REDlog` or `REDlogFilm` isn't above 0 and below 1"""
    if not 0 < black_offset < 1:
        raise ValueError(f"black_offset = {black_offset} must be above 0 and below 1!")


def check_TLog(w: int | float, g: int | float, o: int | float) -> None:
    """Raises a ValueError if `FilmLight_TLog` has no curve for these options"""
    if not (0 < w < inf and 0 < g < inf and 0 <= o < 1):
        raise ValueError(f"w = {w} and g = {g} must be finite numbers above 0, and o = {o} from 0 up to 1 (excluded)!")
    # The kernel divides by this
    if 0.7107 + 1.2359 * log(w * g) <= 0:
        raise ValueError(f"w * g = {w * g} is too small for the curve: it must be above {exp(-0.7107 / 1.2359):.4f}!")


def check_LogC3(firmware: int, linear: bool, EI: int) -> None:
    """Raises a TypeError if `linear` isn't True or False, and a ValueError if `ARRI_LogC3` has no parameters for the \
        firmware or the exposure index"""
    tables = DATA_ALEXA_LOG_C_CURVE_CONVERSION
    if linear not in (True, False):
        raise TypeError(f"linear must be True or False, got {linear!r}!")
    if firmware not in tables:
        raise ValueError(f"Firmware version can only be one of {tuple(sorted(tables))}!")
    # Both methods have the same exposure indices
    exposure_indices = tables[firmware]["Linear Scene Exposure Factor"]
    if EI not in exposure_indices:
        raise ValueError(f"Exposure index can only be one of {tuple(sorted(exposure_indices))}!")


def check_method(method: int) -> None:
    """Raises a ValueError if the version of `Log3G10` isn't 1, 2 or 3"""
    if method not in (1, 2, 3):
        raise ValueError("Wrong method input. The method can only be an int number 1, 2 or 3!")


def check_BT1886(name: str, options: dict) -> None:
    """### Checks the options of the BT.1886 curve, which `Rec709` and `Rec2020` take

    ### Args:
        `name` (str): The name of the transfer function, for the error message
        `options` (dict): The given ones of `bt1886`, `LW` and `LB`

    ### Raises:
        TypeError: If there are other options without `bt1886`, or `LW` or `LB` isn't a number
        ValueError: If `LB` is below 0 or `LW` isn't above it
    """
    options = dict(options)
    if not options.pop("bt1886", False):
        if options:
            raise TypeError(f"Unexpected options {list(options)}: {name} takes bt1886, and LW and LB with bt1886=True!")
        return
    # The defaults of apply_BT1886
    LW, LB = inputs.check_numbers((options.get("LW", 1), options.get("LB", 0)), 2, "LW, LB")
    inputs.check_limits((LB,), ((0, inf),), ("LB",))
    if LW <= LB:
        raise ValueError(f"LW = {LW} must be above LB = {LB}!")


# The check of each option, and the options it takes. The ones that are only on or off have none.
OPTION_CHECKS: Final[dict[str, tuple[Callable, tuple[str, ...]]]] = {
    "negatives": (check_negatives, ("negatives",)),
    "gamma": (check_gamma, ("gamma",)),
    "exposure": (check_exposure, ("exposure",)),
    "exp_min": (check_exposure_range, ("exp_min", "exp_max")),
    "exp_max": (check_exposure_range, ("exp_min", "exp_max")),
    "black_offset": (check_black_offset, ("black_offset",)),
    "w": (check_TLog, ("w", "g", "o")),
    "g": (check_TLog, ("w", "g", "o")),
    "o": (check_TLog, ("w", "g", "o")),
    "firmware": (check_LogC3, ("firmware", "linear", "EI")),
    "linear": (check_LogC3, ("firmware", "linear", "EI")),
    "EI": (check_LogC3, ("firmware", "linear", "EI")),
    "method": (check_method, ("method",))}


def check_options(kernel: Callable, options: dict) -> None:
    """### Checks the options that a conversion passes on to the kernel of a transfer function

    An option that the kernel doesn't take isn't refused here: calling the kernel with it raises a TypeError.

    ### Args:
        `kernel` (Callable): The `transfer_kernel` of a color space
        `options` (dict): The given options, and the `depth` when it's given. The defaults of the others are right.

    ### Raises:
        TypeError: If an option has the wrong type
        ValueError: If the transfer function doesn't support the depth or the value of an option
    """
    is_partial = isinstance(kernel, partial)    # gamma_function with the gamma of the color space
    function = kernel.func if is_partial else kernel
    name = function.__name__
    if "depth" in options:
        if name in SUPPORTED_DEPTHS:
            inputs.check_depth(options["depth"], allowed=SUPPORTED_DEPTHS[name])
        if len(options) == 1:
            return
    if name in ("Rec709", "Rec2020"):
        check_BT1886(name, {option: value for option, value in options.items() if option not in ("depth", "negatives")})

    defaults = function.__kwdefaults__ or {}
    if is_partial:
        defaults = {**defaults, **kernel.keywords}
    for option in options:
        if option in defaults and option in OPTION_CHECKS:
            check, names = OPTION_CHECKS[option]
            check(*[options.get(i, defaults[i]) for i in names])
