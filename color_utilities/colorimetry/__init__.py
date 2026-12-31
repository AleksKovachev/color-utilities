"""Colorimetry: the conversions between RGB, XYZ, the CIE color spaces and Oklab (`rgb_xyz`, `cie` \
    and `oklab`), the conversions of XYZ values between whites (`adaptation`), the matrices \
    between RGB and XYZ (`matrices`), the color differences (`difference`), the gamuts of the \
    RGB color spaces (`gamut`) and the conversions with ICC profiles (`icc`). Every function can \
    be imported from the package itself.
"""
from . import cie, difference, icc, matrices, rgb_xyz
# Other names, so pylint doesn't take variables named adaptation, gamut and oklab for these after an import *
from . import adaptation as adaptation_module, gamut as gamut_module, oklab as oklab_module
from .adaptation import *
from .cie import *
from .difference import *
from .gamut import *
from .icc import *
from .matrices import *
from .oklab import *
from .rgb_xyz import *

__all__ = [*adaptation_module.__all__, *matrices.__all__, *rgb_xyz.__all__, *cie.__all__, *oklab_module.__all__,
           *difference.__all__, *gamut_module.__all__, *icc.__all__]
del adaptation_module, gamut_module, oklab_module
