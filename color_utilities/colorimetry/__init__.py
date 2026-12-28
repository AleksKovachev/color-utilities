"""Colorimetry: the conversions between RGB, XYZ, the CIE color spaces and Oklab (`rgb_xyz`, `cie` \
    and `oklab`), the conversions of XYZ values between whites (`adaptation`) and the matrices \
    between RGB and XYZ (`matrices`). Every function can be imported from the package itself.
"""
from . import cie, matrices, rgb_xyz
# Other names, so pylint doesn't take variables named adaptation and oklab for these after an import *
from . import adaptation as adaptation_module, oklab as oklab_module
from .adaptation import *
from .cie import *
from .matrices import *
from .oklab import *
from .rgb_xyz import *

__all__ = [*adaptation_module.__all__, *matrices.__all__, *rgb_xyz.__all__, *cie.__all__, *oklab_module.__all__]
del adaptation_module, oklab_module
