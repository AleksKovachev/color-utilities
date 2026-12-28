"""Colorimetry: the conversions of XYZ values between whites (`adaptation`) and the matrices \
    between RGB and XYZ (`matrices`). Every function can be imported from the package itself.
"""
from . import matrices
# Another name, so pylint doesn't take a parameter named adaptation for this module after an import *
from . import adaptation as adaptation_module
from .adaptation import *
from .matrices import *

__all__ = [*adaptation_module.__all__, *matrices.__all__]
del adaptation_module
