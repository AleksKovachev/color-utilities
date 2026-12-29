"""The transfer functions of the color spaces, one family per module: `display`, `hdr`, `photo`, \
    `aces` and `camera`. Every function can be imported from the package itself.

They all take the values, `decode`, `depth` and `output` in this order, and their options by name only.
"""
from . import aces, camera, hdr, photo
# Another name, so pylint doesn't take a variable named display for this module after an import *
from . import display as display_module
from .aces import *
from .camera import *
from .display import *
from .hdr import *
from .photo import *

__all__ = [*display_module.__all__, *hdr.__all__, *photo.__all__, *aces.__all__, *camera.__all__]
del display_module
