"""This is a collection of useful functions for working with colors

`from color_utilities import *` gives the functions most work needs, the options, the types, the \
    settings and the `Color` class. The rest is in `colorimetry`, `video`, `transfer_functions`, \
    `research_models`, `kernels` and `data`.

A wrong color or argument raises a TypeError when its type is wrong, and a ValueError when its value \
    is. The docstrings list the errors that are special to a function. `kernels` checks nothing.
"""
# Reached by name, not exported. `data` needs no import here, since colorimetry loads it.
from color_utilities import colorimetry, kernels, research_models, transfer_functions, video
from color_utilities import (rgb, hue_models, cmyk, perceptual, measure, adjust, mixing, schemes, blur, lut, types,
                             color_class)
# Another name, so pylint doesn't take a variable named options for this module after an import *
from color_utilities import options as options_module
# The settings object and convert take the names of their modules, so the modules are reached under other names
from color_utilities import settings as settings_module
from color_utilities import convert as convert_module
from color_utilities.rgb import *
from color_utilities.hue_models import *
from color_utilities.cmyk import *
from color_utilities.perceptual import *
from color_utilities.measure import *
from color_utilities.adjust import *
from color_utilities.mixing import *
from color_utilities.schemes import *
from color_utilities.blur import *
from color_utilities.lut import *
from color_utilities.options import *
from color_utilities.types import *
from color_utilities.settings import *
from color_utilities.convert import *
from color_utilities.color_class import *

__all__ = [
    *rgb.__all__, *hue_models.__all__, *cmyk.__all__, *perceptual.__all__, *measure.__all__, *adjust.__all__,
    *mixing.__all__, *schemes.__all__, *blur.__all__, *lut.__all__, *options_module.__all__, *types.__all__,
    *settings_module.__all__, *convert_module.__all__, *color_class.__all__]
del options_module, settings_module, convert_module
