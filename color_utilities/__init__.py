"""This is a collection of useful functions for working with colors"""
from color_utilities import (rgb, hue_models, cmyk, colorimetry, video, transfer_functions,
                             measure, adjust, mixing, schemes, types, color_class)
# Other names, so pylint doesn't take variables named data and options for these after an import *
from color_utilities import data as data_package, options as options_module
# The settings object takes the name of its module, so the module is reached under another name
from color_utilities import settings as settings_module
from color_utilities.rgb import *
from color_utilities.hue_models import *
from color_utilities.cmyk import *
from color_utilities.colorimetry import *
from color_utilities.video import *
from color_utilities.transfer_functions import *
from color_utilities.data.color_spaces import *
from color_utilities.data.illuminants import *
from color_utilities.data.adaptation_matrices import *
from color_utilities.data.oklab import *
from color_utilities.data.constants import *
from color_utilities.measure import *
from color_utilities.adjust import *
from color_utilities.mixing import *
from color_utilities.schemes import *
from color_utilities.options import *
from color_utilities.types import *
from color_utilities.settings import *
from color_utilities.color_class import *

__all__ = [
    *rgb.__all__, *hue_models.__all__, *cmyk.__all__, *colorimetry.__all__, *video.__all__,
    *transfer_functions.__all__, *measure.__all__, *adjust.__all__, *mixing.__all__, *schemes.__all__,
    *data_package.color_spaces.__all__, *data_package.illuminants.__all__,
    *data_package.adaptation_matrices.__all__, *data_package.oklab.__all__, *data_package.constants.__all__,
    *options_module.__all__, *types.__all__, *settings_module.__all__, *color_class.__all__]
del data_package, options_module, settings_module
