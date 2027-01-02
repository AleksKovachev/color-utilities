"""Records the results of the library's public functions and compares the current results with the record.

The record holds the result of every call in `make_calls`, written by one commit of the library, so every change
to the library can be checked against that commit. It's kept out of git: `write --commit` makes it again.

From the project folder:
    python -m tests.characterization write --commit 165add0   # Write the record from the library at a commit
    python -m tests.characterization write                    # Write it from the library in the working tree
    python -m tests.characterization compare                  # List every result that differs from the record
    python -m tests.characterization prune                    # Remove the calls of removed functions from it

`tests/test_characterization.py` allows the float tolerance below; `compare` lists every difference, down to the
last digit.
"""
# pylint: disable=invalid-name

import argparse
import inspect
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile
import warnings
from collections.abc import Callable
from enum import Enum
from pathlib import Path

import numpy

import color_utilities as library
from color_utilities import (Color, ColorModel, ColorSpace, Gamut, GamutMapping, Illuminant, IndependentSpace,
                             MatrixSource, Observer)

try:
    from .icc_profiles import make_link_profile, make_press_profile, make_spot_profile
except ImportError:     # `get_results_at_commit` runs this file outside its package
    from icc_profiles import make_link_profile, make_press_profile, make_spot_profile

# The packages and modules with public functions the top level doesn't export
ADVANCED_MODULES = ("colorimetry", "video", "transfer_functions", "research_models")
# test_convert.py compares convert with the functions named after the conversions, whose results are recorded
# The functions for files and the ones that take a function are in `tests/test_lut.py`.
NOT_RECORDED = ("convert", "read_cube_file", "write_cube_file", "make_1D_LUT", "make_3D_LUT")
# The color models the functions with a `mode` work in
MODES = (ColorModel.RGB, ColorModel.HSL, ColorModel.HSV, ColorModel.HSP, ColorModel.HSI)

RECORD_PATH = Path(__file__).with_name("characterization.json")
PROJECT_PATH = Path(__file__).resolve().parent.parent
# Two floats match within a relative 1e-12, or an absolute 1e-12 for the values that should be 0
RELATIVE_TOLERANCE = 1e-12
ABSOLUTE_TOLERANCE = 1e-12

#* The inputs of the calls, as tuples of positional arguments, by the name of a function's first parameter.
# "valid": the inputs every output form gets; "variations": the inputs every option gets (in gamut, then out of
# it, where that matters); "invalid": inputs the library should reject.
RGB_INPUTS = {
    "valid": ((0, 0, 0), (255, 255, 255), (128, 128, 128), (255, 128, 64), (18, 200, 90), ("ff8040",),
              ("#4f7bb8",), ("FFF",), (0.2, 0.5, 0.9), (1.0, 0.0, 0.0)),
    "variations": ((255, 128, 64),),
    "invalid": ((), (1, 2), (256, 0, 0), (-1, 0, 0), ("zzzzzz",), ("ff80",), (1, 2, 3, 4, 5), ([1, 2],))}
HUE_INPUTS = {
    "valid": ((0, 0, 0), (0, 0, 100), (215, 43, 52), (20, 100, 50), (359.5, 50, 50), (120, 100, 100),
              (0.6, 0.43, 0.52)),
    "variations": ((20, 100, 50),),
    "invalid": ((1, 2), (400, 50, 50), (20, 150, 50), (-10, 50, 50), ("abc",))}
XYZ_INPUTS = {
    "valid": ((0, 0, 0), (0.9505, 1.0, 1.089), (0.4124, 0.2126, 0.0193), (0.2, 0.3, 0.4), (0.1, 0.05, 0.9),
              (95.05, 100, 108.9)),
    "variations": ((0.2, 0.3, 0.4), (0.1, 0.05, 0.9)),
    "invalid": ((1, 2), (-0.1, 0.5, 0.5), ("x",))}
LAB_INPUTS = {
    "valid": ((0, 0, 0), (100, 0, 0), (50, 20, -30), (53.24, 80.09, 67.2), (50, 100, -100), (75.5, -10.25, 3)),
    "variations": ((50, 20, -30), (50, 100, -100)),
    "invalid": ((1, 2), (-5, 0, 0), (120, 0, 0), ("lab",))}
LCH_INPUTS = {
    "valid": ((0, 0, 0), (100, 0, 0), (50, 40, 250), (60, 100, 30), (50, 150, 320), (70, 20, 400)),
    "variations": ((50, 40, 250), (50, 150, 320)),
    "invalid": ((1, 2), (50, -5, 0), (-5, 10, 10))}
LUV_INPUTS = {
    "valid": ((0, 0, 0), (100, 0, 0), (50, 20, -30), (60, 150, -100), (40, -50, 30)),
    "variations": ((50, 20, -30), (60, 150, -100)),
    "invalid": ((1, 2), (-5, 0, 0), (120, 0, 0))}
OKLAB_INPUTS = {
    "valid": ((0, 0, 0), (1, 0, 0), (0.6, 0.1, -0.1), (0.7, 0.3, 0.3), (0.45, -0.05, 0.02)),
    "variations": ((0.6, 0.1, -0.1), (0.7, 0.3, 0.3)),
    "invalid": ((1, 2), (-0.1, 0, 0), (1.5, 0, 0))}
OKLCH_INPUTS = {
    "valid": ((0, 0, 0), (1, 0, 0), (0.6, 0.15, 250), (0.7, 0.4, 30), (0.5, 0.1, 380)),
    "variations": ((0.6, 0.15, 250), (0.7, 0.4, 30)),
    "invalid": ((1, 2), (0.5, -0.1, 0), (-0.1, 0.1, 0))}
YXY_INPUTS = {
    "valid": ((0, 0.3127, 0.329), (1, 0.3127, 0.329), (0.2, 0.64, 0.33), (0.5, 0.2, 0.1), (100, 0.3127, 0.329)),
    "variations": ((0.2, 0.64, 0.33), (0.5, 0.2, 0.1)),
    "invalid": ((1, 2), (0.5, 0, 0), (-0.5, 0.3, 0.3))}
CMYK_INPUTS = {
    "valid": ((0, 0, 0, 0), (0, 0, 0, 100), (0, 50, 75, 0), (10, 20, 30, 40), (0, 0.5, 0.75, 0)),
    "variations": ((10, 20, 30, 40),),
    "invalid": ((1, 2, 3), (0, 0, 0, 150), (-1, 0, 0, 0))}
YCBCR_INPUTS = {
    "valid": ((16, 128, 128), (235, 128, 128), (81, 90, 240), (0, 0, 0), (255, 255, 255)),
    "variations": ((81, 90, 240),),
    "invalid": ((1, 2), (300, 128, 128))}
DCDM_INPUTS = {
    "valid": ((0, 0, 0), (2000, 2100, 2200), (4095, 4095, 4095)),
    "variations": ((2000, 2100, 2200),),
    "invalid": ((1, 2), (5000, 0, 0))}
# Transfer functions take one sequence
CURVE_INPUTS = {
    "valid": (((0.0, 0.18, 1.0),), ((0.01, 0.5, 0.9),), ((-0.1, 0.5, 1.2),), ((0, 128, 255),), ((0.18,),)),
    "variations": (((0.0, 0.18, 1.0),), ((-0.1, 0.5, 1.2),)),
    "invalid": (((),), (("a", 0.5, 0.5),), (0.5,))}
CURVE_XYZ_INPUTS = {
    "valid": (((0.0, 0.0, 0.0),), ((0.2, 0.3, 0.4),), ((0.9505, 1.0, 1.089),)),
    "variations": (((0.2, 0.3, 0.4),),),
    "invalid": (((),), (("a", 0.5, 0.5),))}
INPUTS_BY_PARAMETER = {
    "color": RGB_INPUTS, "HSV": HUE_INPUTS, "HSL": HUE_INPUTS, "HSI": HUE_INPUTS, "HSP": HUE_INPUTS,
    "HLS": HUE_INPUTS, "HYS": HUE_INPUTS, "IHLS": HUE_INPUTS, "HCL": HUE_INPUTS, "XYZ": XYZ_INPUTS,
    "LAB": LAB_INPUTS, "LCH": LCH_INPUTS, "LUV": LUV_INPUTS, "OKLAB": OKLAB_INPUTS, "OKLCH": OKLCH_INPUTS,
    "Yxy": YXY_INPUTS, "CMYK": CMYK_INPUTS, "YCbCr": YCBCR_INPUTS, "encoded": DCDM_INPUTS}
# Colors in higher bit depths, with their depth
DEEP_RGB_INPUTS = (((1023, 512, 0), 10), ((65535, 32768, 1000), 16), ((4095, 0, 2048), 12))

# The values an option takes besides its default, by the option's name, for options that aren't enums or bools
ALTERNATIVE_VALUES = {
    "factor": (0, 0.25, 1), "steps": (0, 1, 7), "value": (0, 50, 100), "angle": (0, 45, 180),
    "new_colors": (1, 6), "output_colors": (1, 5), "gamma": (2.2,), "Y0": (50,), "exposure": (4,),
    "exp_min": (0.01,), "exp_max": (100,), "kL": (2,), "kC": (2,), "kH": (2,), "firmware": (2,), "EI": (160, 1600),
    "black_offset": (0,), "w": (100,), "g": (10,), "o": (0.1,), "step": (0.05,), "growth": (1.5,),
    "step_variation": (0.1,), "saturation_variation": (0,), "lightness_range": ((0.2, 0.8), (20, 60)),
    "saturation_range": ((0.1, 0.5),), "rows": (3, 4), "columns": (1, 7),
    "row_sigma": (1, -1), "column_sigma": (0, 1.5), "tolerance": (0.5,), "amount": (0.5,), "center_row": (0,),
    "center_column": (1,), "seed": (1,), "target_depth": (10, 16), "alpha": (0.5, 0)}
# The options of each call besides the ones it varies: a seed, so the random schemes repeat
FIXED_OPTIONS = {"seed": 7}

# The pairs of colors of the functions that take two, and the lists of the ones that take several
COLOR_PAIRS = (("ff0000", "0000ff"), ((255, 0, 0), (0, 255, 0)), ("ffffff", "000000"), ((10, 20, 30), "#4f7bb8"))
ALPHA_PAIRS = (((255, 0, 0, 128), (0, 0, 255, 255)), ((255, 0, 0, 0.5), (0, 0, 255)), ("ff000080", "0000ff"),
               ((255, 0, 0), (0, 0, 255)), ((0, 0, 0, 0), (255, 255, 255, 0)))
COLOR_LISTS = (("ff0000", "0000ff"), ((255, 0, 0), (0, 255, 0), (0, 0, 255)), ("ffffff",),
               ("000000", "808080", "ffffff", "ff8040"))
LAB_PAIRS = (((50, 2.6772, -79.7751), (50, 0, -82.7485)), ((50, 0, 0), (50, -1, 2)), ((60, 20, 30), (60, 20, 30)),
             ((22.7233, 20.0904, -46.694), (23.0331, 14.973, -42.5619)))
OKLAB_PAIRS = (((0.6, 0.1, -0.1), (0.62, 0.08, -0.12)), ((0, 0, 0), (1, 0, 0)), ((0.5, 0, 0), (0.5, 0, 0)))
WHITES = ((0.9642, 1.0, 0.8249), (95.047, 100, 108.883), (0.31271, 0.32902, 0.35827))
# Options that default to None and take enum members. A white also takes X, Y, Z values.
ENUM_OPTIONS = {"white": (*Illuminant, *WHITES), "target": tuple(ColorSpace)}
# Made ICC profiles, by the names they have in the record
PROFILES = {"PRESS": make_press_profile(), "LINK": make_link_profile(), "SPOT": make_spot_profile()}
# A small image, by the name it has in the record
IMAGES = {"IMAGE": (numpy.arange(105).reshape(5, 7, 3) * 37 % 256).astype("uint8")}
# A LUT with both tables, by the name it has in the record
LUTS = {"LUT": getattr(library, "LUT", lambda *tables: tables)(     # Older commits don't have LUTs
    numpy.linspace(0, 1, 9)[:, None] ** (0.8, 1, 1.2), (numpy.arange(81).reshape(3, 3, 3, 3) * 37 % 81) / 80)}
SRGB_MATRIX = ((0.4124, 0.3576, 0.1805), (0.2126, 0.7152, 0.0722), (0.0193, 0.1192, 0.9505))

# The functions with inputs of their own, and the options of all their calls
SPECIAL_FUNCTIONS = {
    "get_mean_color": {"inputs": {"valid": COLOR_LISTS, "variations": COLOR_LISTS[1:2], "invalid": ((), ("zz",))}},
    "get_gradient": {"inputs": {"valid": COLOR_LISTS, "variations": COLOR_LISTS[1:2], "invalid": ((), ("zz",))}},
    "interpolate_color": {"inputs": {"valid": COLOR_PAIRS, "variations": COLOR_PAIRS[:1], "invalid": (("zz", "00"),)}},
    "composite_colors": {"inputs": {"valid": ALPHA_PAIRS, "variations": ALPHA_PAIRS[:1], "invalid": (("zz", "00"),)}},
    "interpolate_color_with_alpha": {
        "inputs": {"valid": ALPHA_PAIRS, "variations": ALPHA_PAIRS[:1], "invalid": (("zz", "00"),)}},
    **{name: {"inputs": {"valid": LAB_PAIRS, "variations": LAB_PAIRS[:1], "invalid": (((1, 2), (1, 2, 3)),)}}
       for name in ("get_DeltaE2000", "get_DeltaE1994", "get_DeltaE_CMC", "get_DeltaE1976")},
    "get_DeltaE_OK": {"inputs": {"valid": OKLAB_PAIRS, "variations": OKLAB_PAIRS[:1], "invalid": (((1, 2), (1, 2, 3)),)}},
    "get_max_chroma": {"inputs": {"valid": ((50, 30), (0, 0), (100, 0), (70, 250), (45.2, 264.1)),
                                  "variations": ((70, 250),), "invalid": ((-1, 0), (50, "a"))}},
    "map_into_gamut": {"inputs": {"valid": ((1.2, -0.1, 0.5), (0.5, 0.5, 0.5), (-0.2, 0.3, 1.4), (300, 128, -20)),
                                  "variations": ((1.2, -0.1, 0.5),), "invalid": ((1, 2),)}},
    "Hex_to_RGB": {"inputs": {"valid": (("ff8040",), ("#4f7bb8",), ("FFF",), ("#000",), ("00000000",)),
                              "variations": (("ff8040",),), "invalid": (("zzzzzz",), ("ff80",), ((255, 0, 0),))}},
    "convert_bit_depth": {"options": {"base_depth": 8, "target_depth": 10}},
    "convert_range": {"inputs": {"valid": ((25, (0, 100), (100, 0)), (0.5, (0, 1), (0, 255)), (5, (0, 10), (0, 10))),
                                 "variations": (), "invalid": ((5, (0, 0), (0, 1)), (5, (0,), (0, 1)))}},
    "RGB_to_RGB": {"options": {"source": ColorSpace.SRGB, "target": ColorSpace.DISPLAY_P3}},
    "gamma_function": {"options": {"gamma": 2.2}},
    "DCDM": {"inputs": CURVE_XYZ_INPUTS},
    "get_adaptation_matrix": {"inputs": {"valid": ((WHITES[1], WHITES[0]), (WHITES[0], WHITES[0])),
                                         "variations": ((WHITES[1], WHITES[0]),), "invalid": (((1, 2), WHITES[0]),)}},
    "apply_chromatic_adaptation": {"inputs": {
        "valid": (((0.2, 0.3, 0.4), Illuminant.D65, Illuminant.D50), ((0.2, 0.3, 0.4), Illuminant.A, Illuminant.FL2),
                  ((0.9505, 1.0, 1.089), Illuminant.D65, Illuminant.D65)),
        "variations": (((0.2, 0.3, 0.4), Illuminant.D65, Illuminant.D50),),
        "invalid": (((0.2, 0.3), Illuminant.D65, Illuminant.D50), ((0.2, 0.3, 0.4), "D65", Illuminant.D50))}},
    "estimate_10_degrees": {"inputs": {"valid": ((SRGB_MATRIX, (0.94811, 1.0, 1.07305)),),
                                       "variations": ((SRGB_MATRIX, (0.94811, 1.0, 1.07305)),),
                                       "invalid": ((((1, 2),), (0.94811, 1.0, 1.07305)),)}},
    "get_working_space_matrix": {"inputs": {"valid": tuple((space,) for space in ColorSpace),
                                            "variations": ((ColorSpace.SRGB,), (ColorSpace.ACES2065_1,)),
                                            "invalid": (("sRGB",),)}},
    "get_conversion_matrix": {"inputs": {
        "valid": tuple((ColorSpace.SRGB, space) for space in ColorSpace) + tuple(
            (space, ColorSpace.SRGB) for space in ColorSpace),
        "variations": ((ColorSpace.SRGB, ColorSpace.DISPLAY_P3),), "invalid": ((ColorSpace.SRGB, "P3"),)}},
    **{name: {"options": {"profile": PROFILES["PRESS"]}}
       for name in ("RGB_to_CMYK", "CMYK_to_RGB", "Lab_to_CMYK", "CMYK_to_Lab", "simulate_print")},
    "convert_with_profiles": {"options": {"source": ColorSpace.SRGB, "target": PROFILES["PRESS"]}},
    "convert_with_device_link": {"options": {"profile": PROFILES["LINK"]}},
    **{name: {"inputs": {"valid": ((PROFILES["SPOT"],),), "variations": ((PROFILES["SPOT"],),),
                         "invalid": ((PROFILES["PRESS"],),)}} for name in ("get_named_colors", "get_named_device_colors")},
    **{name: {"inputs": {"valid": ((IMAGES["IMAGE"],),), "variations": ((IMAGES["IMAGE"],),), "invalid": ((5,),)}}
       for name in ("blur_box", "blur_gaussian", "blur_disk", "blur_median", "blur_bilateral", "blur_kuwahara",
                    "blur_zoom", "blur_spin")},
    "apply_LUT": {"inputs": {
        "valid": ((IMAGES["IMAGE"], LUTS["LUT"]), ("ff8040", LUTS["LUT"]), ((0.2, 0.5, 0.9), LUTS["LUT"])),
        "variations": (("ff8040", LUTS["LUT"]),), "invalid": (("ff8040", 5),)}},
    "get_profile_info": {"inputs": {"valid": tuple((profile,) for profile in PROFILES.values()), "variations": (),
                                    "invalid": ((5,),)}}}

#* Colors of the Color class
COLOR_RECEIVERS = (
    ((255, 128, 64), {}), (("4f7bb8",), {"alpha": 0.5}), ((0.2, 0.5, 0.9), {"space": ColorSpace.DISPLAY_P3}),
    ((1023, 512, 0), {"space": ColorSpace.REC_2020, "depth": 10}),
    ((50, 20, -30), {"space": IndependentSpace.LAB}), ((0.6, 0.1, -0.1), {"space": IndependentSpace.OKLAB}),
    ((0.2, 0.3, 0.4), {"space": IndependentSpace.XYZ, "white": Illuminant.D50, "observer": Observer.DEG_10}))
# The values each IndependentSpace gets in the constructor
INDEPENDENT_VALUES = {
    IndependentSpace.XYZ: (0.2, 0.3, 0.4), IndependentSpace.YXY: (0.3, 0.3127, 0.329),
    IndependentSpace.LAB: (50, 20, -30), IndependentSpace.LCHAB: (50, 40, 250), IndependentSpace.LUV: (50, 20, -30),
    IndependentSpace.LCHUV: (50, 40, 250), IndependentSpace.OKLAB: (0.6, 0.1, -0.1),
    IndependentSpace.OKLCH: (0.6, 0.15, 250)}
COLOR_OTHERS = ("0000ff", (10, 20, 30))
# The inputs of the Color methods that take other colors
METHOD_INPUTS = {
    "interpolate_color": tuple((other,) for other in COLOR_OTHERS),
    "interpolate_color_with_alpha": tuple((other,) for other in COLOR_OTHERS),
    "composite_colors": tuple((other,) for other in COLOR_OTHERS),
    **{name: tuple((other,) for other in COLOR_OTHERS)
       for name in ("get_DeltaE2000", "get_DeltaE1994", "get_DeltaE_CMC", "get_DeltaE1976", "get_DeltaE_OK")},
    "get_gradient": (("0000ff",), ("0000ff", (10, 20, 30)), ()),
    "get_mean_color": (("0000ff",), ("0000ff", (10, 20, 30)), ()),
    "convert_to": tuple((space,) for space in (*IndependentSpace, *ColorSpace)),
    "change_settings": ()}
# The options of all calls of some Color methods
METHOD_OPTIONS = {name: {"profile": PROFILES["PRESS"]} for name in ("from_CMYK", "get_CMYK", "simulate_print")}
# Calls run inside settings blocks, with the functions they apply to
SETTINGS_BLOCKS = (
    ({"matrix_source": MatrixSource.PUBLISHED}, ("RGB_to_XYZ", "XYZ_to_RGB", "RGB_to_RGB", "RGB_to_Lab",
                                                 "get_working_space_matrix", "get_conversion_matrix")),
    ({"matrix_source": MatrixSource.CALCULATED_TABLE_WHITE}, ("RGB_to_XYZ", "XYZ_to_RGB", "get_working_space_matrix")),
    ({"allow_imaginary_colors": False}, ("XYZ_to_RGB", "Lab_to_RGB", "Oklab_to_RGB", "RGB_to_XYZ")))


class ColorSpec:
    """A Color made at call time, so a failure to make it is a call's result, with the text of its construction"""

    def __init__(self, *values, **options) -> None:
        self.values, self.options = values, options
        self.text = call_text("Color", values, options)

    def make(self) -> Color:
        """Returns the color"""
        return library.Color(*self.values, **self.options)


def value_text(value) -> str:
    """Returns the text of an argument: enums by name, specs by their construction"""
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, ColorSpec):
        return value.text
    if isinstance(value, bytes):
        return next(name for name, profile in PROFILES.items() if profile == value)
    if isinstance(value, numpy.ndarray):
        return next(name for name, image in IMAGES.items() if value is image)
    if any(value is lut for lut in LUTS.values()):
        return next(name for name, lut in LUTS.items() if value is lut)
    if isinstance(value, tuple):
        return "(" + ", ".join(value_text(item) for item in value) + ("," if len(value) == 1 else "") + ")"
    if isinstance(value, list):
        return "[" + ", ".join(value_text(item) for item in value) + "]"
    return repr(value)


def call_text(name: str, args: tuple, kwargs: dict) -> str:
    """Returns the text of a call, which is its key in the record"""
    arguments = [value_text(argument) for argument in args]
    arguments += [f"{key}={value_text(value)}" for key, value in kwargs.items()]
    return f"{name}({', '.join(arguments)})"


def make_arguments(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """Makes the colors of the specs among the arguments"""
    args = tuple(argument.make() if isinstance(argument, ColorSpec) else argument for argument in args)
    kwargs = {key: value.make() if isinstance(value, ColorSpec) else value for key, value in kwargs.items()}
    return args, kwargs


def get_library_functions() -> dict[str, Callable]:
    """Returns every public function of the library except `NOT_RECORDED`, by name. Older commits export all of them \
        at the top level."""
    functions = {}
    for module in (library, *(getattr(library, name, None) for name in ADVANCED_MODULES)):
        for name in getattr(module, "__all__", ()):
            if inspect.isfunction(getattr(module, name)) and name not in NOT_RECORDED:
                functions[name] = getattr(module, name)
    return functions


LIBRARY_FUNCTIONS = get_library_functions()


class CallList:
    """The calls of the record, by their text, and the names of the functions and methods they call"""

    def __init__(self) -> None:
        self.calls: dict[str, Callable] = {}
        self.names: set[str] = set()

    def add_function(self, name: str, args: tuple, kwargs: dict, settings: dict | None = None) -> None:
        """Adds a call of a library function"""
        text = call_text(name, args, kwargs)
        if settings:
            text = f"with settings({', '.join(f'{key}={value_text(value)}' for key, value in settings.items())}): {text}"

        def call():
            function = LIBRARY_FUNCTIONS[name]
            arguments, options = make_arguments(args, kwargs)
            if settings:
                with library.settings(**settings):
                    return function(*arguments, **options)
            return function(*arguments, **options)
        self.calls[text] = call
        self.names.add(name)

    def add_method(self, receiver: ColorSpec | None, name: str, args: tuple, kwargs: dict) -> None:
        """Adds a call of a Color method, or of a class method when `receiver` is None"""
        prefix = "Color" if receiver is None else receiver.text
        text = f"{prefix}.{call_text(name, args, kwargs)}"

        def call():
            owner = library.Color if receiver is None else receiver.make()
            arguments, options = make_arguments(args, kwargs)
            return getattr(owner, name)(*arguments, **options)
        self.calls[text] = call
        self.names.add(f"Color.{name}")

    def add_constructor(self, spec: ColorSpec) -> None:
        """Adds a call of the Color constructor"""
        self.calls[spec.text] = spec.make
        self.names.add("Color")


def get_options(function: Callable) -> dict[str, inspect.Parameter]:
    """Returns the parameters of a function that have defaults, by name"""
    return {parameter.name: parameter for parameter in inspect.signature(function).parameters.values()
            if parameter.default is not inspect.Parameter.empty and parameter.name != "settings"}


def get_alternatives(parameter: inspect.Parameter) -> tuple:
    """Returns the values an option takes besides its default"""
    default = parameter.default
    if isinstance(default, ColorModel):
        return tuple(member for member in MODES if member is not default)
    if isinstance(default, Enum):
        members = tuple(member for member in type(default) if member is not default)
        return members + WHITES if isinstance(default, Illuminant) else members
    if isinstance(default, bool):
        return (not default,)
    if parameter.name == "depth":
        return (8, 10, 16, 0) if default is None else (10, 16, 0)
    if default is None and parameter.name in ENUM_OPTIONS:
        return ENUM_OPTIONS[parameter.name]
    return ALTERNATIVE_VALUES.get(parameter.name, ())


def get_variations(options: dict[str, inspect.Parameter], fixed: dict) -> list[dict]:
    """Returns the options of the calls that vary one option each, and the gamut, white and observer pairs"""
    variations = []
    for name, parameter in options.items():
        if name in fixed or name == "output":
            continue
        variations += [{name: alternative} for alternative in get_alternatives(parameter)]
    if "gamut" in options and "mapping" in options:
        variations += [{"gamut": Gamut.MAP, "mapping": mapping} for mapping in GamutMapping]
    if "observer" in options:
        for name in ("white", "xyz_white", "lab_white", "luv_white"):
            if name in options:
                variations += [{name: white, "observer": Observer.DEG_10} for white in ENUM_OPTIONS["white"]]
    return variations


def get_fixed_options(function: Callable, fixed: dict) -> dict:
    """Returns the options every call of a function gets: `fixed`, and the ones of FIXED_OPTIONS it takes"""
    options = get_options(function)
    return {**{name: value for name, value in FIXED_OPTIONS.items()
               if name in options and options[name].default is None}, **fixed}


def add_expanded_calls(add: Callable, function: Callable, inputs: dict, fixed: dict) -> None:
    """Adds the calls of one function or method: each valid input in every output form, each option's values on
    the variation inputs, the invalid inputs, and an invalid output form.
    `add` takes the positional arguments and the options of one call."""
    options = get_options(function)
    fixed = get_fixed_options(function, fixed)
    output = options.get("output")
    outputs = list(type(output.default)) if output is not None and isinstance(output.default, Enum) else [None]
    for args in inputs["valid"]:
        for member in outputs:
            add(args, fixed if member is None else {**fixed, "output": member})
    for args in inputs["variations"]:
        for variation in get_variations(options, fixed):
            add(args, {**fixed, **variation})
    for args in inputs["invalid"]:
        add(args, fixed)
    if output is not None and inputs["variations"]:
        add(inputs["variations"][0], {**fixed, "output": "hex"})


def get_inputs(function: Callable) -> dict | None:
    """Returns the inputs of a function, from the name of its first parameter and how it's passed"""
    first = next(iter(inspect.signature(function).parameters.values()), None)
    if first is None:
        return None
    if first.kind is inspect.Parameter.VAR_POSITIONAL:
        return INPUTS_BY_PARAMETER.get(first.name)
    if first.name == "RGB":
        return CURVE_INPUTS
    return None


def add_function_calls(call_list: CallList) -> None:
    """Adds the calls of every public function"""
    for name, function in LIBRARY_FUNCTIONS.items():
        special = SPECIAL_FUNCTIONS.get(name, {})
        inputs = special.get("inputs") or get_inputs(function)
        if inputs is None:
            raise ValueError(f"{name} has no inputs: add it to SPECIAL_FUNCTIONS")

        def add(args, kwargs, name=name):
            call_list.add_function(name, args, kwargs)
        add_expanded_calls(add, function, inputs, special.get("options", {}))
        # The colors in higher bit depths
        if inputs is RGB_INPUTS and "depth" in get_options(function):
            for values, depth in DEEP_RGB_INPUTS:
                add(values, {**get_fixed_options(function, special.get("options", {})), "depth": depth})
    # The functions that work without a profile, with the default one
    for name, function in LIBRARY_FUNCTIONS.items():
        if "profile" in get_options(function):
            for args in get_inputs(function)["valid"]:
                call_list.add_function(name, args, {})
    for settings, names in SETTINGS_BLOCKS:
        for name in names:
            special = SPECIAL_FUNCTIONS.get(name, {})
            inputs = special.get("inputs") or get_inputs(LIBRARY_FUNCTIONS[name])
            for args in inputs["variations"]:
                for space in (ColorSpace.SRGB, ColorSpace.REC_2020, ColorSpace.ADOBE_RGB, ColorSpace.PROPHOTO):
                    kwargs = dict(special.get("options", {}))
                    if "color_space" in get_options(LIBRARY_FUNCTIONS[name]):
                        kwargs["color_space"] = space
                    elif name == "RGB_to_RGB":
                        kwargs["target"] = space
                    call_list.add_function(name, args, kwargs, settings)


def add_color_calls(call_list: CallList) -> None:
    """Adds the calls of the Color class: its constructor, class methods and methods"""
    for args, options in COLOR_RECEIVERS:
        call_list.add_constructor(ColorSpec(*args, **options))
    for space, values in INDEPENDENT_VALUES.items():
        call_list.add_constructor(ColorSpec(*values, space=space))
    for args in RGB_INPUTS["valid"] + RGB_INPUTS["invalid"]:
        call_list.add_constructor(ColorSpec(*args))
    for space in ColorSpace:
        call_list.add_constructor(ColorSpec(0.2, 0.5, 0.9, space=space))
    for options in ({"alpha": 0.5}, {"alpha": 1.5}, {"depth": 10}, {"white": Illuminant.D50},
                    {"observer": Observer.DEG_10}, {"space": "sRGB"}, {"options": {"gamma": 2.2}}):
        call_list.add_constructor(ColorSpec(255, 128, 64, **options))
    receivers = [ColorSpec(*args, **options) for args, options in COLOR_RECEIVERS]
    for name, member in vars(Color).items():
        if name.startswith("_") or not callable(getattr(Color, name)) or isinstance(member, property):
            continue
        if isinstance(member, classmethod):
            method = getattr(Color, name)
            inputs = get_inputs(method)

            def add_class_call(args, kwargs, name=name):
                call_list.add_method(None, name, args, kwargs)
            add_expanded_calls(add_class_call, method, inputs, METHOD_OPTIONS.get(name, {}))
            continue
        method = getattr(Color, name)
        given = METHOD_INPUTS.get(name, ((),))
        for index, receiver in enumerate(receivers):
            def add_method_call(args, kwargs, name=name, receiver=receiver):
                call_list.add_method(receiver, name, args, kwargs)
            # Every receiver gets the inputs in every output form; the first two get the option variations
            inputs = {"valid": given, "variations": given[:1] if index < 2 else (), "invalid": ()}
            add_expanded_calls(add_method_call, method, inputs, METHOD_OPTIONS.get(name, {}))
    # The methods that work without a profile, with the default one
    for args in get_inputs(Color.from_CMYK)["valid"]:
        call_list.add_method(None, "from_CMYK", args, {})
    for receiver in receivers:
        for name in ("get_CMYK", "simulate_print"):
            call_list.add_method(receiver, name, (), {})
    for receiver in receivers[:2]:
        for values in ({"matrix_source": MatrixSource.PUBLISHED}, {"allow_imaginary_colors": False}, {"bad": 1}):
            call_list.add_method(receiver, "change_settings", (), values)
        for args in (("zz",), ((1, 2),)):
            call_list.add_method(receiver, "interpolate_color", args, {})


def make_calls() -> CallList:
    """Returns every call of the record"""
    call_list = CallList()
    add_function_calls(call_list)
    add_color_calls(call_list)
    return call_list


def encode(value):
    """Turns a result into JSON values that keep its types: tuples, enums, numpy values and colors are tagged"""
    if isinstance(value, Enum):
        return {"enum": f"{type(value).__name__}.{value.name}"}
    if isinstance(value, numpy.ndarray):
        return {"ndarray": encode(value.tolist()), "dtype": str(value.dtype)}
    if isinstance(value, numpy.generic):
        return {"numpy": type(value).__name__, "value": encode(value.item())}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, tuple):
        return {"tuple": [encode(item) for item in value]}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {"dict": [[encode(key), encode(item)] for key, item in value.items()]}
    if isinstance(value, Color):
        names = ("space", "values", "white", "observer", "depth", "options", "alpha")
        return {"Color": {name: encode(getattr(value, name)) for name in names}}
    return {"repr": repr(value)}


def run_calls(call_list: CallList | None = None) -> dict[str, object]:
    """Returns the encoded result of every call, by its text. A call that raises gives the exception's type."""
    call_list = call_list or make_calls()
    results = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for text, call in call_list.calls.items():
            try:
                results[text] = encode(call())
            except Exception as error:  # pylint: disable=broad-exception-caught
                results[text] = {"raises": type(error).__name__}
    return results


def compare_values(old, new, path: str, differences: list) -> None:
    """Adds every difference between two encoded results to `differences`, as (path, old, new, within tolerance)"""
    if isinstance(old, float) and isinstance(new, float):
        if old == new or (math.isnan(old) and math.isnan(new)):
            return
        within = math.isclose(old, new, rel_tol=RELATIVE_TOLERANCE, abs_tol=ABSOLUTE_TOLERANCE)
        differences.append((path, old, new, within))
    elif type(old) is not type(new):
        differences.append((path, old, new, False))
    elif isinstance(old, dict):
        if old.keys() != new.keys():
            differences.append((path, old, new, False))
            return
        for key, item in old.items():
            compare_values(item, new[key], f"{path}.{key}", differences)
    elif isinstance(old, list):
        if len(old) != len(new):
            differences.append((path, old, new, False))
            return
        for index, (old_item, new_item) in enumerate(zip(old, new)):
            compare_values(old_item, new_item, f"{path}[{index}]", differences)
    elif old != new:
        differences.append((path, old, new, False))


def compare_results(record: dict, results: dict) -> tuple[list[str], list[str], dict[str, list]]:
    """Returns the calls only the record has, the calls only the results have, and the differences by call"""
    missing = sorted(record.keys() - results.keys())
    added = sorted(results.keys() - record.keys())
    differences = {}
    for text in sorted(record.keys() & results.keys()):
        found = []
        compare_values(record[text], results[text], "", found)
        if found:
            differences[text] = found
    return missing, added, differences


def read_record() -> dict:
    """Returns the record: the commit it was made from and the results"""
    return json.loads(RECORD_PATH.read_text(encoding="utf-8"))


def write_record(source: str, results: dict) -> None:
    """Writes the record, one call per line, sorted"""
    lines = [f"    {json.dumps(text)}: {json.dumps(result)}" for text, result in sorted(results.items())]
    content = f'{{\n  "source": {json.dumps(source)},\n  "results": {{\n' + ",\n".join(lines) + "\n  }\n}\n"
    RECORD_PATH.write_text(content, encoding="utf-8")


def prune_record() -> list[str]:
    """Removes the calls the call list no longer has from the record and returns them. The other results and
    the source stay as they are."""
    record = read_record()
    calls = make_calls().calls
    removed = sorted(record["results"].keys() - calls.keys())
    kept = {text: result for text, result in record["results"].items() if text in calls}
    write_record(record["source"], kept)
    return removed


def get_results_at_commit(commit: str) -> dict:
    """Runs the calls on the library of a commit, in another interpreter, and returns the results"""
    archive = subprocess.run(["git", "archive", commit, "color_utilities"], cwd=PROJECT_PATH, capture_output=True,
                             check=True).stdout
    with tempfile.TemporaryDirectory() as folder:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(folder, filter="data")
        output_path = Path(folder) / "results.json"
        environment = {**os.environ, "PYTHONPATH": folder}
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "dump", str(output_path)], cwd=folder,
                       env=environment, check=True)
        dump = json.loads(output_path.read_text(encoding="utf-8"))
        if not Path(dump["library"]).resolve().is_relative_to(Path(folder).resolve()):
            raise RuntimeError(f"The calls ran on {dump['library']}, not on the library of {commit}")
        return dump["results"]


def get_commit_name(commit: str) -> str:
    """Returns the short hash of a commit"""
    return subprocess.run(["git", "rev-parse", "--short", commit], cwd=PROJECT_PATH, capture_output=True, text=True,
                          check=True).stdout.strip()


def print_comparison(record: dict, results: dict) -> None:
    """Prints every call that differs from the record"""
    missing, added, differences = compare_results(record, results)
    for text in missing:
        print(f"Only in the record: {text}")
    for text in added:
        print(f"Not in the record: {text}")
    beyond = 0
    for text, found in differences.items():
        print(text)
        for path, old, new, within in found:
            if isinstance(old, float) and isinstance(new, float):
                relative = abs(new - old) / max(abs(old), abs(new))
                note = f"relative {relative:.2g}, {'within' if within else 'BEYOND'} the tolerance"
            else:
                note = "BEYOND the tolerance"
            beyond += not within
            print(f"    {path or 'result'}: {old!r} -> {new!r} ({note})")
    total = sum(len(found) for found in differences.values())
    print(f"{len(results)} calls; {len(differences)} differ in {total} values, {beyond} of them beyond the "
          f"tolerance; {len(missing)} only in the record, {len(added)} not in the record.")


def main() -> None:
    """Writes the record, compares the results with it, or dumps the results for `get_results_at_commit`"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write", help="Write the record")
    write.add_argument("--commit", help="Make the record from the library at this commit")
    commands.add_parser("compare", help="List every result that differs from the record")
    commands.add_parser("prune", help="Remove the calls the call list no longer has from the record")
    dump = commands.add_parser("dump", help=argparse.SUPPRESS)
    dump.add_argument("path")
    arguments = parser.parse_args()
    if arguments.command == "write":
        if arguments.commit:
            source, results = get_commit_name(arguments.commit), get_results_at_commit(arguments.commit)
        else:
            source, results = "working tree", run_calls()
        write_record(source, results)
        print(f"Wrote {len(results)} calls from {source} to {RECORD_PATH}")
    elif arguments.command == "compare":
        record = read_record()
        print(f"Record from {record['source']}")
        print_comparison(record["results"], run_calls())
    elif arguments.command == "prune":
        removed = prune_record()
        names = sorted({text.split("(")[0] for text in removed})
        print(f"Removed {len(removed)} calls from the record, of {', '.join(names) or 'no functions'}")
    else:
        content = {"library": library.__file__, "results": run_calls()}
        Path(arguments.path).write_text(json.dumps(content), encoding="utf-8")


if __name__ == "__main__":
    main()
