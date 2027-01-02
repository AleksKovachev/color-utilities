"""One function that converts a color between any two color forms: the RGB color spaces, the color models and the \
    color spaces that don't depend on a device

The forms make a tree, so there is one shortest way between any two of them:
    * A color model describes the encoded R, G, B values of an RGB color space
    * An RGB color space meets the others in XYZ, and another RGB color space in linear light, with one matrix
    * Yxy, L*a*b*, L*u*v* and Oklab meet in XYZ
    * LCh(ab), LCh(uv) and OkLCh are the polar forms of the last three
    * CMYK meets L*a*b* and LCh(ab) in L*a*b* and the others in XYZ, both with the ICC D50 white, through the ICC \
        profile of its press
"""
# pylint: disable=invalid-name, unpacking-non-sequence, consider-using-generator
from collections.abc import Callable
from enum import Enum
from math import degrees, inf, radians
from typing import Final

import numpy
from numpy import ndarray

from ._internal import arrays, icc_profiles, inputs, numeric, outputs
from ._kernels import cmyk as cmyk_kernels
from ._kernels import colorimetry as colorimetry_kernels
from ._kernels import convert as convert_kernels
from ._kernels import gamut as gamut_kernels
from ._kernels import hue_models as hue_kernels
from ._kernels import icc_conversions as conversion_kernels
from ._kernels import research_models as research_kernels
from ._kernels import ycbcr as ycbcr_kernels
from ._kernels.transfer_functions import checks
from .data.color_spaces import COLOR_SPACES as CS
from .data.constants import DEFAULT_CMYK_PROFILE
from .options import (Adaptation, CMYKFormula, ColorModel, ColorSpace, Gamut, GamutMapping, HueOut,
                      ICCRenderingIntent, Illuminant, IndependentSpace, LStarOut, Observer, RGBOut, ScaleOut,
                      YCbCrStandard)
from .settings import settings
from .types import AnyColor, HexOrTuple, Triplet, TupleTriplet

__all__ = ["convert"]

ColorForm = ColorSpace | ColorModel | IndependentSpace


# The conversions from and to encoded R, G, B of each color model. They take the values and the model's options.
# CMYK has an ICC profile instead.
_MODELS: Final[dict[ColorModel, tuple[Callable, Callable]]] = {
    **hue_kernels.MODEL_CONVERTERS,
    ColorModel.HLS: (hue_kernels.RGB_to_HLS, hue_kernels.HLS_to_RGB),
    ColorModel.IHLS: (research_kernels.RGB_to_IHLS, research_kernels.IHLS_to_RGB),
    ColorModel.HCL: (lambda RGB, gamma, Y0, exact: research_kernels.RGB_to_HCL(RGB, gamma, Y0),
                     research_kernels.HCL_to_RGB),
    ColorModel.CMYK_APPROX: (cmyk_kernels.RGB_to_CMYK_approx, cmyk_kernels.CMYK_to_RGB_approx),
    ColorModel.YCBCR: (lambda RGB, standard, legal: ycbcr_kernels.RGB_to_YCbCr(RGB, standard),
                       lambda YCbCr, standard, legal: ycbcr_kernels.YCbCr_to_RGB(YCbCr, standard))}
# The options of the color models that have some, with their defaults
_MODEL_OPTIONS: Final[dict[ColorModel, dict]] = {
    ColorModel.CMYK: {"profile": DEFAULT_CMYK_PROFILE},
    ColorModel.HCL: {"gamma": 3, "Y0": 100, "exact": True},
    ColorModel.CMYK_APPROX: {"formula": CMYKFormula.MULTIPLICATIVE},
    ColorModel.YCBCR: {"standard": YCbCrStandard.BT_601, "legal": True}}


def _swap_SL(values: Triplet) -> tuple[float, float, float]:
    """Turns HSL into HLS and back"""
    H, second, third = values
    return H, third, second


# HSL, HSV and HLS have the same hue, so between them a gray keeps it. R, G, B would lose it.
_DIRECT_CONVERTERS: Final[dict[tuple[ColorModel, ColorModel], Callable]] = {
    (ColorModel.HSV, ColorModel.HSL): hue_kernels.HSV_to_HSL,
    (ColorModel.HSL, ColorModel.HSV): hue_kernels.HSL_to_HSV,
    (ColorModel.HSL, ColorModel.HLS): _swap_SL,
    (ColorModel.HLS, ColorModel.HSL): _swap_SL,
    (ColorModel.HSV, ColorModel.HLS): lambda HSV: _swap_SL(hue_kernels.HSV_to_HSL(HSV)),
    (ColorModel.HLS, ColorModel.HSV): lambda HLS: hue_kernels.HSL_to_HSV(_swap_SL(HLS))}


def convert(
    *color: AnyColor,
    source: ColorForm,
    target: ColorForm,
    depth: int | None = None,
    target_depth: int | None = None,
    color_space: ColorSpace | None = None,
    source_white: Illuminant | Triplet | None = None,
    target_white: Illuminant | Triplet | None = None,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    intent = ICCRenderingIntent.RELATIVE_COLORIMETRIC,
    black_point_compensation: bool = True,
    big_float: bool = True,
    source_options: dict | None = None,
    target_options: dict | None = None,
    output: RGBOut | HueOut | ScaleOut | LStarOut | None = None) -> HexOrTuple | ndarray:
    """### Converts a color between any two color forms: an RGB color space (`ColorSpace`), a color model \
        (`ColorModel`) or a color space that doesn't depend on a device (`IndependentSpace`)

    It takes the shortest way between the two forms, and the values in between aren't rounded. The results are \
        those of the functions named after the conversions (`HSL_to_RGB`, `RGB_to_Lab`, ...), and so are the \
        defaults of the arguments.

    ### Usage:
        * `convert((20, 100, 62), source=ColorModel.HSL, target=IndependentSpace.LAB)`
        * `convert("ff8040", source=ColorSpace.SRGB, target=ColorSpace.DISPLAY_P3, output=RGBOut.HEX)`
        * `convert("ff8040", source=ColorSpace.REC_709, target=ColorModel.YCBCR, \
            target_options={"standard": YCbCrStandard.BT_709})`
        * `convert("ff8040", source=ColorSpace.SRGB, target=ColorModel.CMYK, \
            target_options={"profile": "USWebCoatedSWOP.icc"})`

    ### Args:
        `color` (AnyColor): The values of the color, consecutive or as a list/tuple, in the ranges that the \
            functions named after the source take. RGB colors can also be a hex string. A numpy array holds the \
            values of many colors on its last axis, such as an image, and the result has the values of the target there.
        `source` (ColorForm): The form of the input values: any member of the three enums except `ColorModel.RGB`, \
            which doesn't say which R, G, B it means. Give a `ColorSpace` instead.
        `target` (ColorForm): The form of the output values, as for `source`
        `depth` (int | None, optional): The bit depth of the input: of int and hex R, G, B, of Y'CbCr codes and of \
            the scale of C and L in HCL. It's also passed to the transfer function of the source's RGB color space. \
            None reads the values as 8-bit and leaves the transfer function its own default depth. Defaults to None.
        `target_depth` (int | None, optional): The same for the output. None uses `depth`. Defaults to None.
        `color_space` (ColorSpace | None, optional): Only with a `ColorModel` other than CMYK: the RGB color space \
            the model describes. None takes it from the other side when that is a `ColorSpace`, and SRGB otherwise. \
            Defaults to None.
        `source_white` (Illuminant | Triplet | None, optional): Only for an `IndependentSpace`: the white of the \
            input, see `Illuminant`. None gives D65 for XYZ, Yxy, L*u*v* and LCh(uv) and ICC_D50 for L*a*b* and \
            LCh(ab). Oklab and OkLCh always have CSS_D65. Defaults to None.
        `target_white` (Illuminant | Triplet | None, optional): The same for the output. None keeps the white of the \
            source between XYZ and Yxy and between a space and its polar form. Defaults to None.
        `observer` (Observer, optional): The observer of the `IndependentSpace` values. CMYK has only DEG_2. \
            Defaults to DEG_2.
        `adaptation` (Adaptation, optional): The adaptation method between two whites. Defaults to BRADFORD.
        `gamut` (Gamut, optional): What R, G, B values outside the range of their color space get, see `Gamut`: \
            those of an RGB target, and those that a color model gives or gets. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `intent` (ICCRenderingIntent, optional): Only for CMYK: what happens to the colors that the target can't \
            show, see `ICCRenderingIntent`. Defaults to RELATIVE_COLORIMETRIC.
        `black_point_compensation` (bool, optional): Only for CMYK: whether the black of the source becomes the \
            black of the target, as in `RGB_to_CMYK`. Defaults to True.
        `big_float` (bool, optional): Only for XYZ, Yxy and HCL input: whether floats are on the large scale \
            (0-100 for XYZ and Y, 0-255 for C and L) rather than on the 0-1 scale. Defaults to True.
        `source_options` (dict | None, optional): The options of the source: those of the transfer function for a \
            `ColorSpace` (listed in its docstring), `gamma`, `Y0` and `exact` for HCL, `profile` for CMYK (as in \
            `RGB_to_CMYK`, with the same default), `formula` for CMYK_APPROX, `standard` and `legal` for Y'CbCr. The other \
            forms have none. Defaults to None.
        `target_options` (dict | None, optional): The same for the target. Defaults to None.
        `output` (RGBOut | HueOut | ScaleOut | LStarOut | None, optional): The output format, from the enum that \
            the functions named after the target take: `RGBOut` for a `ColorSpace`, `HueOut` for the hue models, \
            `ScaleOut` for CMYK, Y'CbCr, XYZ and Yxy, `LStarOut` for the spaces with L*. Oklab and OkLCh have \
            none. None gives the default of those functions: rounded for a `ColorSpace` and the models, \
            unrounded floats for the rest. Defaults to None.

    ### Raises:
        TypeError: If an argument isn't a member of its enum, is given for a form that doesn't take it, or the \
            values have the wrong type
        OSError: If the file of a profile can't be read
        ValueError: If the values are out of range for the source, Oklab, OkLCh or CMYK get another white or \
            observer, a profile is damaged, isn't for CMYK colors or has no data for this direction, or with \
            `Gamut.KEEP`, if a color outside the RGB range goes to a color model or to a `HEX`, `HEXP` or `ROUND` \
            output

    ### Returns:
        HexOrTuple | ndarray: The values of the color in the target's form

    ### References:
        - The references of the functions named after the conversions
    """
    if len(color) == 1 and isinstance(color[0], ndarray):
        return arrays.convert_array(
            convert, color[0], source=source, target=target, depth=depth, target_depth=target_depth,
            color_space=color_space, source_white=source_white, target_white=target_white, observer=observer,
            adaptation=adaptation, gamut=gamut, mapping=mapping, intent=intent,
            black_point_compensation=black_point_compensation, big_float=big_float, source_options=source_options,
            target_options=target_options, output=output)
    _check_form(source, "source")
    _check_form(target, "target")
    default_output = _get_default_output(target)
    if output is None:
        output = default_output
    elif not isinstance(output, type(default_output)) or default_output is None:
        expected = "None" if default_output is None else f"a member of {type(default_output).__name__}"
        raise TypeError(f"output must be {expected} for {target.name}, got {output!r}!")
    if not isinstance(gamut, Gamut):
        raise TypeError("gamut must be a Gamut member!")
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    if not isinstance(intent, ICCRenderingIntent):
        raise TypeError("intent must be an ICCRenderingIntent member!")
    _, observer, _, adaptation, _ = colorimetry_kernels.check_colorimetry(observer=observer, adaptation=adaptation)
    if color_space is not None:
        colorimetry_kernels.check_colorimetry(color_space=color_space)
    depth = None if depth is None else inputs.check_depth(depth)
    target_depth = depth if target_depth is None else inputs.check_depth(target_depth)

    source_options = _get_options(source, source_options, "source_options")
    target_options = _get_options(target, target_options, "target_options")
    source_RGB, target_RGB = _get_RGB_spaces(source, target, color_space)
    source_white = _get_white(source, source_white, observer, "source_white")
    if target_white is None and source_white is not None and _have_one_white(source, target):
        target_white = source_white
    target_white = _get_white(target, target_white, observer, "target_white")

    if ColorModel.CMYK in (source, target):
        if observer is not Observer.DEG_2:
            raise ValueError("CMYK is defined for the 2° observer only, the one of the ICC profiles!")
        profile_arguments = {"intent": intent, "black_point_compensation": black_point_compensation,
                             "matrix_source": settings.matrix_source}
        if source is target:
            values = inputs.check_CMYK(color)
            if source_options != target_options:
                values = conversion_kernels.get_ICC_conversion(
                    source_options["profile"], target_options["profile"], **profile_arguments)(values)
            return _format_values(values, target, output, 8, target_options)
    # Between a color model and its own color space, R, G and B stay encoded
    stays_encoded = source_RGB is target_RGB is not None and not (source is source_RGB and target is target_RGB)
    values = _read_values(color, source, depth or 8, big_float, source_options, (0, 1) if stays_encoded else None)
    source_transfer = source_options if source is source_RGB else {}
    target_transfer = target_options if target is target_RGB else {}
    # Only the mapping of a model's values uses a transfer function there
    if stays_encoded and (source_transfer or target_transfer and gamut is not Gamut.MAP):
        raise TypeError(f"{source.name} to {target.name} uses no transfer function, so it takes no options for one!")

    # The inks meet the other forms in the connection space of their ICC profile, which takes their place here
    form = target
    if source is ColorModel.CMYK:
        source, source_white = _get_connection_space(target), Illuminant.ICC_D50
        values = conversion_kernels.get_ICC_conversion(source_options["profile"], source, **profile_arguments)(values)
    elif target is ColorModel.CMYK:
        target, target_white = _get_connection_space(source), Illuminant.ICC_D50

    if isinstance(source, ColorModel):
        if isinstance(target, ColorModel):
            direct = _convert_model(values, source, target, source_options, target_options)
            if direct is not None:
                return _format_values(direct, target, output, target_depth or 8, target_options)
        values = _MODELS[source][1](values, **source_options)
        if gamut is Gamut.MAP:
            transfer_options, transfer_depth = (
                (target_transfer, target_depth) if stays_encoded else (source_transfer, depth))
            # The transfer functions get the depth only when it's given
            if transfer_depth is not None:
                transfer_options = {**transfer_options, "depth": transfer_depth}
            if transfer_options:
                checks.check_options(CS[source_RGB].transfer_kernel, transfer_options)
            values = gamut_kernels.map_encoded_RGB(
                values, source_RGB, adaptation, mapping, settings.matrix_source, **transfer_options)
        # NORMALIZED, since KEEP raises only for the output of the whole conversion
        values = outputs.apply_gamut(values, gamut, RGBOut.NORMALIZED)

    if not stays_encoded:
        for space, options, space_depth in ((source_RGB, source_transfer, depth),
                                            (target_RGB, target_transfer, target_depth)):
            if space_depth is not None:
                options = {**options, "depth": space_depth}
            if space is not None and options:
                checks.check_options(CS[space].transfer_kernel, options)
        # A color model goes the way of its RGB color space
        arguments = {
            "source": source if source_RGB is None else source_RGB,
            "target": target if target_RGB is None else target_RGB,
            "depth": depth, "target_depth": target_depth, "source_white": source_white,
            "target_white": target_white, "observer": observer, "adaptation": adaptation, "gamut": gamut,
            "mapping": mapping, "source_options": source_transfer, "target_options": target_transfer,
            "matrix_source": settings.matrix_source}
        if not settings.allow_imaginary_colors:
            _check_middle_XYZ(values, arguments, form is ColorModel.CMYK)
        values = convert_kernels.convert_space(values, **arguments)

    if form is ColorModel.CMYK:
        values = conversion_kernels.get_ICC_conversion(target, target_options["profile"], **profile_arguments)(values)
    elif isinstance(target, ColorSpace):
        values = outputs.apply_gamut(values, gamut, output, depth=target_depth or 8)
    elif isinstance(target, ColorModel):
        values = _fit_model(values, target, gamut, target_depth or 8)
        values = _MODELS[target][0](values, **target_options)
    return _format_values(values, form, output, target_depth or 8, target_options)


#* The checks of the arguments
def _check_form(form: ColorForm, name: str) -> None:
    """Raises a TypeError if `form` isn't a color form that `convert` takes"""
    if not isinstance(form, ColorForm):
        raise TypeError(f"{name} must be a ColorSpace, a ColorModel or an IndependentSpace member, got {form!r}!")
    if form is ColorModel.RGB:
        raise TypeError(f"{name} can't be ColorModel.RGB: give the ColorSpace of the R, G, B values!")


def _get_default_output(form: ColorForm) -> Enum | None:
    """Returns the output format a color form gets when none is given, as in the functions named after it"""
    if isinstance(form, ColorSpace):
        return RGBOut.ROUND
    if isinstance(form, ColorModel):
        has_scale = form in (ColorModel.CMYK, ColorModel.CMYK_APPROX, ColorModel.YCBCR)
        return ScaleOut.ROUND if has_scale else HueOut.ROUND
    if form in (IndependentSpace.XYZ, IndependentSpace.YXY):
        return ScaleOut.DIRECT
    return None if form in convert_kernels.OKLAB_SPACES else LStarOut.DIRECT


def _get_options(form: ColorForm, options: dict | None, name: str) -> dict:
    """Returns the options of one side. Those of a color model are checked and get their defaults, \
        while those of a transfer function are checked where one is used."""
    options = dict(options or {})
    if isinstance(form, ColorSpace):
        return options
    defaults = _MODEL_OPTIONS.get(form, {})
    if unknown := [option for option in options if option not in defaults]:
        raise TypeError(f"{name}: {form.name} has no option {unknown[0]!r}, it has: {', '.join(defaults) or 'none'}")
    options = defaults | options
    for option, default in defaults.items():
        if isinstance(default, Enum) and not isinstance(options[option], type(default)):
            raise TypeError(f"{option} must be a {type(default).__name__} member!")
    if form is ColorModel.CMYK:
        options["profile"] = icc_profiles.check_ICC_profile(options["profile"], color_space="CMYK")
    if form is ColorModel.HCL:
        options["gamma"], options["Y0"] = inputs.check_HCL_options(options["gamma"], options["Y0"])
    return options


def _get_RGB_spaces(source: ColorForm, target: ColorForm, color_space: ColorSpace | None) -> list[ColorSpace | None]:
    """Returns the RGB color spaces of the source and the target: their own, the one a color model describes, or \
        None for an `IndependentSpace` and CMYK"""
    has_model = [isinstance(form, ColorModel) and form is not ColorModel.CMYK for form in (source, target)]
    if not any(has_model):
        if color_space is not None:
            raise TypeError("color_space is the RGB color space of a ColorModel (but CMYK), and neither side is one!")
    elif color_space is None:
        color_space = next((form for form in (source, target) if isinstance(form, ColorSpace)), ColorSpace.SRGB)
    return [form if isinstance(form, ColorSpace) else color_space if is_model else None
            for form, is_model in zip((source, target), has_model)]


def _get_white(
    form: ColorForm, white: Illuminant | Triplet | None, observer: Observer,
    name: str) -> Illuminant | TupleTriplet | None:
    """Returns the white of an `IndependentSpace`, the default one if none is given. The other color forms have \
        no white of their own, so they get None."""
    if not isinstance(form, IndependentSpace):
        if white is not None:
            raise TypeError(f"{name} is only for an IndependentSpace, and {form.name} has a white of its own!")
        return None
    if form in convert_kernels.OKLAB_SPACES:
        if white is not None and white is not Illuminant.CSS_D65:
            raise ValueError(f"{form.value} always has the CSS_D65 white, got {white}!")
        if observer is not Observer.DEG_2:
            raise ValueError(f"{form.value} is defined for the 2° observer only!")
    white = convert_kernels.SPACES[form].white if white is None else white
    return colorimetry_kernels.check_colorimetry(white=white, observer=observer)[0]


def _get_connection_space(form: ColorForm) -> IndependentSpace:
    """Returns the space where CMYK meets another color form: L*a*b* for L*a*b* and LCh(ab), so that their values go \
        straight to the profile, and XYZ for the rest"""
    return IndependentSpace.LAB if form in (IndependentSpace.LAB, IndependentSpace.LCHAB) else IndependentSpace.XYZ


def _have_one_white(source: IndependentSpace, target: ColorForm) -> bool:
    """Checks if two spaces are two ways to write the same values: XYZ and Yxy, or a space and its polar form"""
    if not isinstance(target, IndependentSpace):
        return False
    spaces = convert_kernels.SPACES
    source, target = (spaces[space].base if spaces[space].is_alternative else space for space in (source, target))
    return source is target


def _check_middle_XYZ(values: Triplet, arguments: dict, is_to_inks: bool) -> None:
    """Checks the XYZ values on the way between two color spaces for imaginary colors. `arguments` are those of the \
        kernel that converts the values, and `is_to_inks` tells that CMYK follows, so their target isn't the output.

    XYZ and Yxy input is already checked, and XYZ output isn't checked, as in the functions named after the \
        conversions. The kernel checks nothing, so the XYZ values are calculated here on their own."""
    source, target = arguments["source"], arguments["target"]
    if source in (IndependentSpace.XYZ, IndependentSpace.YXY):
        return
    white = arguments["source_white"]
    if is_to_inks:
        white = arguments["target_white"]
    elif target is IndependentSpace.XYZ:
        return
    elif isinstance(source, ColorSpace):
        if isinstance(target, ColorSpace):
            return
        white = arguments["target_white"]
    elif white == arguments["target_white"] and _have_one_white(source, target):
        return
    arguments = {**arguments, "target": IndependentSpace.XYZ, "target_white": white}
    XYZ = convert_kernels.convert_space(values, **arguments)
    inputs.check_limits(XYZ, ((0, inf),) * 3, ("X", "Y", "Z"))


#* The values as the functions take and return them
def _read_values(
    color: tuple, source: ColorForm, depth: int, big_float: bool, options: dict, limits: tuple | None) -> tuple:
    """Checks the input values and returns them as the kernels take them. `limits` are those of R, G and B."""
    if isinstance(source, ColorSpace):
        return inputs.check_color(color, depth=depth, normalized=True, limits=limits)
    match source:
        case ColorModel.IHLS:
            H, Y, S = inputs.check_HSW(color, output=HueOut.HALF_NORMALIZED)
            return numpy.radians(H) if isinstance(H, ndarray) else radians(H), Y, S
        case ColorModel.HCL:
            return inputs.check_HCL(color, big_float=big_float, depth=depth)
        case ColorModel.CMYK | ColorModel.CMYK_APPROX:
            return inputs.check_CMYK(color)
        case ColorModel.YCBCR:
            return inputs.check_YCbCr(color, depth=depth, legal=options["legal"])
        case ColorModel():
            return inputs.check_HSW(color, output=HueOut.NORMALIZED)
    return inputs.check_independent(color, source, big_float=big_float)


def _format_values(values: tuple, target: ColorForm, output: Enum | None, depth: int, options: dict) -> HexOrTuple:
    """Returns the values of the kernels in the output format"""
    if isinstance(target, ColorSpace):
        return outputs.return_RGB(values, normalized_input=True, depth=depth, clamp=False, output=output)
    match target:
        case ColorModel.IHLS:
            H, Y, S = values
            H = numpy.degrees(H) if isinstance(H, ndarray) else degrees(H)
            return outputs.return_HSW((H, Y*100, S*100), output=output)
        case ColorModel.HCL:
            H, C, L = values
            # Only these two outputs are on the scale of the code values
            scale = (2 ** depth) - 1 if output in (HueOut.ROUND, HueOut.DIRECT) else 1
            return outputs.return_HCL((H, C * scale, L * scale), output)
        case ColorModel.CMYK | ColorModel.CMYK_APPROX | IndependentSpace.XYZ:
            return outputs.return_scale(values, output)
        case ColorModel.YCBCR:
            return outputs.return_YCbCr(values, output, depth=depth, legal=options["legal"])
        case ColorModel():
            return outputs.return_HSW(values, normalized_input=True, output=output)
        case IndependentSpace.YXY:
            return outputs.return_scale(values, output, scales=(100, 1, 1), rounded=(True, False, False))

    has_hue = convert_kernels.SPACES[target].has_hue
    if has_hue:
        # An input hue that comes back in the same space can be any angle
        wrap_hue = numeric.wrap_hue_array if isinstance(values[2], ndarray) else numeric.wrap_hue
        values = (*values[:2], wrap_hue(values[2]))
    if target in convert_kernels.OKLAB_SPACES:
        return tuple([i / 1 for i in values])   # As floats
    return outputs.return_LStar(values, output, has_hue=has_hue)


#* The parts of the way
def _convert_model(
    values: tuple, source: ColorModel, target: ColorModel, source_options: dict, target_options: dict) -> tuple | None:
    """Converts between two color models that don't need R, G, B in between, or returns None if they need it"""
    if source is target:
        # legal is only about the code values, and the signals are the same
        same = all(source_options[option] == target_options[option] for option in source_options if option != "legal")
        return values if same else None
    converter = _DIRECT_CONVERTERS.get((source, target))
    return None if converter is None else converter(values)


def _fit_model(RGB: Triplet, target: ColorModel, gamut: Gamut, depth: int) -> TupleTriplet:
    """Returns R, G, B in range 0-1, the only values a color model describes. With `Gamut.KEEP`, only values that \
        round to a code inside the range are clipped."""
    try:
        return outputs.apply_gamut(RGB, gamut, RGBOut.ROUND, depth=depth)
    except arrays.ArrayValueError as error:
        color = tuple(float(i[error.index]) for i in RGB)
        raise arrays.ArrayValueError(f"{color} is outside the RGB range 0-1, which {target.name} can't describe. "
                                     "Use Gamut.CLIP or Gamut.MAP.", error.index) from None
    except ValueError:
        raise ValueError(f"{tuple(RGB)} is outside the RGB range 0-1, which {target.name} can't describe. "
                         "Use Gamut.CLIP or Gamut.MAP.") from None
