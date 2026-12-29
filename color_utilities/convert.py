"""One function that converts a color between any two color forms: the RGB color spaces, the color models and the \
    color spaces that don't depend on a device

The forms make a tree, so there is one shortest way between any two of them:
    * A color model describes the encoded R, G, B values of an RGB color space
    * An RGB color space meets the others in XYZ, and another RGB color space in linear light, with one matrix
    * Yxy, L*a*b*, L*u*v* and Oklab meet in XYZ
    * LCh(ab), LCh(uv) and OkLCh are the polar forms of the last three
"""
# pylint: disable=invalid-name, unpacking-non-sequence
from collections.abc import Callable
from enum import Enum
from math import degrees, inf, radians
from typing import Final, NamedTuple

from ._internal import inputs, numeric, outputs
from ._kernels import cie as cie_kernels
from ._kernels import cmyk as cmyk_kernels
from ._kernels import colorimetry as colorimetry_kernels
from ._kernels import gamut as gamut_kernels
from ._kernels import hue_models as hue_kernels
from ._kernels import oklab as oklab_kernels
from ._kernels import research_models as research_kernels
from ._kernels import rgb_xyz as rgb_xyz_kernels
from ._kernels import ycbcr as ycbcr_kernels
from .data.color_spaces import COLOR_SPACES as CS
from .data.illuminants import ILLUMINANTS
from .options import (Adaptation, CMYKFormula, ColorModel, ColorSpace, Gamut, GamutMapping, HueOut, Illuminant,
                      IndependentSpace, LStarOut, Observer, RGBOut, ScaleOut, YCbCrStandard)
from .settings import settings
from .types import AnyColor, HexOrTuple, Triplet, TupleTriplet

__all__ = ["convert"]

ColorForm = ColorSpace | ColorModel | IndependentSpace


class _Space(NamedTuple):
    """An `IndependentSpace` and its way to the space it's calculated from, its base

    Both conversions take the 3 values and the X, Y, Z of the white.
    """
    base: IndependentSpace | None
    to_base: Callable | None
    from_base: Callable | None
    illuminant: Illuminant          # The default one, as in the functions named after the conversions
    is_alternative: bool = False    # Another way to write the values of the base, so it keeps the white of the base
    names: tuple[str, ...] = ()     # Of the values, for the error messages of the spaces with a lightness
    has_hue: bool = False


_SPACES: Final[dict[IndependentSpace, _Space]] = {
    IndependentSpace.XYZ: _Space(None, None, None, Illuminant.D65),
    IndependentSpace.YXY: _Space(
        IndependentSpace.XYZ, lambda values, white: cie_kernels.Yxy_to_XYZ(*values),
        lambda values, white: cie_kernels.XYZ_to_Yxy(*values, white), Illuminant.D65, is_alternative=True),
    IndependentSpace.LAB: _Space(
        IndependentSpace.XYZ, lambda values, white: cie_kernels.Lab_to_XYZ(*values, white),
        lambda values, white: cie_kernels.XYZ_to_Lab(*values, white), Illuminant.ICC_D50, names=("L*", "a*", "b*")),
    IndependentSpace.LCHAB: _Space(
        IndependentSpace.LAB, lambda values, white: cie_kernels.LChab_to_Lab(*values),
        lambda values, white: cie_kernels.Lab_to_LChab(*values), Illuminant.ICC_D50, is_alternative=True,
        names=("L*", "C*", "h"), has_hue=True),
    IndependentSpace.LUV: _Space(
        IndependentSpace.XYZ, lambda values, white: cie_kernels.Luv_to_XYZ(*values, white),
        lambda values, white: cie_kernels.XYZ_to_Luv(*values, white), Illuminant.D65, names=("L*", "u*", "v*")),
    IndependentSpace.LCHUV: _Space(
        IndependentSpace.LUV, lambda values, white: cie_kernels.LChuv_to_Luv(*values),
        lambda values, white: cie_kernels.Luv_to_LChuv(*values), Illuminant.D65, is_alternative=True,
        names=("L*", "C*", "h"), has_hue=True),
    IndependentSpace.OKLAB: _Space(
        IndependentSpace.XYZ, lambda values, white: oklab_kernels.Oklab_to_XYZ(*values),
        lambda values, white: oklab_kernels.XYZ_to_Oklab(*values), Illuminant.CSS_D65, names=("L", "a", "b")),
    IndependentSpace.OKLCH: _Space(
        IndependentSpace.OKLAB, lambda values, white: oklab_kernels.OkLCh_to_Oklab(*values),
        lambda values, white: oklab_kernels.Oklab_to_OkLCh(*values), Illuminant.CSS_D65, is_alternative=True,
        names=("L", "C", "h"), has_hue=True)}
_OKLAB_SPACES: Final = (IndependentSpace.OKLAB, IndependentSpace.OKLCH)

# The conversions from and to encoded R, G, B of each color model. They take the values and the model's options.
_MODELS: Final[dict[ColorModel, tuple[Callable, Callable]]] = {
    **hue_kernels.MODEL_CONVERTERS,
    ColorModel.HLS: (hue_kernels.RGB_to_HLS, hue_kernels.HLS_to_RGB),
    ColorModel.IHLS: (research_kernels.RGB_to_IHLS, research_kernels.IHLS_to_RGB),
    ColorModel.HCL: (lambda R, G, B, gamma, Y0, exact: research_kernels.RGB_to_HCL(R, G, B, gamma, Y0),
                     research_kernels.HCL_to_RGB),
    ColorModel.CMYK: (cmyk_kernels.RGB_to_CMYK, cmyk_kernels.CMYK_to_RGB),
    ColorModel.YCBCR: (lambda R, G, B, standard, legal: ycbcr_kernels.RGB_to_YCbCr(R, G, B, standard),
                       lambda Y, Cb, Cr, standard, legal: ycbcr_kernels.YCbCr_to_RGB(Y, Cb, Cr, standard))}
# The options of the color models that have some, with their defaults
_MODEL_OPTIONS: Final[dict[ColorModel, dict]] = {
    ColorModel.HCL: {"gamma": 3, "Y0": 100, "exact": True},
    ColorModel.CMYK: {"formula": CMYKFormula.MULTIPLICATIVE},
    ColorModel.YCBCR: {"standard": YCbCrStandard.BT_601, "legal": True}}


def _swap_SL(H: float, second: float, third: float) -> tuple[float, float, float]:
    """Turns HSL into HLS and back"""
    return H, third, second


# HSL, HSV and HLS have the same hue, so between them a gray keeps it. R, G, B would lose it.
_DIRECT_CONVERTERS: Final[dict[tuple[ColorModel, ColorModel], Callable]] = {
    (ColorModel.HSV, ColorModel.HSL): hue_kernels.HSV_to_HSL,
    (ColorModel.HSL, ColorModel.HSV): hue_kernels.HSL_to_HSV,
    (ColorModel.HSL, ColorModel.HLS): _swap_SL,
    (ColorModel.HLS, ColorModel.HSL): _swap_SL,
    (ColorModel.HSV, ColorModel.HLS): lambda H, S, V: _swap_SL(*hue_kernels.HSV_to_HSL(H, S, V)),
    (ColorModel.HLS, ColorModel.HSV): lambda H, L, S: hue_kernels.HSL_to_HSV(H, S, L)}


def convert(
    *color: AnyColor,
    source: ColorForm,
    target: ColorForm,
    depth: int | None = None,
    target_depth: int | None = None,
    color_space: ColorSpace | None = None,
    source_illuminant: Illuminant | None = None,
    target_illuminant: Illuminant | None = None,
    observer = Observer.DEG_2,
    adaptation = Adaptation.BRADFORD,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    big_float: bool = True,
    source_options: dict | None = None,
    target_options: dict | None = None,
    output: RGBOut | HueOut | ScaleOut | LStarOut | None = None) -> HexOrTuple:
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

    ### Args:
        `color` (AnyColor): The values of the color, consecutive or as a list/tuple, in the ranges that the \
            functions named after the source take. RGB colors can also be a hex string.
        `source` (ColorForm): The form of the input values: any member of the three enums except `ColorModel.RGB`, \
            which doesn't say which R, G, B it means. Give a `ColorSpace` instead.
        `target` (ColorForm): The form of the output values, as for `source`
        `depth` (int | None, optional): The bit depth of the input: of int and hex R, G, B, of Y'CbCr codes and of \
            the scale of C and L in HCL. It's also passed to the transfer function of the source's RGB color space. \
            None reads the values as 8-bit and leaves the transfer function its own default depth. Defaults to None.
        `target_depth` (int | None, optional): The same for the output. None uses `depth`. Defaults to None.
        `color_space` (ColorSpace | None, optional): Only with a `ColorModel`: the RGB color space the model \
            describes. None takes it from the other side when that is a `ColorSpace`, and SRGB otherwise. \
            Defaults to None.
        `source_illuminant` (Illuminant | None, optional): Only for an `IndependentSpace`: the white of the input. \
            None gives D65 for XYZ, Yxy, L*u*v* and LCh(uv) and ICC_D50 for L*a*b* and LCh(ab). Oklab and OkLCh \
            always have CSS_D65. Defaults to None.
        `target_illuminant` (Illuminant | None, optional): The same for the output. None keeps the white of the \
            source between XYZ and Yxy and between a space and its polar form. Defaults to None.
        `observer` (Observer, optional): The observer of the `IndependentSpace` values. Defaults to DEG_2.
        `adaptation` (Adaptation, optional): The adaptation method between two whites. Defaults to BRADFORD.
        `gamut` (Gamut, optional): What R, G, B values outside the range of their color space get, see `Gamut`: \
            those of an RGB target, and those that a color model gives or gets. Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `big_float` (bool, optional): Only for XYZ, Yxy and HCL input: whether floats are on the large scale \
            (0-100 for XYZ and Y, 0-255 for C and L) rather than on the 0-1 scale. Defaults to True.
        `source_options` (dict | None, optional): The options of the source: those of the transfer function for a \
            `ColorSpace` (listed in its docstring), `gamma`, `Y0` and `exact` for HCL, `formula` for CMYK, \
            `standard` and `legal` for Y'CbCr. The other forms have none. Defaults to None.
        `target_options` (dict | None, optional): The same for the target. Defaults to None.
        `output` (RGBOut | HueOut | ScaleOut | LStarOut | None, optional): The output format, from the enum that \
            the functions named after the target take: `RGBOut` for a `ColorSpace`, `HueOut` for the hue models, \
            `ScaleOut` for CMYK, Y'CbCr, XYZ and Yxy, `LStarOut` for the spaces with L*. Oklab and OkLCh have \
            none. None gives the default of those functions: rounded for a `ColorSpace` and the models except \
            HCL, unrounded floats for the rest. Defaults to None.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If an argument isn't a member of its enum, is given for a form that doesn't take it, or the \
            values have the wrong type
        ValueError: If the values are out of range for the source, Oklab or OkLCh get another white or observer, or \
            with `Gamut.KEEP`, if a color outside the RGB range goes to a color model or to a `HEX`, `HEXP` or \
            `ROUND` output

    ### Returns:
        HexOrTuple: The values of the color in the target's form

    ### References:
        - The references of the functions named after the conversions
    """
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
    _, observer, color_space, adaptation, _ = colorimetry_kernels.check_colorimetry(
        observer=observer, color_space=color_space, adaptation=adaptation)
    depth = None if depth is None else inputs.check_depth(depth)
    target_depth = depth if target_depth is None else inputs.check_depth(target_depth)

    source_options = _get_options(source, source_options, "source_options")
    target_options = _get_options(target, target_options, "target_options")
    source_RGB, target_RGB = _get_RGB_spaces(source, target, color_space)
    source_illuminant = _get_illuminant(source, source_illuminant, observer, "source_illuminant")
    if target_illuminant is None and source_illuminant is not None and _have_one_white(source, target):
        target_illuminant = source_illuminant
    target_illuminant = _get_illuminant(target, target_illuminant, observer, "target_illuminant")

    # Between a color model and its own color space, R, G and B stay encoded
    stays_encoded = source_RGB is target_RGB is not None and not (source is source_RGB and target is target_RGB)
    values = _read_values(color, source, depth or 8, big_float, source_options, (0, 1) if stays_encoded else None)
    # The transfer functions get the depth only when it's given
    source_transfer = dict(source_options) if source is source_RGB else {}
    target_transfer = dict(target_options) if target is target_RGB else {}
    # Only the mapping of a model's values uses a transfer function there
    if stays_encoded and (source_transfer or target_transfer and gamut is not Gamut.MAP):
        raise TypeError(f"{source.name} to {target.name} uses no transfer function, so it takes no options for one!")
    if depth is not None:
        source_transfer["depth"] = depth
    if target_depth is not None:
        target_transfer["depth"] = target_depth

    if isinstance(source, ColorModel):
        if isinstance(target, ColorModel):
            direct = _convert_model(values, source, target, source_options, target_options)
            if direct is not None:
                return _format_values(direct, target, output, target_depth or 8, target_options)
        values = _MODELS[source][1](*values, **source_options)
        if gamut is Gamut.MAP:
            transfer_options = target_transfer if stays_encoded else source_transfer
            values = gamut_kernels.map_encoded_RGB(
                values, source_RGB, adaptation, mapping, settings.matrix_source, **transfer_options)
        # NORMALIZED, since KEEP raises only for the output of the whole conversion
        values = outputs.apply_gamut(values, gamut, RGBOut.NORMALIZED)

    if source_RGB is None:
        end = IndependentSpace.XYZ if target_RGB is not None else target
        end_illuminant = source_illuminant if target_RGB is not None else target_illuminant
        values = _convert_space(values, source, end, source_illuminant, end_illuminant, observer, adaptation)
        if target_RGB is not None:
            _check_middle_XYZ(values, source, target)
            values = rgb_xyz_kernels.XYZ_to_RGB(values, target_RGB, source_illuminant, observer, adaptation, gamut,
                                                mapping, settings.matrix_source, **target_transfer)
    elif target_RGB is None:
        values = rgb_xyz_kernels.RGB_to_XYZ(values, source_RGB, target_illuminant, observer, adaptation,
                                            settings.matrix_source, **source_transfer)
        _check_middle_XYZ(values, source, target)
        values = _convert_space(values, IndependentSpace.XYZ, target, target_illuminant, target_illuminant, observer,
                                adaptation)
    elif not stays_encoded:
        linear = CS[source_RGB].transfer_kernel(values, decode=True, **source_transfer)
        matrix = colorimetry_kernels.get_conversion_matrix(source_RGB, target_RGB, adaptation, settings.matrix_source)
        values = gamut_kernels.encode_linear_RGB(numeric.apply_matrix(matrix, linear), target_RGB, gamut, mapping,
                                                 adaptation, settings.matrix_source, **target_transfer)

    if isinstance(target, ColorSpace):
        values = outputs.apply_gamut(values, gamut, output, depth=target_depth or 8)
    elif isinstance(target, ColorModel):
        values = _fit_model(values, target, gamut, target_depth or 8)
        values = _MODELS[target][0](*values, **target_options)
    return _format_values(values, target, output, target_depth or 8, target_options)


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
    if form in (ColorModel.CMYK, ColorModel.YCBCR):
        return ScaleOut.ROUND
    if isinstance(form, ColorModel):
        return HueOut.DIRECT if form is ColorModel.HCL else HueOut.ROUND
    if form in (IndependentSpace.XYZ, IndependentSpace.YXY):
        return ScaleOut.DIRECT
    return None if form in _OKLAB_SPACES else LStarOut.DIRECT


def _get_options(form: ColorForm, options: dict | None, name: str) -> dict:
    """Returns the options of one side. Those of a color model are checked and get their defaults, while a \
        transfer function checks its own."""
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
    if form is ColorModel.HCL:
        options["gamma"], options["Y0"] = inputs.check_HCL_options(options["gamma"], options["Y0"])
    return options


def _get_RGB_spaces(source: ColorForm, target: ColorForm, color_space: ColorSpace | None) -> list[ColorSpace | None]:
    """Returns the RGB color spaces of the source and the target: their own, the one a color model describes, or \
        None for an `IndependentSpace`"""
    if not isinstance(source, ColorModel) and not isinstance(target, ColorModel):
        if color_space is not None:
            raise TypeError("color_space is the RGB color space of a ColorModel, and neither side is one!")
    elif color_space is None:
        color_space = next((form for form in (source, target) if isinstance(form, ColorSpace)), ColorSpace.SRGB)
    return [form if isinstance(form, ColorSpace) else color_space if isinstance(form, ColorModel) else None
            for form in (source, target)]


def _get_illuminant(
    form: ColorForm, illuminant: Illuminant | None, observer: Observer, name: str) -> Illuminant | None:
    """Returns the illuminant of an `IndependentSpace`, the default one if none is given. The other color forms have \
        no illuminant of their own, so they get None."""
    if not isinstance(form, IndependentSpace):
        if illuminant is not None:
            raise TypeError(f"{name} is only for an IndependentSpace, and {form.name} has the white of its color space!")
        return None
    if form in _OKLAB_SPACES:
        if illuminant not in (None, Illuminant.CSS_D65):
            raise ValueError(f"{form.value} always has the CSS_D65 white, got {illuminant}!")
        if observer is not Observer.DEG_2:
            raise ValueError(f"{form.value} is defined for the 2° observer only!")
    illuminant = _SPACES[form].illuminant if illuminant is None else illuminant
    return colorimetry_kernels.check_colorimetry(illuminant=illuminant, observer=observer)[0]


def _have_one_white(source: IndependentSpace, target: ColorForm) -> bool:
    """Checks if two spaces are two ways to write the same values: XYZ and Yxy, or a space and its polar form"""
    if not isinstance(target, IndependentSpace):
        return False
    source, target = (_SPACES[space].base if _SPACES[space].is_alternative else space for space in (source, target))
    return source is target


def _check_middle_XYZ(XYZ: Triplet, source: ColorForm, target: ColorForm) -> None:
    """Checks XYZ values on the way between two color forms for imaginary colors, while \
        `settings.allow_imaginary_colors` is False

    XYZ and Yxy input is already checked, and XYZ output isn't checked, as in the functions named after the \
        conversions."""
    if settings.allow_imaginary_colors or target is IndependentSpace.XYZ:
        return
    if source not in (IndependentSpace.XYZ, IndependentSpace.YXY):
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
            return radians(H), Y, S
        case ColorModel.HCL:
            return inputs.check_HCL(color, big_float=big_float, depth=depth)
        case ColorModel.CMYK:
            return inputs.check_CMYK(color)
        case ColorModel.YCBCR:
            return inputs.check_YCbCr(color, depth=depth, legal=options["legal"])
        case ColorModel():
            return inputs.check_HSW(color, output=HueOut.NORMALIZED)
        case IndependentSpace.XYZ:
            return inputs.check_XYZ(color, normalized=True, big_float=big_float)
        case IndependentSpace.YXY:
            return inputs.check_Yxy(color, big_float=big_float)

    # The spaces with a lightness, which only imaginary colors have below 0
    space = _SPACES[source]
    values = inputs.check_numbers(color, 3, ", ".join(space.names))
    if space.has_hue:
        inputs.check_limits(values[1:2], ((0, inf),), space.names[1:2])
    if not settings.allow_imaginary_colors:
        inputs.check_limits(values[:1], ((0, inf),), space.names[:1])
    return values


def _format_values(values: tuple, target: ColorForm, output: Enum | None, depth: int, options: dict) -> HexOrTuple:
    """Returns the values of the kernels in the output format"""
    if isinstance(target, ColorSpace):
        return outputs.return_RGB(values, normalized_input=True, depth=depth, clamp=False, output=output)
    match target:
        case ColorModel.IHLS:
            H, Y, S = values
            return outputs.return_HSW((degrees(H), Y*100, S*100), output=output)
        case ColorModel.HCL:
            H, C, L = values
            # Only these two outputs are on the scale of the code values
            scale = (2 ** depth) - 1 if output in (HueOut.ROUND, HueOut.DIRECT) else 1
            return outputs.return_HCL((H, C * scale, L * scale), output)
        case ColorModel.CMYK | IndependentSpace.XYZ:
            return outputs.return_scale(values, output)
        case ColorModel.YCBCR:
            return outputs.return_YCbCr(values, output, depth=depth, legal=options["legal"])
        case ColorModel():
            return outputs.return_HSW(values, normalized_input=True, output=output)
        case IndependentSpace.YXY:
            return outputs.return_scale(values, output, scales=(100, 1, 1), rounded=(True, False, False))

    if _SPACES[target].has_hue:
        # An input hue that comes back in the same space can be any angle
        values = (*values[:2], numeric.wrap_hue(values[2]))
    if target in _OKLAB_SPACES:
        return tuple(float(i) for i in values)
    return outputs.return_LStar(values, output, has_hue=_SPACES[target].has_hue)


#* The parts of the way
def _convert_model(
    values: tuple, source: ColorModel, target: ColorModel, source_options: dict, target_options: dict) -> tuple | None:
    """Converts between two color models that don't need R, G, B in between, or returns None if they need it"""
    if source is target:
        # legal is only about the code values, and the signals are the same
        same = all(source_options[option] == target_options[option] for option in source_options if option != "legal")
        return values if same else None
    converter = _DIRECT_CONVERTERS.get((source, target))
    return None if converter is None else converter(*values)


def _fit_model(RGB: Triplet, target: ColorModel, gamut: Gamut, depth: int) -> TupleTriplet:
    """Returns R, G, B in range 0-1, the only values a color model describes. With `Gamut.KEEP`, only values that \
        round to a code inside the range are clipped."""
    try:
        return outputs.apply_gamut(RGB, gamut, RGBOut.ROUND, depth=depth)
    except ValueError:
        raise ValueError(f"{tuple(RGB)} is outside the RGB range 0-1, which {target.name} can't describe. "
                         "Use Gamut.CLIP or Gamut.MAP.") from None


def _convert_space(
    values: Triplet,
    source: IndependentSpace,
    target: IndependentSpace,
    source_illuminant: Illuminant,
    target_illuminant: Illuminant,
    observer: Observer,
    adaptation: Adaptation) -> Triplet:
    """Converts between two spaces of `IndependentSpace`: from base to base up to the first one that both share, and \
        from there down to the target. Two whites meet only in XYZ, where they're adapted."""
    # The target and its bases
    way = [target]
    while way[-1] is not IndependentSpace.XYZ:
        way.append(_SPACES[way[-1]].base)
    shared = way if source_illuminant is target_illuminant else (IndependentSpace.XYZ,)

    white = ILLUMINANTS[observer][source_illuminant]
    space = source
    while space not in shared:
        values = _SPACES[space].to_base(values, white)
        space = _SPACES[space].base
    if space is IndependentSpace.XYZ and space is not target:
        _check_middle_XYZ(values, source, target)
    if source_illuminant is not target_illuminant:
        values = colorimetry_kernels.adapt_XYZ(values, source_illuminant, target_illuminant, observer, adaptation)

    white = ILLUMINANTS[observer][target_illuminant]
    for step in reversed(way[:way.index(space)]):
        values = _SPACES[step].from_base(values, white)
    return values
