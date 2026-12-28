"""
The `Color` class: a color stored with its color space, converted and changed with the library's own functions.

    ### Usage:
        * `color = Color("ff8040")`                              # An sRGB color
        * `p3 = color.convert_to(ColorSpace.DISPLAY_P3)`         # The same color in Display P3
        * `lab = color.convert_to(IndependentSpace.LAB)`         # And in L*a*b*, with sRGB's D65 white
        * `p3.get_hex()`, `lab.values`, `color.get_DeltaE2000(p3)`
        * `color.get_gradient("0000ff", p3, steps=8)`           # Colors from this one through blue to p3
        * `Color.from_HSL(20, 100, 63, alpha=0.5)`               # A half-transparent sRGB color from HSL

The library stays functional: the class only calls its functions, so the results are the same as calling them.
"""
# pylint: disable=invalid-name

from collections.abc import Callable
from functools import wraps

from . import adjust
from . import cmyk
from . import colorimetry
from . import hue_models
from . import measure
from . import mixing
from . import research_models
from . import rgb
from . import schemes
from . import video
from ._internal import inputs, numeric, outputs
from ._kernels import colorimetry as colorimetry_kernels
from .data.color_spaces import COLOR_SPACES as CS
from .options import (Adaptation, BrightnessChange, BrightnessMethod, CMYKFormula, ColorModel, ColorSpace, Gamut,
                      GamutMapping, HueOut, Illuminant, IndependentSpace, MixSpace, Observer, RGBOut, ScaleOut,
                      YCbCrStandard)
from .settings import SettingsBlock, settings as library_settings
from .types import HexOrTuple, HueTriplet, TupleTriplet

__all__ = ["Color"]

# The spaces with a polar form, and the space each polar form is of
_POLAR = {
    IndependentSpace.LCHAB: IndependentSpace.LAB,
    IndependentSpace.LCHUV: IndependentSpace.LUV,
    IndependentSpace.OKLCH: IndependentSpace.OKLAB}
# The converters to and from each polar form, keyed by the polar form
_TO_POLAR = {
    IndependentSpace.LCHAB: colorimetry.Lab_to_LChab,
    IndependentSpace.LCHUV: colorimetry.Luv_to_LChuv,
    IndependentSpace.OKLCH: colorimetry.Oklab_to_OkLCh}
_FROM_POLAR = {
    IndependentSpace.LCHAB: colorimetry.LChab_to_Lab,
    IndependentSpace.LCHUV: colorimetry.LChuv_to_Luv,
    IndependentSpace.OKLCH: colorimetry.OkLCh_to_Oklab}

# The illuminant of a new color in each space when none is given: the defaults of the library's converters
_DEFAULT_ILLUMINANTS = {
    IndependentSpace.XYZ: Illuminant.D65,
    IndependentSpace.YXY: Illuminant.D65,
    IndependentSpace.LAB: Illuminant.ICC_D50,
    IndependentSpace.LCHAB: Illuminant.ICC_D50,
    IndependentSpace.LUV: Illuminant.D65,
    IndependentSpace.LCHUV: Illuminant.D65,
    IndependentSpace.OKLAB: Illuminant.CSS_D65,
    IndependentSpace.OKLCH: Illuminant.CSS_D65}

_OKLAB_SPACES = (IndependentSpace.OKLAB, IndependentSpace.OKLCH)


def _check_alpha(alpha: int | float) -> float:
    """Checks an alpha given on the 0-1 scale and returns it as a float"""
    alpha, = inputs.check_numbers((alpha,), 1, "alpha")
    inputs.check_limits((alpha,), ((0, 1),), ("alpha",))
    return float(alpha)


def _split_alpha(color: tuple, depth: int) -> tuple:
    """Splits the alpha off R, G, B values given with one: a 4th value, in the same form as R, G and B, or one \
        more group of hex digits. Returns the values without it and the alpha on the 0-1 scale, or None."""
    values = color[0] if len(color) == 1 else color
    max_value = (2 ** depth) - 1
    if isinstance(values, str):
        digits = len(f"{max_value:x}")  # As many digits as one of R, G and B has at this depth
        hex_digits = values.strip().strip("#").strip()
        if len(hex_digits) != 4 * digits:
            return values, None
        try:
            alpha = int(hex_digits[3 * digits:], 16)
        except ValueError as error:
            raise ValueError(f"{values!r} isn't a valid hex color!") from error
        return hex_digits[:3 * digits], alpha / max_value
    if not hasattr(values, "__len__") or len(values) != 4:
        return values, None

    R, G, B, A = inputs.check_numbers(values, 4, "R, G, B, A")
    if isinstance(A, int) != isinstance(R, int):
        raise TypeError(f"R, G, B and A must all be ints (code values) or all floats (range 0-1), got {values}!")
    inputs.check_limits((A,), ((0, max_value if isinstance(A, int) else 1),), ("A",))
    return (R, G, B), A / max_value if isinstance(A, int) else float(A)


def _apply_own_settings(method: Callable) -> Callable:
    """Runs a method of a color inside a with block of the color's own settings"""
    @wraps(method)
    def wrapper(self: "Color", *args, **kwargs):
        with library_settings(**self.settings):
            return method(self, *args, **kwargs)
    return wrapper


class Color:
    """### A color, stored with its color space and converted and changed with the library's functions

    A color is stored as it was given: R, G, B values in an RGB color space (a `ColorSpace` member), or the values \
        of a color space that doesn't depend on a device (an `IndependentSpace` member) with its illuminant and \
        observer. Colors can't be changed: every method that makes a color returns a new one.

    Each color can have its own settings, which hold instead of `color_utilities.settings` only inside its \
        methods, for this thread. The colors a method returns keep them.

    ### Args:
        `color` (AnyColor | NumericColor): The values, in 3 consecutive values or a tuple/list of them. \
            RGB colors also take a hex string ("ff8040" or "#ff8040"), and ints as code values of `depth` \
            and floats on the 0-1 scale (possibly outside it, for colors outside the gamut). XYZ takes \
            floats on the 0-1 scale (Y = 1 at the white) or ints on the 0-100 scale, and Yxy the same for Y.
        `space` (ColorSpace | IndependentSpace, optional): The color space of the values. Defaults to SRGB.
        `illuminant` (Illuminant | None, optional): Only for an `IndependentSpace`: the white of the values. \
            None gives the default of the library's converters: D65 for XYZ, Yxy, L*u*v* and LCh(uv), \
            and ICC_D50 for L*a*b* and LCh(ab). Oklab and OkLCh always have CSS_D65. Defaults to None.
        `observer` (Observer, optional): Only for an `IndependentSpace`: the observer of the values. \
            RGB colors define 2° colorimetry, and Oklab and OkLCh are 2° only. Defaults to DEG_2.
        `depth` (int | None, optional): Only for an RGB color: the bit depth of int and hex values, \
            also passed to the transfer function. None reads ints as 8-bit and leaves the transfer \
            function its own default depth. Defaults to None.
        `options` (dict | None, optional): Only for an RGB color: the options of its color space's \
            transfer function, listed in the `ColorSpace` docstring. Defaults to None.
        `alpha` (int | float | None, optional): The alpha (opacity) on the 0-1 scale, 0 fully transparent. An RGB \
            color can also get it as a 4th value, in the same form as R, G and B, or as one more group of hex \
            digits ("ff804080"). None makes the color fully opaque. Defaults to None.
        `settings` (dict | None, optional): The color's own settings, by the names of `color_utilities.settings` \
            (`matrix_source`, `allow_imaginary_colors`). Defaults to None, the library's settings.

    ### Raises:
        TypeError: If `space` isn't a member of one of the two enums, a value or setting has the \
            wrong type, an argument is given that the kind of color doesn't take, or the alpha is given twice
        ValueError: If the values are wrong for their color space (see its converters), the alpha is \
            outside its range, or Oklab or OkLCh get another white or observer

    ### References:
        - The references of the converters each method calls
        - CSS Color 4, 5.2, the alpha in hex: https://www.w3.org/TR/css-color-4/#hex-notation
        - Color.js, the Color object (a similar class): https://colorjs.io/docs/the-color-object
    """
    __slots__ = ("_space", "_values", "_illuminant", "_observer", "_depth", "_options", "_alpha", "_settings")
    # Set once, in __init__, through object.__setattr__
    _space: ColorSpace | IndependentSpace
    _values: TupleTriplet
    _illuminant: Illuminant
    _observer: Observer
    _depth: int | None
    _options: dict
    _alpha: float
    _settings: dict

    def __init__(
        self,
        *color,
        space: ColorSpace | IndependentSpace = ColorSpace.SRGB,
        illuminant: Illuminant | None = None,
        observer = Observer.DEG_2,
        depth: int | None = None,
        options: dict | None = None,
        alpha: int | float | None = None,
        settings: dict | None = None) -> None:
        own_settings = dict(settings or {})
        SettingsBlock(own_settings)  # Checks the names and the types of the values
        object.__setattr__(self, "_settings", own_settings)
        with library_settings(**own_settings):
            if isinstance(space, ColorSpace):
                self._set_RGB(color, space, illuminant, observer, depth, options, alpha)
            elif isinstance(space, IndependentSpace):
                self._set_independent(color, space, illuminant, observer, depth, options, alpha)
            else:
                raise TypeError(f"space must be a ColorSpace or an IndependentSpace member, got {space!r}!")

    def _set_RGB(self, color, space, illuminant, observer, depth, options, alpha) -> None:
        """Checks and stores the values of an RGB color"""
        if illuminant is not None:
            raise TypeError("An RGB color has the illuminant of its color space: leave illuminant out!")
        if observer is not Observer.DEG_2:
            raise ValueError("RGB colors define 2° colorimetry, so an RGB color's observer is DEG_2!")
        depth = None if depth is None else inputs.check_depth(depth)
        values, given_alpha = _split_alpha(color, 8 if depth is None else depth)
        if given_alpha is not None and alpha is not None:
            raise TypeError("The alpha is given twice: as a 4th value or in the hex string, and as alpha!")
        alpha = given_alpha if given_alpha is not None else 1.0 if alpha is None else _check_alpha(alpha)
        RGB = inputs.check_color(values, depth=8 if depth is None else depth, normalized=True, limits=None)
        options = dict(options or {})
        # Decoding once checks the transfer function's options
        transfer_options = options if depth is None else {**options, "depth": depth}
        CS[space]["transfer function"](RGB, decode=True, output=RGBOut.NORMALIZED, **transfer_options)
        for name, value in (("_space", space), ("_values", tuple(float(i) for i in RGB)),
                            ("_illuminant", CS[space]["illuminant"]), ("_observer", Observer.DEG_2),
                            ("_depth", depth), ("_options", options), ("_alpha", alpha)):
            object.__setattr__(self, name, value)

    def _set_independent(self, color, space, illuminant, observer, depth, options, alpha) -> None:
        """Checks and stores the values of a color in a color space that doesn't depend on a device"""
        if depth is not None or options:
            raise TypeError("depth and options are only for RGB colors!")
        alpha = 1.0 if alpha is None else _check_alpha(alpha)
        if space in _OKLAB_SPACES and illuminant not in (None, Illuminant.CSS_D65):
            raise ValueError(f"{space.value} always has the CSS_D65 white, got {illuminant}!")
        if space in _OKLAB_SPACES and observer is not Observer.DEG_2:
            raise ValueError(f"{space.value} is defined for the 2° observer only!")
        illuminant = _DEFAULT_ILLUMINANTS[space] if illuminant is None else illuminant
        illuminant, observer, *_ = colorimetry_kernels.check_colorimetry(illuminant=illuminant, observer=observer)
        if space is IndependentSpace.XYZ:
            values = inputs.check_XYZ(color, normalized=True, big_float=False)
        elif space is IndependentSpace.YXY:
            values = inputs.check_Yxy(color, big_float=False)
        else:
            values = inputs.check_numbers(color, 3, space.value)
        for name, value in (("_space", space), ("_values", tuple(float(i) for i in values)),
                            ("_illuminant", illuminant), ("_observer", observer), ("_depth", None), ("_options", {}),
                            ("_alpha", alpha)):
            object.__setattr__(self, name, value)
        # Converting once checks the values as the space's converters do
        self._get_XYZ(illuminant, observer, Adaptation.BRADFORD)

    #* New colors from the values of other color models. The R, G, B values they give are in `space`, and
    #* `space`, `depth`, `options`, `alpha` and `settings` are those of `Color`.
    @classmethod
    def _from_RGB_converter(cls, converter: Callable, values: tuple, arguments: dict, space, depth, options, alpha,
                            settings) -> "Color":
        """Returns an RGB color from the values of another color model, converted to R, G, B by `converter`"""
        with library_settings(**(settings or {})):
            RGB = converter(*values, **arguments, output=RGBOut.NORMALIZED)
        return cls(RGB, space=space, depth=depth, options=options, alpha=alpha, settings=settings)

    @classmethod
    def from_HSL(cls, *HSL, space = ColorSpace.SRGB, depth: int | None = None, options: dict | None = None,
                 alpha: int | float | None = None, settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HSL values, as `hue_models.HSL_to_RGB` reads them"""
        return cls._from_RGB_converter(hue_models.HSL_to_RGB, HSL, {}, space, depth, options, alpha, settings)

    @classmethod
    def from_HLS(cls, *HLS, space = ColorSpace.SRGB, depth: int | None = None, options: dict | None = None,
                 alpha: int | float | None = None, settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HLS values, as `hue_models.HLS_to_RGB` reads them"""
        return cls._from_RGB_converter(hue_models.HLS_to_RGB, HLS, {}, space, depth, options, alpha, settings)

    @classmethod
    def from_HSV(cls, *HSV, space = ColorSpace.SRGB, depth: int | None = None, options: dict | None = None,
                 alpha: int | float | None = None, settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HSV values, as `hue_models.HSV_to_RGB` reads them"""
        return cls._from_RGB_converter(hue_models.HSV_to_RGB, HSV, {}, space, depth, options, alpha, settings)

    @classmethod
    def from_HSI(cls, *HSI, gamut = Gamut.CLIP, mapping = GamutMapping.BINARY_SEARCH, space = ColorSpace.SRGB,
                 depth: int | None = None, options: dict | None = None, alpha: int | float | None = None,
                 settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HSI values, as `hue_models.HSI_to_RGB` reads them, with its arguments"""
        return cls._from_RGB_converter(hue_models.HSI_to_RGB, HSI, {"gamut": gamut, "mapping": mapping}, space, depth,
                                       options, alpha, settings)

    @classmethod
    def from_HSP(cls, *HSP, space = ColorSpace.SRGB, depth: int | None = None, options: dict | None = None,
                 alpha: int | float | None = None, settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HSP values, as `hue_models.HSP_to_RGB` reads them"""
        return cls._from_RGB_converter(hue_models.HSP_to_RGB, HSP, {}, space, depth, options, alpha, settings)

    @classmethod
    def from_HCL(cls, *HCL, gamma: int | float = 3, Y0: int | float = 100, exact: bool = True,
                 space = ColorSpace.SRGB, depth: int | None = None, options: dict | None = None,
                 alpha: int | float | None = None, settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HCL values, as `research_models.HCL_to_RGB` reads them, with its arguments"""
        return cls._from_RGB_converter(research_models.HCL_to_RGB, HCL, {"gamma": gamma, "Y0": Y0, "exact": exact},
                                       space, depth, options, alpha, settings)

    @classmethod
    def from_IHLS(cls, *IHLS, gamut = Gamut.CLIP, mapping = GamutMapping.BINARY_SEARCH, space = ColorSpace.SRGB,
                  depth: int | None = None, options: dict | None = None, alpha: int | float | None = None,
                  settings: dict | None = None) -> "Color":
        """### Returns an RGB color from IHLS values, as `research_models.IHLS_to_RGB` reads them, with its arguments"""
        return cls._from_RGB_converter(research_models.IHLS_to_RGB, IHLS, {"gamut": gamut, "mapping": mapping}, space,
                                       depth, options, alpha, settings)

    @classmethod
    def from_CMYK(cls, *CMYK, formula = CMYKFormula.MULTIPLICATIVE, space = ColorSpace.SRGB,
                  depth: int | None = None, options: dict | None = None, alpha: int | float | None = None,
                  settings: dict | None = None) -> "Color":
        """### Returns an RGB color from C, M, Y, K values, as `cmyk.CMYK_to_RGB` reads them, with its \
            arguments"""
        return cls._from_RGB_converter(cmyk.CMYK_to_RGB, CMYK, {"formula": formula}, space, depth, options, alpha,
                                       settings)

    @classmethod
    def from_YCbCr(cls, *YCbCr, standard = YCbCrStandard.BT_601, legal: bool = True, space = ColorSpace.SRGB,
                   depth: int | None = None, options: dict | None = None, alpha: int | float | None = None,
                   settings: dict | None = None) -> "Color":
        """### Returns an RGB color from Y'CbCr values, as `video.YCbCr_to_RGB` reads them, with its \
            arguments

        `depth` is the bit depth of the Y'CbCr codes too: None reads them as 8-bit.
        """
        arguments = {"standard": standard, "depth": 8 if depth is None else depth, "legal": legal}
        return cls._from_RGB_converter(video.YCbCr_to_RGB, YCbCr, arguments, space, depth, options, alpha, settings)

    @classmethod
    def from_DCDM(cls, *encoded, depth: int = 12, illuminant: Illuminant | None = None,
                  alpha: int | float | None = None, settings: dict | None = None) -> "Color":
        """### Returns an XYZ color from the DCDM X'Y'Z' values of digital cinema, as `video.DCDM_to_XYZ` \
            reads them, with its arguments

        DCDM stores XYZ with no white of its own: `illuminant` is the white the XYZ color has, as in `Color`. \
            Y is 1 at the 48 cd/m^2 white of cinema.
        """
        with library_settings(**(settings or {})):
            XYZ = video.DCDM_to_XYZ(*encoded, depth=depth, output=ScaleOut.NORMALIZED)
        return cls(XYZ, space=IndependentSpace.XYZ, illuminant=illuminant, alpha=alpha, settings=settings)

    def __setattr__(self, name: str, value) -> None:
        raise AttributeError("A Color can't be changed: its methods return new colors!")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("A Color can't be changed: its methods return new colors!")

    def __eq__(self, other) -> bool:
        """Colors are equal when they store the same values in the same color space, white and observer, with the \
            same bit depth, transfer function options and alpha. Their settings don't count."""
        if not isinstance(other, Color):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        parts = [f"{self.values}", f"space={self.space}"]
        if isinstance(self.space, IndependentSpace):
            parts += [f"illuminant={self.illuminant}", f"observer={self.observer}"]
        if self.depth is not None:
            parts.append(f"depth={self.depth}")
        if self.options:
            parts.append(f"options={self.options}")
        if self.alpha != 1:
            parts.append(f"alpha={self.alpha}")
        if self.settings:
            parts.append(f"settings={self.settings}")
        return f"Color({', '.join(parts)})"

    def _key(self) -> tuple:
        """What makes two colors equal"""
        return (self._space, self._values, self._illuminant, self._observer, self._depth,
                tuple(sorted(self._options.items())), self._alpha)

    @property
    def space(self) -> ColorSpace | IndependentSpace:
        """The color space of the values"""
        return self._space

    @property
    def values(self) -> TupleTriplet:
        """The values as floats: R, G, B on the 0-1 scale (encoded), or the values of the `IndependentSpace`"""
        return self._values

    @property
    def illuminant(self) -> Illuminant:
        """The white of the values: the color space's own for an RGB color"""
        return self._illuminant

    @property
    def observer(self) -> Observer:
        """The observer of the values: DEG_2 for an RGB color"""
        return self._observer

    @property
    def depth(self) -> int | None:
        """The bit depth of an RGB color, or None"""
        return self._depth

    @property
    def options(self) -> dict:
        """The options of an RGB color's transfer function (a copy)"""
        return dict(self._options)

    @property
    def alpha(self) -> float:
        """The alpha (opacity) on the 0-1 scale: 1 for a fully opaque color"""
        return self._alpha

    @property
    def settings(self) -> dict:
        """The color's own settings (a copy)"""
        return dict(self._settings)

    def change_settings(self, **values) -> "Color":
        """### Returns the same color with other settings of its own

        ### Args:
            `values`: The settings to change, by the names of `color_utilities.settings`. A value of None removes \
                the color's own value, so the library's holds again.

        ### Raises:
            TypeError: For a setting that doesn't exist, or a value of the wrong type

        ### Returns:
            Color: The same color with the new settings
        """
        own_settings = {**self._settings, **values}
        own_settings = {name: value for name, value in own_settings.items() if value is not None}
        return self._copy(settings=own_settings)

    def _copy(self, **changes) -> "Color":
        """Returns a new color with the stored arguments, some of them changed"""
        arguments = {"space": self._space, "alpha": self._alpha, "settings": self._settings}
        if isinstance(self._space, ColorSpace):
            arguments.update(depth=self._depth, options=self._options)
        else:
            arguments.update(illuminant=self._illuminant, observer=self._observer)
        arguments.update(changes)
        values = arguments.pop("values", self._values)
        return Color(values, **arguments)

    def _check_RGB(self, name: str) -> None:
        """Raises a TypeError for a method that only works on RGB colors"""
        if not isinstance(self._space, ColorSpace):
            raise TypeError(f"{name} works on RGB colors: convert the color to a ColorSpace first, with convert_to!")

    def _code_depth(self) -> int:
        """The bit depth for code values: the color's own, or 8"""
        return 8 if self._depth is None else self._depth

    def _get_XYZ(self, white: Illuminant, observer: Observer, adaptation: Adaptation) -> TupleTriplet:
        """Returns the color's XYZ on the 0-1 scale, relative to `white` and for `observer`"""
        space, values = self._space, self._values
        if isinstance(space, ColorSpace):
            return colorimetry.RGB_to_XYZ(values, depth=self._depth, illuminant=white, observer=observer,
                adaptation=adaptation, color_space=space, output=ScaleOut.NORMALIZED, **self._options)
        if observer is not self._observer:
            raise ValueError(f"{space.value} values can't change their observer. Only RGB colors can, as an estimate.")
        if space in _FROM_POLAR:
            values, space = _FROM_POLAR[space](values), _POLAR[space]

        if space is IndependentSpace.LAB:
            return colorimetry.Lab_to_XYZ(values, lab_illuminant=self._illuminant, xyz_illuminant=white,
                                          observer=observer, adaptation=adaptation, output=ScaleOut.NORMALIZED)
        if space is IndependentSpace.LUV:
            return colorimetry.Luv_to_XYZ(values, luv_illuminant=self._illuminant, xyz_illuminant=white,
                                          observer=observer, adaptation=adaptation, output=ScaleOut.NORMALIZED)
        if space is IndependentSpace.OKLAB:
            return colorimetry.Oklab_to_XYZ(
                values, xyz_illuminant=white, adaptation=adaptation, output=ScaleOut.NORMALIZED)
        if space is IndependentSpace.YXY:
            values = colorimetry.Yxy_to_XYZ(values, big_float=False, output=ScaleOut.NORMALIZED)
        if white is self._illuminant:
            return tuple(values)
        adapted = colorimetry.apply_chromatic_adaptation(values, self._illuminant, white, observer, adaptation)
        return tuple(float(i) for i in adapted)

    @staticmethod
    def _get_independent(XYZ: TupleTriplet, space: IndependentSpace, illuminant: Illuminant, observer: Observer,
                         adaptation: Adaptation) -> TupleTriplet:
        """Returns the values in `space` of XYZ on the 0-1 scale that are relative to `illuminant` already"""
        rectangular = _POLAR.get(space, space)
        if rectangular is IndependentSpace.LAB:
            values = colorimetry.XYZ_to_Lab(XYZ, big_float=False, xyz_illuminant=illuminant, lab_illuminant=illuminant,
                                            observer=observer, adaptation=adaptation)
        elif rectangular is IndependentSpace.LUV:
            values = colorimetry.XYZ_to_Luv(XYZ, big_float=False, xyz_illuminant=illuminant, luv_illuminant=illuminant,
                                            observer=observer, adaptation=adaptation)
        elif rectangular is IndependentSpace.OKLAB:
            values = colorimetry.XYZ_to_Oklab(XYZ, big_float=False, xyz_illuminant=illuminant, adaptation=adaptation)
        elif rectangular is IndependentSpace.YXY:
            values = colorimetry.XYZ_to_Yxy(
                XYZ, big_float=False, illuminant=illuminant, observer=observer, output=ScaleOut.NORMALIZED)
        else:
            values = XYZ
        return _TO_POLAR[space](values) if space in _TO_POLAR else values

    @_apply_own_settings
    def convert_to(
        self,
        space: ColorSpace | IndependentSpace,
        *,
        illuminant: Illuminant | None = None,
        observer: Observer | None = None,
        adaptation = Adaptation.BRADFORD,
        gamut = Gamut.CLIP,
        mapping = GamutMapping.BINARY_SEARCH,
        depth: int | None = None,
        options: dict | None = None) -> "Color":
        """### Returns the color in another color space

        #### An RGB color goes to another RGB color space with `colorimetry.RGB_to_RGB`, a space and its polar form \
            convert into each other directly, and everything else goes through XYZ with the converters of both \
            spaces.

        ### Args:
            `space` (ColorSpace | IndependentSpace): The color space of the new color
            `illuminant` (Illuminant | None, optional): Only for an `IndependentSpace` other than Oklab and OkLCh: \
                the white of the new color. None keeps this color's white (its color space's for an RGB color), \
                so nothing is adapted. Defaults to None.
            `observer` (Observer | None, optional): Only for an `IndependentSpace`: the observer of the new color. \
                None keeps this color's. Only RGB colors can go to the 10° observer, as an estimate. Defaults to None.
            `adaptation` (Adaptation, optional): The adaptation method between two whites. Defaults to BRADFORD.
            `gamut` (Gamut, optional): For an RGB color space: what a color outside its range gets, see `Gamut`. \
                Defaults to CLIP.
            `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`. Defaults to BINARY_SEARCH.
            `depth` (int | None, optional): For an RGB color space: the bit depth of the new color. None keeps this \
                color's for an RGB color. Defaults to None.
            `options` (dict | None, optional): For an RGB color space: the options of its transfer function. \
                Defaults to None.

        ### Raises:
            TypeError: If an argument isn't a member of its enum, or is given for the wrong kind of color space
            ValueError: If the observer changes for a color that isn't RGB, or Oklab gets another white or observer

        ### Returns:
            Color: The color in `space`, with this color's alpha and settings

        ### References:
            - The references of `colorimetry.RGB_to_RGB` and of the converters to and from XYZ of both spaces
        """
        _, _, _, adaptation, _ = colorimetry_kernels.check_colorimetry(adaptation=adaptation)
        if not isinstance(gamut, Gamut):
            raise TypeError("gamut must be a Gamut member!")
        if not isinstance(mapping, GamutMapping):
            raise TypeError("mapping must be a GamutMapping member!")

        if isinstance(space, ColorSpace):
            if illuminant is not None or observer is not None:
                raise TypeError("An RGB color space has its own illuminant and the 2° observer: leave them out!")
            if isinstance(self._space, ColorSpace):
                values = colorimetry.RGB_to_RGB(
                    self._values, source=self._space, target=space, depth=self._depth, target_depth=depth,
                    adaptation=adaptation, gamut=gamut, mapping=mapping, source_options=self._options,
                    target_options=options, output=RGBOut.NORMALIZED)
                depth = self._depth if depth is None else depth
            else:
                white = CS[space]["illuminant"]
                XYZ = self._get_XYZ(white, self._observer, adaptation)
                values = colorimetry.XYZ_to_RGB(XYZ, big_float=False, depth=depth, illuminant=white,
                    observer=self._observer, adaptation=adaptation, color_space=space, gamut=gamut,
                    mapping=mapping, output=RGBOut.NORMALIZED, **(options or {}))
            return Color(values, space=space, depth=depth, options=options, alpha=self._alpha, settings=self._settings)

        if not isinstance(space, IndependentSpace):
            raise TypeError(f"space must be a ColorSpace or an IndependentSpace member, got {space!r}!")
        if depth is not None or options:
            raise TypeError("depth and options are only for RGB color spaces!")
        observer = self._observer if observer is None else observer
        if space in _OKLAB_SPACES:
            if illuminant not in (None, Illuminant.CSS_D65):
                raise ValueError(f"{space.value} always has the CSS_D65 white, got {illuminant}!")
            if observer is not Observer.DEG_2:
                raise ValueError(f"{space.value} is defined for the 2° observer only!")
            illuminant = Illuminant.CSS_D65
        else:
            illuminant = self._illuminant if illuminant is None else illuminant
        illuminant, observer, *_ = colorimetry_kernels.check_colorimetry(illuminant=illuminant, observer=observer)

        if (space is self._space and illuminant is self._illuminant and observer is self._observer):
            return self
        # A space and its polar form convert into each other without going through XYZ
        same_white = illuminant is self._illuminant and observer is self._observer
        if (same_white and isinstance(self._space, IndependentSpace)
                and _POLAR.get(space, space) is _POLAR.get(self._space, self._space)):
            to_space = _TO_POLAR[space] if space in _POLAR else _FROM_POLAR[self._space]
            return Color(to_space(self._values), space=space, illuminant=illuminant, observer=observer,
                         alpha=self._alpha, settings=self._settings)

        XYZ = self._get_XYZ(illuminant, observer, adaptation)
        values = self._get_independent(XYZ, space, illuminant, observer, adaptation)
        return Color(values, space=space, illuminant=illuminant, observer=observer, alpha=self._alpha,
                     settings=self._settings)

    #* The values of an RGB color in other forms
    def _add_alpha(self, color: HexOrTuple, depth: int, output: RGBOut) -> HexOrTuple:
        """Adds the alpha to R, G, B values in an output format, in the same form as each of them"""
        max_value = (2 ** depth) - 1
        match output:
            case RGBOut.HEX | RGBOut.HEXP:
                digits = len(f"{max_value:x}")  # As many digits as one of R, G and B has at this depth
                return f"{color}{numeric.round_half_up(self._alpha * max_value):0{digits}x}"
            case RGBOut.ROUND:
                return (*color, numeric.round_half_up(self._alpha * max_value))
            case RGBOut.NORMALIZED:
                return (*color, self._alpha)
            case _:
                return (*color, self._alpha * max_value)

    @_apply_own_settings
    def get_RGB(self, depth: int | None = None, output = RGBOut.ROUND, alpha: bool = False) -> HexOrTuple:
        """### Returns the R, G, B values of an RGB color in an output format

        ### Args:
            `depth` (int | None, optional): The bit depth of the output. None uses the color's, or 8. \
                Defaults to None.
            `output` (RGBOut, optional): The output format, see `RGBOut`. Values outside the range raise with \
                `HEX`, `HEXP` and `ROUND`.
            `alpha` (bool, optional): Whether the alpha follows R, G and B, in the same form as each of them: \
                one more group of hex digits, or a 4th value. Defaults to False.

        ### Raises:
            TypeError: If the color isn't RGB, or `output` isn't an RGBOut member
            ValueError: With `HEX`, `HEXP` or `ROUND`, for a value outside the range

        ### Returns:
            HexOrTuple: Red, Green, Blue, and the alpha with `alpha`
        """
        self._check_RGB("get_RGB")
        depth = self._code_depth() if depth is None else inputs.check_depth(depth)
        RGB = outputs.apply_gamut(self._values, Gamut.KEEP, output, depth=depth)
        color = outputs.return_RGB(RGB, depth=depth, normalized_input=True, clamp=False, output=output)
        return self._add_alpha(color, depth, output) if alpha else color

    @_apply_own_settings
    def get_hex(self, depth: int | None = None, pound: bool = True, alpha: bool = False) -> str:
        """### Returns an RGB color as a hex string, as `rgb.RGB_to_Hex` does

        ### Args:
            `depth` (int | None, optional): The bit depth of the output. None uses the color's, or 8. \
                Defaults to None.
            `pound` (bool, optional): Whether the string starts with a pound sign. Defaults to True.
            `alpha` (bool, optional): Whether the alpha's hex digits follow R, G and B ("#ff804080"). \
                Defaults to False.

        ### Raises:
            TypeError: If the color isn't RGB
            ValueError: For a value outside 0-1

        ### Returns:
            str: The hex string, "#c0ffee" or "c0ffee"

        ### References:
            - CSS Color 4, 5.2, the alpha in hex: https://www.w3.org/TR/css-color-4/#hex-notation
        """
        self._check_RGB("get_hex")
        depth = self._code_depth() if depth is None else inputs.check_depth(depth)
        color = rgb.RGB_to_Hex(self._values, depth=depth, pound=pound)
        return self._add_alpha(color, depth, RGBOut.HEX) if alpha else color

    @_apply_own_settings
    def get_HSL(self, output = HueOut.ROUND) -> HueTriplet:
        """### Returns an RGB color's HSL values, as `hue_models.RGB_to_HSL` does"""
        self._check_RGB("get_HSL")
        return hue_models.RGB_to_HSL(self._values, output=output)

    @_apply_own_settings
    def get_HLS(self, output = HueOut.ROUND) -> HueTriplet:
        """### Returns an RGB color's HLS values, as `hue_models.RGB_to_HLS` does"""
        self._check_RGB("get_HLS")
        return hue_models.RGB_to_HLS(self._values, output=output)

    @_apply_own_settings
    def get_HSV(self, output = HueOut.ROUND) -> HueTriplet:
        """### Returns an RGB color's HSV values, as `hue_models.RGB_to_HSV` does"""
        self._check_RGB("get_HSV")
        return hue_models.RGB_to_HSV(self._values, output=output)

    @_apply_own_settings
    def get_HSI(self, output = HueOut.ROUND) -> HueTriplet:
        """### Returns an RGB color's HSI values, as `hue_models.RGB_to_HSI` does"""
        self._check_RGB("get_HSI")
        return hue_models.RGB_to_HSI(self._values, output=output)

    @_apply_own_settings
    def get_HSP(self, output = HueOut.ROUND) -> HueTriplet:
        """### Returns an RGB color's HSP values, as `hue_models.RGB_to_HSP` does"""
        self._check_RGB("get_HSP")
        return hue_models.RGB_to_HSP(self._values, output=output)

    @_apply_own_settings
    def get_HCL(self, gamma: int | float = 3, Y0: int | float = 100, output = HueOut.DIRECT) -> TupleTriplet:
        """### Returns an RGB color's HCL values, as `research_models.RGB_to_HCL` does, with its arguments"""
        self._check_RGB("get_HCL")
        return research_models.RGB_to_HCL(self._values, gamma=gamma, Y0=Y0, output=output)

    @_apply_own_settings
    def get_IHLS(self, output = HueOut.ROUND) -> HueTriplet:
        """### Returns an RGB color's IHLS values, as `research_models.RGB_to_IHLS` does"""
        self._check_RGB("get_IHLS")
        return research_models.RGB_to_IHLS(self._values, output=output)

    @_apply_own_settings
    def get_CMYK(self, formula = CMYKFormula.MULTIPLICATIVE, output = ScaleOut.ROUND) -> tuple:
        """### Returns an RGB color's C, M, Y, K values, as `cmyk.RGB_to_CMYK` does, with its arguments"""
        self._check_RGB("get_CMYK")
        return cmyk.RGB_to_CMYK(self._values, formula=formula, output=output)

    @_apply_own_settings
    def get_YCbCr(
        self,
        standard = YCbCrStandard.BT_601,
        depth: int | None = None,
        legal: bool = True,
        output = ScaleOut.ROUND) -> TupleTriplet:
        """### Returns an RGB color's Y'CbCr values, as `video.RGB_to_YCbCr` does, with its arguments

        `depth` is the bit depth of the output codes: None uses the color's, or 8.
        """
        self._check_RGB("get_YCbCr")
        depth = self._code_depth() if depth is None else depth
        return video.RGB_to_YCbCr(
            self._values, standard=standard, depth=depth, target_depth=depth, legal=legal, output=output)

    @_apply_own_settings
    def get_WebSafe_color(self) -> "Color":
        """### Returns the nearest web-safe color of an RGB color, as `rgb.RGB_to_WebSafe` does"""
        self._check_RGB("get_WebSafe_color")
        return self._copy(values=rgb.RGB_to_WebSafe(self._values, output=RGBOut.NORMALIZED))

    #* The functions of measure, adjust, schemes and mixing, for RGB colors. They read the values as sRGB, as the
    #* functions do, and the colors they return keep this color's alpha unless the function mixes alphas.
    def _make_RGB(self, values: TupleTriplet) -> "Color":
        """Returns a color in this color's RGB color space, with its bit depth, options, alpha and settings"""
        return self._copy(values=values)

    def _get_other_color(self, color) -> "Color":
        """Returns another color as a Color: a hex string or values are read in this color's color space, with \
            its white, observer, bit depth and transfer function options"""
        if isinstance(color, Color):
            return color
        if isinstance(color, (str, tuple, list)):
            return self._copy(values=color, alpha=None)
        raise TypeError(f"A color must be a Color, a hex string or a tuple/list of values, got {type(color).__name__}!")

    def _read_color(self, color) -> "Color":
        """Returns another color in this RGB color's color space, bit depth and transfer function options: a Color \
            is converted to them, with its own settings, and a hex string or R, G, B values are read in them"""
        if isinstance(color, Color):
            return color.convert_to(self._space, depth=self._depth, options=self._options or None)
        return self._get_other_color(color)

    @_apply_own_settings
    def get_color_brightness(self, method = BrightnessMethod.CIE_LIGHTNESS, output = ScaleOut.DIRECT) -> int | float:
        """### Returns how bright an RGB color is, as `measure.get_color_brightness` does, with its arguments"""
        self._check_RGB("get_color_brightness")
        return measure.get_color_brightness(self._values, method=method, output=output)

    @_apply_own_settings
    def get_hue(self, output = ScaleOut.DIRECT) -> int | float:
        """### Returns an RGB color's hue, as `measure.get_hue` does"""
        self._check_RGB("get_hue")
        return measure.get_hue(self._values, output=output)

    @_apply_own_settings
    def saturate(self, value: int | float = 5, mode = ColorModel.HSV) -> "Color":
        """### Returns a more saturated RGB color, as `adjust.saturate` does, with its arguments"""
        self._check_RGB("saturate")
        RGB = adjust.saturate(self._values, depth=self._code_depth(), value=value, mode=mode, output=RGBOut.NORMALIZED)
        return self._make_RGB(RGB)

    @_apply_own_settings
    def desaturate(self, value: int | float = 5, mode = ColorModel.HSV) -> "Color":
        """### Returns a less saturated RGB color, as `adjust.desaturate` does, with its arguments"""
        self._check_RGB("desaturate")
        RGB = adjust.desaturate(self._values, depth=self._code_depth(), value=value, mode=mode,
                                output=RGBOut.NORMALIZED)
        return self._make_RGB(RGB)

    @_apply_own_settings
    def change_color_brightness(
        self,
        value: int | float = 5,
        operation = BrightnessChange.DARKEN,
        mode = ColorModel.RGB) -> "Color":
        """### Returns a darker or brighter RGB color, as `adjust.change_color_brightness` does, with its \
            arguments. In RGB mode, `value` is in code values of the color's bit depth (or 8)."""
        self._check_RGB("change_color_brightness")
        RGB = adjust.change_color_brightness(self._values, depth=self._code_depth(), value=value, operation=operation,
                                             mode=mode, output=RGBOut.NORMALIZED)
        return self._make_RGB(RGB)

    @_apply_own_settings
    def halve_color(self, operation = BrightnessChange.DARKEN) -> "Color":
        """### Returns an RGB color made darker or brighter by half, as `adjust.halve_color` does"""
        self._check_RGB("halve_color")
        return self._make_RGB(adjust.halve_color(self._values, operation=operation, output=RGBOut.NORMALIZED))

    @_apply_own_settings
    def get_complementary_color(self) -> "Color":
        """### Returns an RGB color's complementary color, as `schemes.get_complementary_color` does"""
        self._check_RGB("get_complementary_color")
        return self._make_RGB(schemes.get_complementary_color(self._values, output=RGBOut.NORMALIZED))

    @_apply_own_settings
    def make_monochrome_scheme(self, new_colors: int = 4, seed: int | None = None, mode = ColorModel.HSL) -> list:
        """### Returns colors with an RGB color's hue, as `schemes.make_monochrome_scheme` does, with its \
            arguments"""
        self._check_RGB("make_monochrome_scheme")
        colors = schemes.make_monochrome_scheme(self._values, new_colors=new_colors, seed=seed, mode=mode,
                                                output=RGBOut.NORMALIZED)
        return [self._make_RGB(RGB) for RGB in colors]

    @_apply_own_settings
    def make_monochrome_scheme_alt(
        self,
        new_colors: int = 4,
        step: float | None = None,
        growth: float = 1.0,
        step_variation: float = 0.0,
        saturation_variation: float = 0.35,
        seed: int | None = 57,
        lightness_range: tuple = (0.1, 0.9),
        keep_chroma: bool = False) -> list:
        """### Returns colors with an RGB color's hue and HSL lightness values spaced around its own, as \
            `schemes.make_monochrome_scheme_alt` does, with its arguments"""
        self._check_RGB("make_monochrome_scheme_alt")
        colors = schemes.make_monochrome_scheme_alt(
            self._values, new_colors=new_colors, step=step, growth=growth, step_variation=step_variation,
            saturation_variation=saturation_variation, seed=seed, lightness_range=lightness_range,
            keep_chroma=keep_chroma, output=RGBOut.NORMALIZED)
        return [self._make_RGB(RGB) for RGB in colors]

    @_apply_own_settings
    def make_analogous_scheme(
        self,
        output_colors: int = 3,
        seed: int | None = None,
        lightness_range: tuple = (5, 100),
        saturation_range: tuple = (5, 100),
        mode = ColorModel.HSL) -> list:
        """### Returns an analogous scheme of an RGB color, as `schemes.make_analogous_scheme` does, with its \
            arguments. The color itself is in the middle."""
        self._check_RGB("make_analogous_scheme")
        colors = schemes.make_analogous_scheme(self._values, output_colors=output_colors, seed=seed,
                                               lightness_range=lightness_range, saturation_range=saturation_range,
                                               mode=mode, output=RGBOut.NORMALIZED)
        return [self._make_RGB(RGB) for RGB in colors]

    @_apply_own_settings
    def make_triadic_scheme(self, angle: int | float = 120, complementary: bool = True) -> list:
        """### Returns the two other colors of a triad of an RGB color, as `schemes.make_triadic_scheme` \
            does, with its arguments"""
        self._check_RGB("make_triadic_scheme")
        colors = schemes.make_triadic_scheme(self._values, angle=angle, complementary=complementary,
                                             output=RGBOut.NORMALIZED)
        return [self._make_RGB(RGB) for RGB in colors]

    @_apply_own_settings
    def make_tetradic_scheme(self, angle: int | float = 30) -> list:
        """### Returns the three other colors of a tetrad of an RGB color, as `schemes.make_tetradic_scheme` \
            does, with its arguments"""
        self._check_RGB("make_tetradic_scheme")
        colors = schemes.make_tetradic_scheme(self._values, angle=angle, output=RGBOut.NORMALIZED)
        return [self._make_RGB(RGB) for RGB in colors]

    #* The methods that take other colors take each one as a Color, converted to this color's RGB color space
    #* with its own settings, or as a hex string or R, G, B values in this color's color space and bit depth.
    #* Without alpha in their names, they mix the alphas the same way as the colors, which gives CSS's result
    #* when the alphas are equal.
    @_apply_own_settings
    def interpolate_color(self, other, factor: int | float = 50, space = MixSpace.SRGB) -> "Color":
        """### Mixes an RGB color with another color, as `mixing.interpolate_color` does, with its arguments

        ### References:
            - CSS Color 4, 13.5, mixing alphas: https://www.w3.org/TR/css-color-4/#interpolation-alpha
        """
        self._check_RGB("interpolate_color")
        other = self._read_color(other)
        RGB = mixing.interpolate_color(self._values, other.values, factor=factor, space=space, output=RGBOut.NORMALIZED)
        return self._copy(values=RGB, alpha=self._alpha + factor / 100 * (other.alpha - self._alpha))

    @_apply_own_settings
    def get_gradient(self, *colors, steps: int = 4, space = MixSpace.SRGB) -> list:
        """### Returns a gradient from an RGB color through the other colors, as `mixing.get_gradient` does, \
            with its arguments

        The list starts with this color and has the other colors in this color's RGB color space.
        """
        self._check_RGB("get_gradient")
        stops = [self, *(self._read_color(color) for color in colors)]
        gradient = mixing.get_gradient(*(stop.values for stop in stops), steps=steps, space=space,
                                       output=RGBOut.NORMALIZED)
        parts = steps + 1  # The new colors split the way between each pair into steps + 1 parts
        result = []
        for index, RGB in enumerate(gradient):
            pair, step = divmod(index, parts)
            if step == 0:
                result.append(self._copy(values=stops[pair].values, alpha=stops[pair].alpha))
            else:
                start, end = stops[pair].alpha, stops[pair + 1].alpha
                result.append(self._copy(values=RGB, alpha=start + (end - start) * step / parts))
        return result

    @_apply_own_settings
    def get_mean_color(self, *colors, space = MixSpace.SRGB) -> "Color":
        """### Returns the mean color of an RGB color and the other colors, as `mixing.get_mean_color` does, \
            with its arguments"""
        self._check_RGB("get_mean_color")
        all_colors = [self, *(self._read_color(color) for color in colors)]
        RGB = mixing.get_mean_color(*(color.values for color in all_colors), space=space, output=RGBOut.NORMALIZED)
        return self._copy(values=RGB, alpha=sum(color.alpha for color in all_colors) / len(all_colors))

    @_apply_own_settings
    def composite_colors(self, backdrop) -> "Color":
        """### Places an RGB color over the backdrop color (alpha compositing), as `mixing.composite_colors` \
            does"""
        self._check_RGB("composite_colors")
        backdrop = self._read_color(backdrop)
        *RGB, alpha = mixing.composite_colors((*self._values, self._alpha), (*backdrop.values, backdrop.alpha),
                                              output=RGBOut.NORMALIZED)
        return self._copy(values=tuple(RGB), alpha=alpha)

    @_apply_own_settings
    def interpolate_color_with_alpha(self, other, percent: int | float = 50) -> "Color":
        """### Mixes an RGB color with another color, each with its alpha, as \
            `mixing.interpolate_color_with_alpha` does, with its arguments"""
        self._check_RGB("interpolate_color_with_alpha")
        other = self._read_color(other)
        *RGB, alpha = mixing.interpolate_color_with_alpha((*self._values, self._alpha), (*other.values, other.alpha),
                                                          percent=percent, output=RGBOut.NORMALIZED)
        return self._copy(values=tuple(RGB), alpha=alpha)

    @_apply_own_settings
    def map_into_gamut(self, adaptation = Adaptation.BRADFORD, mapping = GamutMapping.BINARY_SEARCH) -> "Color":
        """### Maps an RGB color with values outside 0-1 into its color space's gamut, as \
            `colorimetry.map_into_gamut` does, with its arguments"""
        self._check_RGB("map_into_gamut")
        RGB = colorimetry.map_into_gamut(self._values, depth=self._depth, adaptation=adaptation,
                                         color_space=self._space, mapping=mapping, output=RGBOut.NORMALIZED,
                                         **self._options)
        return self._make_RGB(RGB)

    #* For any color
    @_apply_own_settings
    def is_in_gamut(
        self,
        color_space = ColorSpace.SRGB,
        adaptation = Adaptation.BRADFORD,
        options: dict | None = None) -> bool:
        """### Checks whether the color is inside the gamut of an RGB color space, as `colorimetry.is_in_gamut` \
            does, with its arguments. `options` are those of the color space's transfer function."""
        color_space = colorimetry_kernels.check_colorimetry(color_space=color_space)[2]
        white = CS[color_space]["illuminant"]
        XYZ = self._get_XYZ(white, self._observer, adaptation)
        return colorimetry.is_in_gamut(XYZ, big_float=False, illuminant=white, observer=self._observer,
                                       adaptation=adaptation, color_space=color_space, **(options or {}))

    @_apply_own_settings
    def get_max_chroma(
        self,
        color_space = ColorSpace.SRGB,
        adaptation = Adaptation.BRADFORD,
        options: dict | None = None) -> float:
        """### Returns the largest OkLCh chroma an RGB color space can show at the color's OkLCh lightness and hue, \
            as `colorimetry.get_max_chroma` does, with its arguments. `options` are those of the color space's \
            transfer function."""
        lightness, _, hue = self.convert_to(IndependentSpace.OKLCH, adaptation=adaptation).values
        return colorimetry.get_max_chroma(lightness, hue, adaptation=adaptation, color_space=color_space,
                                          **(options or {}))

    @_apply_own_settings
    def get_Luv_saturation(self) -> float:
        """### Returns the CIE 1976 u,v saturation of the color, as `colorimetry.get_Luv_saturation` does

        The color is taken to L*u*v* with its own white (its color space's for an RGB color) and observer.
        """
        return colorimetry.get_Luv_saturation(self.convert_to(IndependentSpace.LUV).values)

    @_apply_own_settings
    def get_DCDM(self, depth: int = 12, output = RGBOut.ROUND) -> HexOrTuple:
        """### Returns the DCDM X'Y'Z' values of digital cinema of the color, as `video.XYZ_to_DCDM` does, \
            with its arguments

        DCDM stores XYZ with no white of its own, so the color's XYZ is relative to its own white (its color \
            space's for an RGB color), with Y = 1 at the 48 cd/m^2 white of cinema.

        ### Raises:
            ValueError: For the 10° observer (DCDM stores CIE 1931 XYZ), or as `video.XYZ_to_DCDM` does
        """
        if self._observer is not Observer.DEG_2:
            raise ValueError("DCDM stores CIE 1931 XYZ, of the 2° observer!")
        XYZ = self._get_XYZ(self._illuminant, self._observer, Adaptation.BRADFORD)
        return video.XYZ_to_DCDM(XYZ, big_float=False, depth=depth, output=output)

    #* The color differences take the other color as a Color, or as a hex string or values in this color's color
    #* space, with its white, observer, bit depth and transfer function options
    @_apply_own_settings
    def get_DeltaE2000(self, other, kL: int | float = 1, kC: int | float = 1, kH: int | float = 1) -> float:
        """### Returns the CIEDE2000 difference of two colors, as `colorimetry.get_DeltaE2000` does, with its \
            arguments

        Both colors are taken to L*a*b* with this color's white and observer (each with its own settings).
        """
        other = self._get_other_color(other)
        lab1 = self.convert_to(IndependentSpace.LAB)
        lab2 = other.convert_to(IndependentSpace.LAB, illuminant=lab1.illuminant, observer=lab1.observer)
        return colorimetry.get_DeltaE2000(lab1.values, lab2.values, kL=kL, kC=kC, kH=kH)

    @_apply_own_settings
    def get_DeltaE_OK(self, other) -> float:
        """### Returns the deltaEOK difference of two colors, as `colorimetry.get_DeltaE_OK` does

        Both colors are taken to Oklab (each with its own settings).
        """
        other = self._get_other_color(other)
        oklab1 = self.convert_to(IndependentSpace.OKLAB)
        oklab2 = other.convert_to(IndependentSpace.OKLAB)
        return colorimetry.get_DeltaE_OK(oklab1.values, oklab2.values)
