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
from math import inf
from os import PathLike

from numpy import ndarray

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
from ._internal import icc_profiles, inputs, numeric, outputs
from ._kernels import colorimetry as colorimetry_kernels
from ._kernels import convert as convert_kernels
from ._kernels import icc_conversions as conversion_kernels
from ._kernels.transfer_functions import checks
from .convert import convert
from .data.color_spaces import COLOR_SPACES as CS
from .data.constants import DEFAULT_CMYK_PROFILE
from .options import (Adaptation, BrightnessChange, BrightnessMethod, CMCWeights, CMYKFormula, ColorModel, ColorSpace,
                      Gamut, GamutMapping, HueInterpolation, HueOut, ICCRenderingIntent, Illuminant, IndependentSpace,
                      MixSpace, Observer, RGBOut, ScaleOut, YCbCrStandard)
from .settings import SettingsBlock, settings as library_settings
from .types import HexOrTuple, HueTriplet, Triplet, TupleTriplet

__all__ = ["Color"]


def _check_alpha(alpha: float) -> float:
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
        *RGB, alpha = inputs.read_Hex_digits(hex_digits, digits)
        return RGB, alpha / max_value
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
        of a color space that doesn't depend on a device (an `IndependentSpace` member) with its white and \
        observer. Colors can't be changed: every method that makes a color returns a new one.

    An RGB color can be outside the gamut, with values outside 0-1. The methods that read its values as an sRGB color \
        (its hue models, approximate CMYK and Y'CbCr, and the ones that change, mix or make schemes of colors) take \
        only values in range 0-1, as the functions they call, and raise a ValueError for the others, even for \
        1.00001. Bring the color into the gamut first, with `map_into_gamut`, or with `convert_to` and its own \
        color space, which clips. `get_RGB` and `get_hex` take any value that rounds to a code of their bit depth.

    Each color can have its own settings, which hold instead of `color_utilities.settings` only inside its \
        methods, for this thread. The colors a method returns keep them.

    ### Args:
        `color` (AnyColor | NumericColor): The values, in 3 consecutive values or a tuple/list of them. \
            RGB colors also take a hex string ("ff8040" or "#ff8040"), and ints as code values of `depth` \
            and floats on the 0-1 scale (possibly outside it, for colors outside the gamut). XYZ takes \
            floats on the 0-1 scale (Y = 1 at the white) or ints on the 0-100 scale, and Yxy the same for Y.
        `space` (ColorSpace | IndependentSpace, optional): The color space of the values. Defaults to SRGB.
        `white` (Illuminant | Triplet | None, optional): Only for an `IndependentSpace`: the white of the values, \
            see `Illuminant`. None gives the default of the library's converters: D65 for XYZ, Yxy, L*u*v* and LCh(uv), \
            and ICC_D50 for L*a*b* and LCh(ab). Oklab and OkLCh always have CSS_D65. Defaults to None.
        `observer` (Observer, optional): Only for an `IndependentSpace`: the observer of the values. \
            RGB colors define 2° colorimetry, and Oklab and OkLCh are 2° only. Defaults to DEG_2.
        `depth` (int | None, optional): Only for an RGB color: the bit depth of int and hex values, \
            also passed to the transfer function. None reads ints as 8-bit and leaves the transfer \
            function its own default depth. Defaults to None.
        `options` (dict | None, optional): Only for an RGB color: the options of its color space's \
            transfer function, listed in the `ColorSpace` docstring. Defaults to None.
        `alpha` (float | None, optional): The alpha (opacity) on the 0-1 scale, 0 fully transparent. An RGB \
            color can also get it as a 4th value, in the same form as R, G and B, or as one more group of hex \
            digits ("ff804080"). None takes that one, and makes the color fully opaque if it isn't there. \
            Defaults to None.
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
    __slots__ = ("_space", "_values", "_white", "_observer", "_depth", "_options", "_alpha", "_settings")
    # Set once, through object.__setattr__
    _space: ColorSpace | IndependentSpace
    _values: TupleTriplet
    _white: Illuminant | TupleTriplet
    _observer: Observer
    _depth: int | None
    _options: dict
    _alpha: float
    _settings: dict

    def __init__(
        self,
        *color,
        space: ColorSpace | IndependentSpace = ColorSpace.SRGB,
        white: Illuminant | Triplet | None = None,
        observer = Observer.DEG_2,
        depth: int | None = None,
        options: dict | None = None,
        alpha: float | None = None,
        settings: dict | None = None) -> None:
        own_settings = dict(settings or {})
        SettingsBlock(own_settings)  # Checks the names and the types of the values
        object.__setattr__(self, "_settings", own_settings)
        with library_settings(**own_settings):
            if isinstance(space, ColorSpace):
                self._set_RGB(color, space, white, observer, depth, options, alpha)
            elif isinstance(space, IndependentSpace):
                self._set_independent(color, space, white, observer, depth, options, alpha)
            else:
                raise TypeError(f"space must be a ColorSpace or an IndependentSpace member, got {space!r}!")

    def _set_RGB(self, color, space, white, observer, depth, options, alpha) -> None:
        """Checks and stores the values of an RGB color"""
        if white is not None:
            raise TypeError("An RGB color has the white of its color space: leave white out!")
        if observer is not Observer.DEG_2:
            raise ValueError("RGB colors define 2° colorimetry, so an RGB color's observer is DEG_2!")
        depth = None if depth is None else inputs.check_depth(depth)
        values, given_alpha = _split_alpha(color, 8 if depth is None else depth)
        if given_alpha is not None and alpha is not None:
            raise TypeError("The alpha is given twice: as a 4th value or in the hex string, and as alpha!")
        alpha = given_alpha if given_alpha is not None else 1.0 if alpha is None else _check_alpha(alpha)
        RGB = inputs.check_color(values, depth=8 if depth is None else depth, normalized=True, limits=None)
        options = dict(options or {})
        transfer_options = options if depth is None else {**options, "depth": depth}
        if transfer_options:
            checks.check_options(CS[space].transfer_kernel, transfer_options)
        # Decoding once finds the options that the transfer function doesn't take, and the values it can't decode
        CS[space].transfer_kernel(RGB, decode=True, **transfer_options)
        for name, value in (("_space", space), ("_values", tuple(float(i) for i in RGB)),
                            ("_white", CS[space].illuminant), ("_observer", Observer.DEG_2),
                            ("_depth", depth), ("_options", options), ("_alpha", alpha)):
            object.__setattr__(self, name, value)

    def _set_independent(self, color, space, white, observer, depth, options, alpha) -> None:
        """Checks and stores the values of a color in a color space that doesn't depend on a device"""
        if depth is not None or options:
            raise TypeError("depth and options are only for RGB colors!")
        alpha = 1.0 if alpha is None else _check_alpha(alpha)
        if space in convert_kernels.OKLAB_SPACES and white is not None and white is not Illuminant.CSS_D65:
            raise ValueError(f"{space.value} always has the CSS_D65 white, got {white}!")
        if space in convert_kernels.OKLAB_SPACES and observer is not Observer.DEG_2:
            raise ValueError(f"{space.value} is defined for the 2° observer only!")
        white = convert_kernels.SPACES[space].white if white is None else white
        white, observer, *_ = colorimetry_kernels.check_colorimetry(white=white, observer=observer)
        values = inputs.check_independent(color, space, big_float=False)
        for name, value in (("_space", space), ("_values", tuple(float(i) for i in values)),
                            ("_white", white), ("_observer", observer), ("_depth", None), ("_options", {}),
                            ("_alpha", alpha)):
            object.__setattr__(self, name, value)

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
                 alpha: float = 1.0, settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HSL values, as `hue_models.HSL_to_RGB` reads them"""
        return cls._from_RGB_converter(hue_models.HSL_to_RGB, HSL, {}, space, depth, options, alpha, settings)

    @classmethod
    def from_HLS(cls, *HLS, space = ColorSpace.SRGB, depth: int | None = None, options: dict | None = None,
                 alpha: float = 1.0, settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HLS values, as `hue_models.HLS_to_RGB` reads them"""
        return cls._from_RGB_converter(hue_models.HLS_to_RGB, HLS, {}, space, depth, options, alpha, settings)

    @classmethod
    def from_HSV(cls, *HSV, space = ColorSpace.SRGB, depth: int | None = None, options: dict | None = None,
                 alpha: float = 1.0, settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HSV values, as `hue_models.HSV_to_RGB` reads them"""
        return cls._from_RGB_converter(hue_models.HSV_to_RGB, HSV, {}, space, depth, options, alpha, settings)

    @classmethod
    def from_HSI(cls, *HSI, gamut = Gamut.CLIP, mapping = GamutMapping.BINARY_SEARCH, space = ColorSpace.SRGB,
                 depth: int | None = None, options: dict | None = None, alpha: float = 1.0,
                 settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HSI values, as `hue_models.HSI_to_RGB` reads them, with its arguments"""
        return cls._from_RGB_converter(hue_models.HSI_to_RGB, HSI, {"gamut": gamut, "mapping": mapping}, space, depth,
                                       options, alpha, settings)

    @classmethod
    def from_HSP(cls, *HSP, gamut = Gamut.CLIP, mapping = GamutMapping.BINARY_SEARCH, space = ColorSpace.SRGB,
                 depth: int | None = None, options: dict | None = None, alpha: float = 1.0,
                 settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HSP values, as `hue_models.HSP_to_RGB` reads them, with its arguments"""
        return cls._from_RGB_converter(hue_models.HSP_to_RGB, HSP, {"gamut": gamut, "mapping": mapping}, space, depth,
                                       options, alpha, settings)

    @classmethod
    def from_HCL(cls, *HCL, gamma: int | float = 3, Y0: int | float = 100, exact: bool = True,
                 gamut = Gamut.CLIP, mapping = GamutMapping.BINARY_SEARCH, space = ColorSpace.SRGB,
                 depth: int | None = None, options: dict | None = None, alpha: float = 1.0,
                 settings: dict | None = None) -> "Color":
        """### Returns an RGB color from HCL values, as `research_models.HCL_to_RGB` reads them, with its arguments

        `depth` also sets the scale of C and L: None reads them on the 8-bit one.
        """
        arguments = {"gamma": gamma, "Y0": Y0, "exact": exact, "depth": 8 if depth is None else depth, "gamut": gamut,
                     "mapping": mapping}
        return cls._from_RGB_converter(research_models.HCL_to_RGB, HCL, arguments, space, depth, options, alpha, settings)

    @classmethod
    def from_IHLS(cls, *IHLS, gamut = Gamut.CLIP, mapping = GamutMapping.BINARY_SEARCH, space = ColorSpace.SRGB,
                  depth: int | None = None, options: dict | None = None, alpha: float = 1.0,
                  settings: dict | None = None) -> "Color":
        """### Returns an RGB color from IHLS values, as `research_models.IHLS_to_RGB` reads them, with its arguments"""
        return cls._from_RGB_converter(research_models.IHLS_to_RGB, IHLS, {"gamut": gamut, "mapping": mapping}, space,
                                       depth, options, alpha, settings)

    @classmethod
    def from_CMYK(cls, *CMYK, profile: str | PathLike | bytes = DEFAULT_CMYK_PROFILE,
                  intent = ICCRenderingIntent.RELATIVE_COLORIMETRIC, black_point_compensation: bool = True,
                  gamut = Gamut.CLIP, mapping = GamutMapping.BINARY_SEARCH, space = ColorSpace.SRGB,
                  depth: int | None = None, options: dict | None = None, alpha: float = 1.0,
                  settings: dict | None = None) -> "Color":
        """### Returns an RGB color from the C, M, Y, K values of a press, as `cmyk.CMYK_to_RGB` reads them, with its \
            arguments

        `gamut` says what happens to printed colors outside the color space of `space`: sRGB can't show pure cyan ink, \
            for example.
        """
        arguments = {"profile": profile, "color_space": space, "intent": intent,
                     "black_point_compensation": black_point_compensation, "gamut": gamut, "mapping": mapping,
                     "depth": depth, "options": options}
        return cls._from_RGB_converter(cmyk.CMYK_to_RGB, CMYK, arguments, space, depth, options, alpha, settings)

    @classmethod
    def from_CMYK_approx(cls, *CMYK, formula = CMYKFormula.MULTIPLICATIVE, space = ColorSpace.SRGB,
                         depth: int | None = None, options: dict | None = None, alpha: float = 1.0,
                         settings: dict | None = None) -> "Color":
        """### Returns an RGB color from C, M, Y, K values, as `cmyk.CMYK_to_RGB_approx` reads them, with its \
            arguments"""
        return cls._from_RGB_converter(cmyk.CMYK_to_RGB_approx, CMYK, {"formula": formula}, space, depth, options,
                                       alpha, settings)

    @classmethod
    def from_YCbCr(cls, *YCbCr, standard = YCbCrStandard.BT_601, legal: bool = True, gamut = Gamut.CLIP,
                   mapping = GamutMapping.BINARY_SEARCH, space = ColorSpace.SRGB, depth: int | None = None,
                   options: dict | None = None, alpha: float = 1.0, settings: dict | None = None) -> "Color":
        """### Returns an RGB color from Y'CbCr values, as `video.YCbCr_to_RGB` reads them, with its \
            arguments

        `depth` is the bit depth of the Y'CbCr codes too: None reads them as 8-bit.
        """
        arguments = {"standard": standard, "depth": 8 if depth is None else depth, "legal": legal, "gamut": gamut,
                     "mapping": mapping}
        return cls._from_RGB_converter(video.YCbCr_to_RGB, YCbCr, arguments, space, depth, options, alpha, settings)

    @classmethod
    def from_DCDM(cls, *encoded, depth: int = 12, white: Illuminant | Triplet = Illuminant.D65,
                  alpha: float = 1.0, settings: dict | None = None) -> "Color":
        """### Returns an XYZ color from the DCDM X'Y'Z' values of digital cinema, as `video.DCDM_to_XYZ` \
            reads them, with its arguments

        DCDM stores XYZ with no white of its own: `white` is the white the XYZ color has, as in `Color`. \
            Y is 1 at the 48 cd/m^2 white of cinema.
        """
        with library_settings(**(settings or {})):
            XYZ = video.DCDM_to_XYZ(*encoded, depth=depth, output=ScaleOut.NORMALIZED)
        return cls(XYZ, space=IndependentSpace.XYZ, white=white, alpha=alpha, settings=settings)

    def __setstate__(self, state: tuple) -> None:
        """Restores the stored values of a copied or unpickled color. Python would set them with `__setattr__`, which \
            a color blocks."""
        _, slots = state
        for name, value in slots.items():
            object.__setattr__(self, name, value)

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
            parts += [f"white={self.white}", f"observer={self.observer}"]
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
        return (self._space, self._values, self._white, self._observer, self._depth,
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
    def white(self) -> Illuminant | TupleTriplet:
        """The white of the values: the color space's own for an RGB color"""
        return self._white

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

    def _make_color(
        self,
        values: Triplet,
        space: ColorSpace | IndependentSpace,
        white: Illuminant | TupleTriplet,
        observer: Observer,
        depth: int | None = None,
        options: dict | None = None,
        alpha: float | None = None) -> "Color":
        """Returns a new color with this color's settings, and its alpha if none is given. Nothing is checked, so \
            it's only for values the library calculated, with arguments that are already checked."""
        color = object.__new__(Color)
        for name, value in (("_space", space), ("_values", tuple(float(i) for i in values)),
                            ("_white", white), ("_observer", observer), ("_depth", depth),
                            ("_options", dict(options or {})), ("_alpha", self._alpha if alpha is None else alpha),
                            ("_settings", self._settings)):
            object.__setattr__(color, name, value)
        return color

    def _copy(self, **changes) -> "Color":
        """Returns a new color with the stored arguments, some of them changed, and checks them all"""
        arguments = {"space": self._space, "alpha": self._alpha, "settings": self._settings}
        if isinstance(self._space, ColorSpace):
            arguments.update(depth=self._depth, options=self._options)
        else:
            arguments.update(white=self._white, observer=self._observer)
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

    def _get_values(
        self,
        space: ColorSpace | IndependentSpace,
        white: Illuminant | Triplet | None,
        observer: Observer,
        adaptation: Adaptation,
        gamut = Gamut.CLIP,
        mapping = GamutMapping.BINARY_SEARCH,
        depth: int | None = None,
        options: dict | None = None) -> Triplet:
        """Returns the color's values in another color space, as `convert` does, on the scales a color stores. \
            `white` is None for an RGB color space. The arguments are already checked."""
        arguments = {
            "source": self._space, "target": space, "depth": self._depth,
            "target_depth": self._depth if depth is None else depth,
            # The white of an RGB color is its color space's
            "source_white": None if isinstance(self._space, ColorSpace) else self._white,
            "target_white": white, "observer": observer, "adaptation": adaptation, "gamut": gamut,
            "mapping": mapping, "source_options": self._options, "target_options": options or {}}

        if library_settings.allow_imaginary_colors:
            # The color's own values were checked when it was made
            values = convert_kernels.convert_space(
                self._values, **arguments, matrix_source=library_settings.matrix_source)
            if isinstance(space, ColorSpace):
                values = outputs.apply_gamut(values, gamut, RGBOut.NORMALIZED)
            return values

        # The setting refuses imaginary colors. convert checks the color's own values for them, since the setting can
        # be newer than the color, and the XYZ values on the way. The new values are checked here.
        if isinstance(space, ColorSpace):
            return convert(self._values, **arguments, big_float=False, output=RGBOut.NORMALIZED)
        # L*a*b* and the other spaces with a lightness have only one scale
        output = ScaleOut.NORMALIZED if space in (IndependentSpace.XYZ, IndependentSpace.YXY) else None
        values = convert(self._values, **arguments, big_float=False, output=output)
        return inputs.check_independent(values, space, big_float=False)

    @_apply_own_settings
    def convert_to(
        self,
        space: ColorSpace | IndependentSpace,
        *,
        white: Illuminant | Triplet | None = None,
        observer: Observer | None = None,
        adaptation = Adaptation.BRADFORD,
        gamut = Gamut.CLIP,
        mapping = GamutMapping.BINARY_SEARCH,
        depth: int | None = None,
        options: dict | None = None) -> "Color":
        """### Returns the color in another color space, converted with `convert`

        #### An RGB color goes to another RGB color space as in `colorimetry.RGB_to_RGB`, a space and its polar form \
            convert into each other directly, and everything else goes through XYZ.

        ### Args:
            `space` (ColorSpace | IndependentSpace): The color space of the new color
            `white` (Illuminant | Triplet | None, optional): Only for an `IndependentSpace` other than Oklab and \
                OkLCh: the white of the new color, see `Illuminant`. None keeps this color's white \
                (its color space's for an RGB color), so nothing is adapted. Defaults to None.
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
            if white is not None or observer is not None:
                raise TypeError("An RGB color space has its own white and the 2° observer: leave them out!")
            # Only an RGB color has a depth to keep
            depth = self._depth if depth is None else inputs.check_depth(depth)
            transfer_options = options if depth is None else {**(options or {}), "depth": depth}
            if transfer_options:
                checks.check_options(CS[space].transfer_kernel, transfer_options)
            values = self._get_values(space, None, self._observer, adaptation, gamut, mapping, depth, options)
            return self._make_color(values, space, CS[space].illuminant, Observer.DEG_2, depth, options)

        if not isinstance(space, IndependentSpace):
            raise TypeError(f"space must be a ColorSpace or an IndependentSpace member, got {space!r}!")
        if depth is not None or options:
            raise TypeError("depth and options are only for RGB color spaces!")
        observer = self._observer if observer is None else observer
        if space in convert_kernels.OKLAB_SPACES:
            if white is not None and white is not Illuminant.CSS_D65:
                raise ValueError(f"{space.value} always has the CSS_D65 white, got {white}!")
            if observer is not Observer.DEG_2:
                raise ValueError(f"{space.value} is defined for the 2° observer only!")
            white = Illuminant.CSS_D65
        else:
            white = self._white if white is None else white
        white, observer, *_ = colorimetry_kernels.check_colorimetry(white=white, observer=observer)

        if (space is self._space and white == self._white and observer is self._observer):
            return self
        if observer is not self._observer and not isinstance(self._space, ColorSpace):
            raise ValueError(
                f"{self._space.value} values can't change their observer. Only RGB colors can, as an estimate.")
        values = self._get_values(space, white, observer, adaptation)
        return self._make_color(values, space, white, observer)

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
            `output` (RGBOut, optional): The output format, see `RGBOut`. Values that round to a code outside \
                the range raise with `HEX`, `HEXP` and `ROUND`.
            `alpha` (bool, optional): Whether the alpha follows R, G and B, in the same form as each of them: \
                one more group of hex digits, or a 4th value. Defaults to False.

        ### Raises:
            TypeError: If the color isn't RGB, or `output` isn't an RGBOut member
            ValueError: With `HEX`, `HEXP` or `ROUND`, for a value that rounds to a code outside the range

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
        """### Returns an RGB color as a hex string, as `get_RGB` does with the `HEX` and `HEXP` outputs

        ### Args:
            `depth` (int | None, optional): The bit depth of the output. None uses the color's, or 8. \
                Defaults to None.
            `pound` (bool, optional): Whether the string starts with a pound sign. Defaults to True.
            `alpha` (bool, optional): Whether the alpha's hex digits follow R, G and B ("#ff804080"). \
                Defaults to False.

        ### Raises:
            TypeError: If the color isn't RGB
            ValueError: For a value that rounds to a code outside the range

        ### Returns:
            str: The hex string, "#c0ffee" or "c0ffee"

        ### References:
            - CSS Color 4, 5.2, the alpha in hex: https://www.w3.org/TR/css-color-4/#hex-notation
        """
        self._check_RGB("get_hex")
        return self.get_RGB(depth=depth, output=RGBOut.HEXP if pound else RGBOut.HEX, alpha=alpha)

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
    def get_HCL(self, gamma: int | float = 3, Y0: int | float = 100, output = HueOut.ROUND) -> TupleTriplet:
        """### Returns an RGB color's HCL values, as `research_models.RGB_to_HCL` does, with its arguments

        C and L are on the scale of the color's bit depth, or of 8 bits if it has none.
        """
        self._check_RGB("get_HCL")
        return research_models.RGB_to_HCL(self._values, gamma=gamma, Y0=Y0, depth=self._code_depth(), output=output)

    @_apply_own_settings
    def get_IHLS(self, output = HueOut.ROUND) -> HueTriplet:
        """### Returns an RGB color's IHLS values, as `research_models.RGB_to_IHLS` does"""
        self._check_RGB("get_IHLS")
        return research_models.RGB_to_IHLS(self._values, output=output)

    @_apply_own_settings
    def get_CMYK(
        self,
        profile: str | PathLike | bytes = DEFAULT_CMYK_PROFILE,
        intent = ICCRenderingIntent.RELATIVE_COLORIMETRIC,
        black_point_compensation: bool = True,
        output = ScaleOut.ROUND) -> tuple:
        """### Returns the C, M, Y, K values that print a color, as `cmyk.RGB_to_CMYK` does, with its arguments

        It takes any color, also one outside the gamut or in an `IndependentSpace`, but only with the 2° observer.
        """
        return convert(
            self._values, source=self._space, target=ColorModel.CMYK, depth=self._depth,
            source_white=self._white if isinstance(self._space, IndependentSpace) else None, observer=self._observer,
            intent=intent, black_point_compensation=black_point_compensation, big_float=False,
            source_options=self._options, target_options={"profile": profile}, output=output)

    @_apply_own_settings
    def get_CMYK_approx(self, formula = CMYKFormula.MULTIPLICATIVE, output = ScaleOut.ROUND) -> tuple:
        """### Returns an RGB color's C, M, Y, K values, as `cmyk.RGB_to_CMYK_approx` does, with its arguments"""
        self._check_RGB("get_CMYK_approx")
        return cmyk.RGB_to_CMYK_approx(self._values, formula=formula, output=output)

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
        return self._make_RGB(rgb.RGB_to_WebSafe(self._values, output=RGBOut.NORMALIZED))

    #* The functions of measure, adjust, schemes and mixing, for RGB colors. They read the values as sRGB, as the
    #* functions do, and the colors they return keep this color's alpha unless the function mixes alphas.
    def _make_RGB(self, values: TupleTriplet, alpha: float | None = None) -> "Color":
        """Returns a color in this color's RGB color space, with its bit depth, options and settings, and its alpha \
            if none is given. The values are those the library calculated, so they aren't checked again."""
        return self._make_color(
            values, self._space, self._white, self._observer, self._depth, self._options, alpha)

    def _get_other_color(self, color) -> "Color":
        """Returns another color as a Color: a hex string or values are read in this color's color space, with \
            its white, observer, bit depth and transfer function options"""
        if isinstance(color, Color):
            return color
        if isinstance(color, (str, tuple, list, ndarray)):
            return self._copy(values=color, alpha=None)
        raise TypeError(f"A color must be a Color, a hex string or a tuple/list/array of values, got {type(color).__name__}!")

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
    def make_spaced_monochrome_scheme(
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
            `schemes.make_spaced_monochrome_scheme` does, with its arguments"""
        self._check_RGB("make_spaced_monochrome_scheme")
        colors = schemes.make_spaced_monochrome_scheme(
            self._values, new_colors=new_colors, step=step, growth=growth, step_variation=step_variation,
            saturation_variation=saturation_variation, seed=seed, lightness_range=lightness_range,
            keep_chroma=keep_chroma, output=RGBOut.NORMALIZED)
        return [self._make_RGB(RGB) for RGB in colors]

    @_apply_own_settings
    def make_analogous_scheme(
        self,
        output_colors: int = 3,
        seed: int | None = None,
        lightness_range: tuple = (0.05, 1.0),
        saturation_range: tuple = (0.05, 1.0),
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
    def interpolate_color(
        self, other, factor: float = 0.5, space = MixSpace.SRGB, hue_method = HueInterpolation.SHORTER,
        gamut = Gamut.CLIP, mapping = GamutMapping.BINARY_SEARCH) -> "Color":
        """### Mixes an RGB color with another color, as `mixing.interpolate_color` does, with its arguments

        ### References:
            - CSS Color 4, 13.5, mixing alphas: https://www.w3.org/TR/css-color-4/#interpolation-alpha
        """
        self._check_RGB("interpolate_color")
        other = self._read_color(other)
        RGB = mixing.interpolate_color(self._values, other.values, factor=factor, space=space, hue_method=hue_method,
                                       gamut=gamut, mapping=mapping, output=RGBOut.NORMALIZED)
        return self._make_RGB(RGB, alpha=self._alpha + factor * (other.alpha - self._alpha))

    @_apply_own_settings
    def get_gradient(
        self, *colors, steps: int = 4, space = MixSpace.SRGB, hue_method = HueInterpolation.SHORTER,
        gamut = Gamut.CLIP, mapping = GamutMapping.BINARY_SEARCH) -> list:
        """### Returns a gradient from an RGB color through the other colors, as `mixing.get_gradient` does, \
            with its arguments

        The list starts with this color and has the other colors in this color's RGB color space.
        """
        self._check_RGB("get_gradient")
        stops = [self, *(self._read_color(color) for color in colors)]
        gradient = mixing.get_gradient(*(stop.values for stop in stops), steps=steps, space=space, hue_method=hue_method,
                                       gamut=gamut, mapping=mapping, output=RGBOut.NORMALIZED)
        parts = steps + 1  # The new colors split the way between each pair into steps + 1 parts
        result = []
        for index, RGB in enumerate(gradient):
            pair, step = divmod(index, parts)
            if step == 0:
                result.append(self._make_RGB(stops[pair].values, alpha=stops[pair].alpha))
            else:
                start, end = stops[pair].alpha, stops[pair + 1].alpha
                result.append(self._make_RGB(RGB, alpha=start + (end - start) * step / parts))
        return result

    @_apply_own_settings
    def get_mean_color(
        self, *colors, space = MixSpace.SRGB, gamut = Gamut.CLIP, mapping = GamutMapping.BINARY_SEARCH) -> "Color":
        """### Returns the mean color of an RGB color and the other colors, as `mixing.get_mean_color` does, \
            with its arguments"""
        self._check_RGB("get_mean_color")
        all_colors = [self, *(self._read_color(color) for color in colors)]
        RGB = mixing.get_mean_color(*(color.values for color in all_colors), space=space, gamut=gamut, mapping=mapping,
                                    output=RGBOut.NORMALIZED)
        return self._make_RGB(RGB, alpha=sum(color.alpha for color in all_colors) / len(all_colors))

    @_apply_own_settings
    def composite_colors(self, backdrop) -> "Color":
        """### Places an RGB color over the backdrop color (alpha compositing), as `mixing.composite_colors` \
            does"""
        self._check_RGB("composite_colors")
        backdrop = self._read_color(backdrop)
        *RGB, alpha = mixing.composite_colors((*self._values, self._alpha), (*backdrop.values, backdrop.alpha),
                                              output=RGBOut.NORMALIZED)
        return self._make_RGB(tuple(RGB), alpha=alpha)

    @_apply_own_settings
    def interpolate_color_with_alpha(self, other, factor: float = 0.5) -> "Color":
        """### Mixes an RGB color with another color, each with its alpha, as \
            `mixing.interpolate_color_with_alpha` does, with its arguments"""
        self._check_RGB("interpolate_color_with_alpha")
        other = self._read_color(other)
        *RGB, alpha = mixing.interpolate_color_with_alpha((*self._values, self._alpha), (*other.values, other.alpha),
                                                          factor=factor, output=RGBOut.NORMALIZED)
        return self._make_RGB(tuple(RGB), alpha=alpha)

    @_apply_own_settings
    def map_into_gamut(self, adaptation = Adaptation.BRADFORD, mapping = GamutMapping.BINARY_SEARCH) -> "Color":
        """### Maps an RGB color with values outside 0-1 into its color space's gamut, as \
            `colorimetry.map_into_gamut` does, with its arguments"""
        self._check_RGB("map_into_gamut")
        RGB = colorimetry.map_into_gamut(self._values, depth=self._depth, adaptation=adaptation,
                                         color_space=self._space, mapping=mapping, output=RGBOut.NORMALIZED,
                                         options=self._options)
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
        # The XYZ white has to give the values that convert_to gives. For an RGB color that takes one that is no
        # color space's own (Oklab's): at its own, a color space has its xy white, a little off the illuminant's.
        white = Illuminant.CSS_D65 if isinstance(self._space, ColorSpace) else self._white
        _, _, _, adaptation, _ = colorimetry_kernels.check_colorimetry(adaptation=adaptation)
        XYZ = self._get_values(IndependentSpace.XYZ, white, self._observer, adaptation)
        return colorimetry.is_in_gamut(XYZ, big_float=False, white=white, observer=self._observer,
                                       adaptation=adaptation, color_space=color_space, options=options)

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
                                          options=options)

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
        XYZ = self._get_values(IndependentSpace.XYZ, self._white, self._observer, Adaptation.BRADFORD)
        return video.XYZ_to_DCDM(XYZ, big_float=False, depth=depth, output=output)

    @_apply_own_settings
    def simulate_print(
        self,
        profile: str | PathLike | bytes = DEFAULT_CMYK_PROFILE,
        intent = ICCRenderingIntent.RELATIVE_COLORIMETRIC,
        black_point_compensation: bool = True,
        simulate_paper_color: bool = False,
        simulate_black_ink: bool = True,
        gamut = Gamut.CLIP,
        mapping = GamutMapping.BINARY_SEARCH) -> "Color":
        """### Returns what the color looks like when it's printed, as `colorimetry.simulate_print` does, with its \
            arguments

        `color.get_DeltaE2000(color.simulate_print())` tells how far the print is from the color itself.

        The result is in this color's own color space. `gamut` and `mapping` are only for an RGB color: they say what \
            happens to printed colors outside its color space.

        ### Raises:
            ValueError: For the 10° observer (ICC profiles are for the 2° observer), or as \
                `colorimetry.simulate_print` does
        """
        if isinstance(self._space, ColorSpace):
            return self._make_RGB(colorimetry.simulate_print(
                self._values, profile=profile, color_space=self._space, intent=intent,
                black_point_compensation=black_point_compensation, simulate_paper_color=simulate_paper_color,
                simulate_black_ink=simulate_black_ink, gamut=gamut, mapping=mapping, depth=self._depth,
                output=RGBOut.NORMALIZED, options=self._options))

        if self._observer is not Observer.DEG_2:
            raise ValueError("ICC profiles are for the 2° observer!")
        profile = icc_profiles.check_ICC_profile(profile)
        if not isinstance(intent, ICCRenderingIntent):
            raise TypeError("intent must be an ICCRenderingIntent member!")
        if not library_settings.allow_imaginary_colors:
            self.convert_to(IndependentSpace.XYZ)   # Raises an error for an imaginary color
        # Profiles connect in the ICC D50 white
        lab = self.convert_to(IndependentSpace.LAB, white=Illuminant.ICC_D50)
        values = conversion_kernels.simulate_print(
            lab.values, IndependentSpace.LAB, profile, intent, black_point_compensation, simulate_paper_color,
            simulate_black_ink, library_settings.matrix_source)
        lab = self._make_color(values, IndependentSpace.LAB, lab.white, Observer.DEG_2)
        return lab.convert_to(self._space, white=self._white)

    @_apply_own_settings
    def is_printable(
        self, profile: str | PathLike | bytes = DEFAULT_CMYK_PROFILE, tolerance: int | float = 2) -> bool:
        """### Checks whether a press can print the color, as `colorimetry.is_printable` does, with its arguments

        It takes any color, also one outside the gamut or in an `IndependentSpace`.

        ### Raises:
            ValueError: For the 10° observer (ICC profiles are for the 2° observer), or as `colorimetry.is_printable` does
        """
        if isinstance(self._space, ColorSpace):
            return colorimetry.is_printable(
                self._values, profile=profile, tolerance=tolerance, color_space=self._space, depth=self._depth,
                options=self._options)

        if self._observer is not Observer.DEG_2:
            raise ValueError("ICC profiles are for the 2° observer!")
        profile = icc_profiles.check_ICC_profile(profile)
        tolerance, = inputs.check_numbers((tolerance,), 1, "tolerance")
        inputs.check_limits((tolerance,), ((0, inf),), ("tolerance",))
        if not library_settings.allow_imaginary_colors:
            self.convert_to(IndependentSpace.XYZ)   # Raises an error for an imaginary color
        # Profiles connect in the ICC D50 white
        lab = self.convert_to(IndependentSpace.LAB, white=Illuminant.ICC_D50)
        return conversion_kernels.is_printable(
            lab.values, IndependentSpace.LAB, profile, tolerance, library_settings.matrix_source)

    def _get_Lab_pair(self, color) -> tuple[Triplet, Triplet]:
        """Returns the L*a*b* values of this color and of another one, both with this color's white and observer"""
        color = self._get_other_color(color)
        lab1 = self.convert_to(IndependentSpace.LAB)
        lab2 = color.convert_to(IndependentSpace.LAB, white=lab1.white, observer=lab1.observer)
        return lab1.values, lab2.values

    #* The color differences take the other color as a Color, or as a hex string or values in this color's color
    #* space, with its white, observer, bit depth and transfer function options
    @_apply_own_settings
    def get_DeltaE2000(self, other, kL: int | float = 1, kC: int | float = 1, kH: int | float = 1) -> float:
        """### Returns the CIEDE2000 difference of two colors, as `colorimetry.get_DeltaE2000` does, with its \
            arguments

        Both colors are taken to L*a*b* with this color's white and observer (each with its own settings).
        """
        return colorimetry.get_DeltaE2000(*self._get_Lab_pair(other), kL=kL, kC=kC, kH=kH)

    @_apply_own_settings
    def get_DeltaE1994(self, sample, kL: int | float = 1, kC: int | float = 1, kH: int | float = 1) -> float:
        """### Returns the CIE 1994 difference of another color, the sample, from this one, the reference, as \
            `colorimetry.get_DeltaE1994` does, with its arguments

        Both colors are taken to L*a*b* with this color's white and observer (each with its own settings).
        """
        return colorimetry.get_DeltaE1994(*self._get_Lab_pair(sample), kL=kL, kC=kC, kH=kH)

    @_apply_own_settings
    def get_DeltaE_CMC(self, sample, weights = CMCWeights.ACCEPTABILITY) -> float:
        """### Returns the CMC(l:c) difference of another color, the sample, from this one, the reference, as \
            `colorimetry.get_DeltaE_CMC` does, with its arguments

        Both colors are taken to L*a*b* with this color's white and observer (each with its own settings).
        """
        return colorimetry.get_DeltaE_CMC(*self._get_Lab_pair(sample), weights=weights)

    @_apply_own_settings
    def get_DeltaE1976(self, other) -> float:
        """### Returns the CIE 1976 difference of two colors, their distance in L*a*b*, as \
            `colorimetry.get_DeltaE1976` does

        Both colors are taken to L*a*b* with this color's white and observer (each with its own settings).
        """
        return colorimetry.get_DeltaE1976(*self._get_Lab_pair(other))

    @_apply_own_settings
    def get_DeltaE_OK(self, other) -> float:
        """### Returns the deltaEOK difference of two colors, as `colorimetry.get_DeltaE_OK` does

        Both colors are taken to Oklab (each with its own settings).
        """
        other = self._get_other_color(other)
        oklab1 = self.convert_to(IndependentSpace.OKLAB)
        oklab2 = other.convert_to(IndependentSpace.OKLAB)
        return colorimetry.get_DeltaE_OK(oklab1.values, oklab2.values)
