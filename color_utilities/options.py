"""The options of the functions: the enums whose members the functions take

They're in groups, from the most general ones to the ones for special conversions."""

from enum import Enum

__all__ = [
    "ColorModel", "ColorSpace", "IndependentSpace", "RGBOut", "HueOut", "ScaleOut", "LStarOut",
    "BrightnessMethod", "BrightnessChange", "MixSpace", "HueInterpolation", "CMCWeights", "EdgeMode",
    "LUTInterpolation", "Gamut", "GamutMapping", "Negatives", "CMYKFormula", "ICCRenderingIntent",
    "YCbCrStandard", "Illuminant", "Observer", "Adaptation", "MatrixSource"]


# The spaces and models that describe a color


class ColorModel(Enum):
    """### Color models: ways to describe the colors of an RGB color space with other values

    `convert` takes all of them except `RGB`, which needs a color space, so it takes a `ColorSpace` member instead. \
        The functions that work in a model (`saturate`, the color schemes, ...) take the first five.

    * `RGB`  : red, green and blue
    * `HSL`  : hue, saturation and lightness
    * `HSV`  : hue, saturation and value
    * `HSP`  : hue, saturation and perceived brightness
    * `HSI`  : hue, saturation and intensity
    * `HLS`  : hue, lightness and saturation, the values of HSL in another order
    * `IHLS` : hue, luminance and saturation, by Hanbury and Serra
    * `HCL`  : hue, chroma and luminance, by Sarifuddin and Missaoui. It isn't CIE LCh.
    * `CMYK` : cyan, magenta, yellow and key (black), the inks of a real press, which an ICC profile describes: \
        by default, one for European offset printing on coated paper. Unlike the others, it doesn't describe an RGB \
        color space.
    * `CMYK_APPROX`: cyan, magenta, yellow and key (black) from a formula, without color management. It only \
        approximates the inks of a real press.
    * `YCBCR`: Y'CbCr, luma and two color differences

    ### References:
        - Wikipedia, HSL and HSV (HSL, HSV and HSI): https://en.wikipedia.org/wiki/HSL_and_HSV
        - HSP: http://alienryderflex.com/hsp.html
        - The references of the functions that convert to and from each model
    """
    RGB = 0
    HSL = 1
    HSV = 2
    HSP = 3
    HSI = 4
    HLS = 5
    IHLS = 6
    HCL = 7
    CMYK = 8
    CMYK_APPROX = 9
    YCBCR = 10


class ColorSpace(Enum):
    """### RGB color spaces. Their primaries, white points, matrices and transfer functions are in \
        `COLOR_SPACES`, keyed by these members.

    Aliases are other names of the same color space: `ColorSpace.BT_709 is ColorSpace.REC_709`.

    `REC_2100` uses the PQ transfer function, whose linear 1.0 is 10000 cd/m^2, so a 100 cd/m^2 white \
        gives Y = 0.01 (Y = 1 in the 0-100 range).

    `SCRGB` is the 16-bit encoding of scRGB (IEC 61966-2-2): sRGB's primaries and white, with the codes \
        0-65535 holding linear values from -0.5 to 7.4999. Pass `depth=16` for its codes. `Gamut.CLIP` clips \
        to that range. The float scRGB of Windows is `SRGB_LINEAR` with `Gamut.KEEP`, which has no range limit.

    Transfer function options: the functions that take a `color_space` pass their `options`, a \
        dictionary such as {"EI": 1600}, to its transfer function, in the `transfer_functions` package. \
        These color spaces have options (the transfer function in parentheses):

    * ARRI_WIDE_GAMUT_3 (`ARRI_LogC3`): `EI`, the exposure index, 160 to 1600 (default 800); \
        `firmware`, 2 or 3 (default 3); `linear`, True for the linear scene exposure factor (the \
        default) or False for the normalized sensor signal
    * F_GAMUT (`FLog`), N_GAMUT (`NLog`), S_GAMUT (`SLog2`), S_GAMUT3, S_GAMUT3_CINE, \
        VENICE_S_GAMUT3, VENICE_S_GAMUT3_CINE (`SLog3`) and V_GAMUT (`VLog`): `reflection`, \
        whether the light to the camera is reflected (default True); `norm_range`, whether the \
        values are normalized code values (default True)
    * DRAGONCOLOR, DRAGONCOLOR2 and REDCOLOR to REDCOLOR4 (`REDlogFilm`): `black_offset` \
        (default ~0.0108)
    * REDWIDEGAMUTRGB (`Log3G10`): `method`, the Log3G10 version, 1, 2 or 3 (default 3)
    * FILMLIGHT_E_GAMUT (`FilmLight_TLog`): `w`, the x value for y = 1 (default 128); `g`, the \
        gradient at x = 0 (default 16); `o`, the y value for x = 0 (default 0.075)
    * RIMM (`RIMM`): `exposure`, the maximum exposure level (default 2)
    * ERIMM (`ERIMM`): `exp_min` and `exp_max`, the minimum and maximum exposure (defaults 0.001 \
        and 316.2)
    * SRGB and DISPLAY_P3 (`sRGB`): `pure_gamma`, True to use a pure 2.2 power instead of the \
        piecewise sRGB curve (default False)
    * REC_601_525, REC_709 (`Rec709`) and REC_2020 (`Rec2020`): `bt1886`, True to use the \
        reference display EOTF of ITU-R BT.1886 instead of the camera OETF (default False); `LW` \
        and `LB`, its white and black luminance (defaults 1 and 0, a pure 2.4 power)
    * The color spaces with a power curve (`sRGB`, `Rec709`, `Rec2020`, `PQ`, `ROMM`, `ECI`, \
        `SMPTE_240M` and `gamma_function`): `negatives`, what values below 0 encode and decode to, \
        a `Negatives` member (default MIRROR). It matters only with `Gamut.KEEP`.
    The converters set the transfer function's `depth` from their own `depth` argument.

    ### References:
        - IEC 61966-2-2:2003 (scRGB), 4.2 and 4.3, read in the free preview: \
            https://cdn.standards.iteh.ai/samples/35876/24e0310d04e54233abf5d067e49a8eb7/IEC-61966-2-2-2003.pdf
        - ITU-R BT.1886: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1886-0-201103-I!!PDF-E.pdf
        - The references of each transfer function, in the `transfer_functions` package
    """
    ACES2065_1                = "ACES2065-1"
    ACES                      = "ACES2065-1" # Alias
    ACESCC                    = "ACEScc"
    ACESCCT                   = "ACEScct"
    ACESCG                    = "ACEScg"
    ACESPROXY                 = "ACESproxy"
    ARRI_WIDE_GAMUT_3         = "ARRI WIDE GAMUT 3"
    ALEXA_WIDE_GAMUT          = "ARRI WIDE GAMUT 3" # Alias
    ARRI_WIDE_GAMUT_4         = "ARRI WIDE GAMUT 4"
    ADOBE_RGB                 = "ADOBE RGB"
    ADOBE_WIDE_GAMUT_RGB      = "ADOBE WIDE GAMUT RGB"
    APPLE_RGB                 = "APPLE RGB"
    BEST_RGB                  = "BEST RGB"
    BETA_RGB                  = "BETA RGB"
    BLACKMAGIC_WIDE_GAMUT     = "BLACKMAGIC WIDE GAMUT"
    BRUCE_RGB                 = "BRUCE RGB"
    CIE_RGB                   = "CIE RGB"
    CINEMA_GAMUT              = "CINEMA GAMUT"
    COLORMATCH_RGB            = "COLORMATCH RGB"
    DAVINCI_WIDE_GAMUT        = "DAVINCI WIDE GAMUT"
    DCI_P3                    = "DCI-P3"
    DCI_P3_P                  = "DCI-P3-P"
    DJI_D_GAMUT               = "DJI D-GAMUT"
    DISPLAY_P3                = "DISPLAY P3"
    DON_RGB                   = "DON RGB"
    DON_RGB_4                 = "DON RGB" # Alias
    DRAGONCOLOR               = "DRAGONCOLOR"
    DRAGONCOLOR2              = "DRAGONCOLOR2"
    EBU_TECH_3213_E           = "EBU TECH. 3213-E"
    ECI_RGB                   = "ECI RGB"
    ECI_RGB_V2                = "ECI RGB" # Alias
    EKTA_SPACE_PS_5           = "EKTA SPACE PS 5"
    ERIMM                     = "ERIMM"
    F_GAMUT                   = "F-GAMUT"
    FILMLIGHT_E_GAMUT         = "FILMLIGHT E-GAMUT"
    ITU_T_H273_22_UNSPECIFIED = "ITU-T H.273 - 22 Unspecified"
    ITU_T_H273_GENERIC_FILM   = "ITU-T H.273 - GENERIC FILM"
    MAC                       = "M.A.C"
    BO_650_2                  = "M.A.C" # Alias
    MAX_RGB                   = "MAX RGB"
    N_GAMUT                   = "N-GAMUT"
    NTSC_1953                 = "NTSC (1953)"
    BT_470_525                = "NTSC (1953)" # Alias
    NTSC_1987                 = "NTSC (1987)"
    SMPTE_C                   = "NTSC (1987)" # Alias
    MUSE                      = "NTSC (1987)" # Alias
    HI_VISION                 = "NTSC (1987)" # Alias
    BO_786                    = "NTSC (1987)" # Alias
    P3_D65                    = "P3-D65"
    PAL                       = "PAL"
    SECAM                     = "PAL" # Alias
    BT_470_625                = "PAL" # Alias
    REC_601_625               = "PAL" # Alias
    BT_601_625                = "PAL" # Alias
    PROPHOTO                  = "PROPHOTO"
    ROMM_RGB                  = "PROPHOTO" # Alias
    PROTUNE_NATIVE            = "PROTUNE NATIVE"
    REC_601_525               = "REC. 601 - 525"
    BT_601_525                = "REC. 601 - 525" # Alias
    REC_709                   = "REC. 709"
    BT_709                    = "REC. 709" # Alias
    REC_2020                  = "REC. 2020"
    BT_2020                   = "REC. 2020" # Alias
    REC_2100                  = "REC. 2100"
    BT_2100                   = "REC. 2100" # Alias
    REDCOLOR                  = "REDCOLOR"
    REDCOLOR2                 = "REDCOLOR2"
    REDCOLOR3                 = "REDCOLOR3"
    REDCOLOR4                 = "REDCOLOR4"
    REDWIDEGAMUTRGB           = "REDWIDEGAMUTRGB"
    RIMM                      = "RIMM"
    RUSSELL_RGB               = "RUSSELL RGB"
    S_GAMUT                   = "S-GAMUT"
    S_GAMUT3                  = "S-GAMUT3"
    S_GAMUT3_CINE             = "S-GAMUT3.CINE"
    SCRGB                     = "SCRGB"
    SHARP_RGB                 = "SHARP RGB"
    SMPTE_240M                = "SMPTE 240M"
    SRGB                      = "SRGB"
    SRGB_LINEAR               = "SRGB LINEAR"
    V_GAMUT                   = "V-GAMUT"
    VENICE_S_GAMUT3           = "VENICE S-GAMUT3"
    VENICE_S_GAMUT3_CINE      = "VENICE S-GAMUT3.CINE"
    XTREME_RGB                = "XTREME RGB"


class IndependentSpace(Enum):
    """### The color spaces that don't depend on a device, for `convert` and `color_class.Color`

    * `XYZ`  : CIE 1931 XYZ, on the 0-1 scale (Y = 1 at the white)
    * `YXY`  : Yxy, the luminance Y on the 0-1 scale and the chromaticity x, y
    * `LAB`  : CIE L*a*b* (CIELAB)
    * `LCHAB`: CIE LCh(ab), the polar form of L*a*b*
    * `LUV`  : CIE L*u*v* (CIELUV)
    * `LCHUV`: CIE LCh(uv), the polar form of L*u*v*
    * `OKLAB`: Oklab, always with the `CSS_D65` white and the 2° observer
    * `OKLCH`: OkLCh, the polar form of Oklab

    Each has a white and an observer, except Oklab and OkLCh, whose white is fixed. \
        The RGB color spaces are the `ColorSpace` members.
    """
    XYZ = "XYZ"
    YXY = "Yxy"
    LAB = "L*a*b*"
    LCHAB = "LCh(ab)"
    LUV = "L*u*v*"
    LCHUV = "LCh(uv)"
    OKLAB = "Oklab"
    OKLCH = "OkLCh"


# The form of the results


class RGBOut(Enum):
    """### Output formats of the functions that return an RGB color. The ranges are for 8 bits: \
        with another bit depth, the largest value is 2^depth - 1 instead of 255.

    * `HEX`       : a hex string, "c0ffee"
    * `HEXP`      : a hex string with a pound sign, "#c0ffee"
    * `ROUND`     : a tuple (R, G, B) of ints in range 0-255
    * `NORMALIZED`: a tuple (R, G, B) of floats in range 0.0-1.0
    * `DIRECT`    : a tuple (R, G, B) of floats in range 0.0-255.0

    `HEX`, `HEXP` and `ROUND` round the values, so don't use them for a color that will be converted further.
    The default is `ROUND`, except in the functions of `adjust`, `mixing` and `schemes`, where it's `HEX`, as their \
        colors are mostly used outside the library, and in the transfer functions, where it's `NORMALIZED`.
    """
    HEX = 0
    HEXP = 1
    ROUND = 2
    NORMALIZED = 3
    DIRECT = 4


class HueOut(Enum):
    """### Output formats of the functions that return a color of a hue model (HSL, HSV, HSI, HSP, HLS, IHLS).
    The hue (H) is in degrees, and the other two values (S and L, V, I or P) are percentages.

    * `ROUND`          : a tuple of ints: H in range 0-359, the other two in range 0-100
    * `NORMALIZED`     : a tuple of floats in range 0.0-1.0 (a hue of 0.5 is 180 degrees)
    * `HALF_NORMALIZED`: H as an int in range 0-359, and the other two as floats in range 0.0-1.0
    * `DIRECT`         : a tuple of floats: H in range 0-360 (360 excluded), the other two in range 0.0-100.0

    `ROUND` and `HALF_NORMALIZED` round the values, so don't use them for a color that will be converted further.
    The default is `ROUND`.
    """
    ROUND = 0
    NORMALIZED = 1
    HALF_NORMALIZED = 2
    DIRECT = 3


class ScaleOut(Enum):
    """### Output formats of the functions that return values on a scale, usually 0-100 (XYZ, CMYK, a brightness).
    Each function says its scale: a hue, for example, has the scale 0-360.

    * `ROUND`     : ints on the scale
    * `NORMALIZED`: floats on the scale divided by its maximum, so 0-100 becomes 0.0-1.0
    * `DIRECT`    : floats on the scale

    `ROUND` rounds the values, so don't use it for values that will be converted further.
    The default is `ROUND` for the color models CMYK and Y'CbCr, and `DIRECT` for the rest.
    """
    ROUND = 0
    NORMALIZED = 1
    DIRECT = 2


class LStarOut(Enum):
    """### Output formats of the functions that return values with the CIE lightness L*: \
        CIE L*a*b*, LCh(ab), L*u*v* and LCh(uv). L* is in range 0-100, and a*, b*, u*, v* and the \
        chroma have no fixed range, so there is no normalized form.

    * `ROUND` : a tuple of ints, for example (L*, a*, b*)
    * `DIRECT`: a tuple of floats

    `ROUND` rounds the values, so don't use it for values that will be converted further.
    The default is `DIRECT`.
    """
    ROUND = 0
    DIRECT = 1


# Brightness and mixing


class BrightnessMethod(Enum):
    """### Methods for measuring how bright a color is, used by `measure.get_color_brightness`

    * `HSV_VALUE`         : the largest of R, G and B (V in HSV)
    * `HSI_INTENSITY`     : the average of R, G and B (I in HSI)
    * `HSL_LIGHTNESS`     : the average of the smallest and the largest of R, G and B (L in HSL)
    * `HSP_BRIGHTNESS`    : perceived brightness (P in HSP), with the ITU-R BT.601 weights
    * `HSP_BRIGHTNESS_OLD`: perceived brightness with the first HSP weights (0.241, 0.691, 0.068)
    * `EUCLIDEAN_NORM`    : the length of the (R, G, B) vector, scaled so white is 1
    * `GEOMETRIC_MEAN`    : the cube root of R * G * B
    * `LUMA_BT709`        : luma with the ITU-R BT.709 weights (HDTV; sRGB has the same primaries)
    * `LUMA_SMPTE_240M`   : luma with the SMPTE 240M weights
    * `LUMA_BT2020`       : luma with the ITU-R BT.2020 weights (UHDTV, HDR)
    * `RELATIVE_LUMINANCE`: relative luminance (Y) of the decoded (linear) sRGB values
    * `CIE_LIGHTNESS`     : CIE L*, the perceived lightness of L*a*b*
    * `PDF_GRAY`          : DeviceRGB to DeviceGray in PDF and PostScript (0.3 R + 0.59 G + 0.11 B)

    ### References:
        - The references of `measure.get_color_brightness`
    """
    HSV_VALUE = 1
    HSI_INTENSITY = 2
    HSL_LIGHTNESS = 3
    HSP_BRIGHTNESS = 4
    HSP_BRIGHTNESS_OLD = 5
    EUCLIDEAN_NORM = 6
    GEOMETRIC_MEAN = 7
    LUMA_BT709 = 8
    LUMA_SMPTE_240M = 9
    LUMA_BT2020 = 10
    RELATIVE_LUMINANCE = 11
    CIE_LIGHTNESS = 12
    PDF_GRAY = 13


class BrightnessChange(Enum):
    """### Whether a function makes a color darker or brighter"""
    DARKEN = 0
    BRIGHTEN = 1


class MixSpace(Enum):
    """### Color spaces for averaging or mixing sRGB colors. Each gives different results, CSS Color 4, 13.3

    * `SRGB`       : the gamma-encoded sRGB values as they are.
    * `SRGB_LINEAR`: linear-light sRGB, which mixes colors as colored lights physically mix
    * `LAB`        : CIE L*a*b* with the CSS D50 white, as in CSS, for mixes that look evenly spaced
    * `OKLAB`      : Oklab, CSS's default interpolation space, more even than L*a*b* in hue and in the blues
    * `LCHAB`      : CIE LCh(ab), L*a*b* in polar form. The mix goes around the color wheel instead of straight \
        through the grays, so it stays colorful.
    * `OKLCH`      : OkLCh, Oklab in polar form, which does the same with more even hues

    `HueInterpolation` has the ways around the color wheel for the last two. Many of their mixes are outside the \
        sRGB gamut, and `Gamut` has the ways to bring them back.

    ### References:
        - CSS Color 4, 13.3: https://www.w3.org/TR/css-color-4/#interpolation-space
    """
    SRGB = 0
    SRGB_LINEAR = 1
    LAB = 2
    OKLAB = 3
    LCHAB = 4
    OKLCH = 5


class HueInterpolation(Enum):
    """### The ways to go from one hue to another when interpolating, CSS Color 4, 13.6

    The hues are angles on a circle, so there are two arcs between them:

    * `SHORTER`   : the shorter arc (CSS's default)
    * `LONGER`    : the longer arc
    * `INCREASING`: the arc of growing angles
    * `DECREASING`: the arc of falling angles

    For two equal hues, `LONGER` is a whole turn through all hues, and the others stay at the hue. So it is for a \
        gray and a color, since a gray has no hue and takes the one of the color.

    ### References:
        - CSS Color 4, 13.6: https://www.w3.org/TR/css-color-4/#hue-interpolation
    """
    SHORTER = 0    # If h2 - h1 > 180, h1 += 360; if h2 - h1 < -180, h2 += 360.
    LONGER = 1     # If 0 < h2 - h1 < 180, h1 += 360; if -180 < h2 - h1 <= 0, h2 += 360.
    INCREASING = 2 # If h2 < h1, h2 += 360.
    DECREASING = 3 # If h1 < h2, h1 += 360.


# Color differences


class CMCWeights(Enum):
    """### The weights of the CMC(l:c) color difference, used by `colorimetry.get_DeltaE_CMC`

    The name of the formula tells them: l is the weight of the lightness difference and c of the chroma \
        difference. A larger weight makes its difference count less.

    * `ACCEPTABILITY`  : CMC(2:1), for whether a difference is small enough to accept, as is usual for textiles
    * `PERCEPTIBILITY` : CMC(1:1), for whether a difference can be seen

    ### References:
        - CIE 015:2018, A.6: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - Bruce Lindbloom, what each one is used for: http://www.brucelindbloom.com/Eqn_DeltaE_CMC.html
    """
    ACCEPTABILITY = (2, 1)
    PERCEPTIBILITY = (1, 1)


# Images


class EdgeMode(Enum):
    """### What the blurs take for the pixels beyond the edges of an image

    The examples show the pixels beyond the edges of a row with the pixels a, b, c and d.

    * `DUPLICATE`: the nearest pixel of the image, as the CSS function blur() does: a a a | a b c d | d d d
    * `MIRROR`   : the image as in a mirror at its edge: c b a | a b c d | d c b
    * `WRAP`     : the other side of the image, for images that repeat, such as textures: b c d | a b c d | a b c

    ### References:
        - Filter Effects 1, feGaussianBlur, edgeMode: \
            https://www.w3.org/TR/filter-effects-1/#element-attrdef-fegaussianblur-edgemode
        - SciPy, gaussian_filter, where the mirror is called reflect: \
            https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html
    """
    DUPLICATE = 0
    MIRROR = 1
    WRAP = 2


class LUTInterpolation(Enum):
    """### How `apply_LUT` mixes a color from the points of a 3D LUT around it

    * `TETRAHEDRAL`: from the 4 nearest points. It's the fastest one, and grays only depend on the grays of the LUT, \
        so they don't get a tint. The specification of .cube files recommends it.
    * `TRILINEAR`  : from the 8 corners of the cube around the color, for the same results as a program that does this

    ### References:
        - Adobe, Cube LUT Specification 1.0, 8: \
            https://web.archive.org/web/2020/https://wwwimages2.adobe.com/content/dam/acom/en/products/speedgrade/cc/pdfs/cube-lut-specification-1.0.pdf
    """
    TETRAHEDRAL = 0
    TRILINEAR = 1


# Values outside the range


class Gamut(Enum):
    """### What a conversion does with a color outside the range of the target RGB space \
        (R, G or B below 0 or above 1).

    * `CLIP`: each of R, G and B is clipped to 0-1. The color stays displayable, but its hue can shift.
    * `KEEP`: the values stay as they are, so the color is exact. `NORMALIZED` and `DIRECT` outputs return \
        them; `HEX`, `HEXP` and `ROUND` raise a ValueError for a value that doesn't round to a code in \
        their range, since they can't hold it.
    * `MAP`: the chroma is lowered in OkLCh, at the same lightness and hue, until the color fits, as CSS Color \
        4's gamut mapping does, with the algorithm the `mapping` argument picks (see `GamutMapping`). Colors \
        inside the range don't change. A color at least as light as the space's white gives the white, and \
        one of Oklab lightness 0 or less gives black. `HSI_to_RGB`, `HSP_to_RGB`, `HCL_to_RGB`, \
        `IHLS_to_RGB` and `YCbCr_to_RGB` take their R, G, B as sRGB for it.

    The XYZ to RGB conversions clip in two places: linear values below 0 (-0.5 for `ColorSpace.SCRGB`) are \
        raised to it before the encoding, and the encoded values are clipped to 0-1. So linear values above 1, \
        which scene-referred spaces (LogC3, \
        S-Log3, ...) use for highlights, are clipped only where their encoding passes 1. With `KEEP`, the \
        transfer function encodes values below 0 as its `negatives` option says, see `Negatives`.

    CSS Color 4, 14.1.1 calls clipping "the simplest and least acceptable method", and keeps out-of-range \
        values in intermediate calculations.

    ### References:
        - CSS Color 4, 14.1.1: https://www.w3.org/TR/css-color-4/#gamut-mapping
        - CSS Color 4, 14.2, the gamut mapping `MAP` follows: https://www.w3.org/TR/css-color-4/#css-gamut-mapping
    """
    CLIP = 0
    KEEP = 1
    MAP = 2


class GamutMapping(Enum):
    """### The algorithms `Gamut.MAP` can use, from CSS Color 4, 14.2. All three lower the chroma \
        in OkLCh, at the same lightness and hue, until the color fits, and their results are close. \
        They differ in how they find the edge of the gamut:

    * `BINARY_SEARCH`: halves the range of chromas until clipping the color changes it by less than \
        a just noticeable difference, and returns the clipped color. The default, as in Color.js.
    * `EDGE_SEEKER`: reads the edge from a lookup table of the most colorful color of each hue. \
        The table is built once per color space (and transfer function options), on first use, and \
        kept. It can't be built for the color spaces whose primaries are far outside the real \
        colors, such as ProPhoto RGB, ACES2065-1 and most camera gamuts: they raise a ValueError.
    * `RAY_TRACE`: in linear RGB, where the gamut is a cube, finds where a line from the gray of \
        the same lightness and hue to the color leaves the cube. It corrects that point's lightness \
        and hue and repeats, four times at most.

    ### References:
        - CSS Color 4, 14.2: https://www.w3.org/TR/css-color-4/#css-gamut-mapping
        - Color.js, gamut mapping, its default method: https://colorjs.io/docs/gamut-mapping
    """
    BINARY_SEARCH = 0  # Stops at a deltaEOK of 0.02 (the JND) between the color and its clipped version
    EDGE_SEEKER = 1    # Cusps from HSL (h, 100%, 50%); above them, arcs through HSL (h, 100%, 75%)
    RAY_TRACE = 2      # The slab method of ray tracing, from the chroma 0 anchor to the color


class Negatives(Enum):
    """### How a transfer function with a power curve (sRGB, Rec. 709, gamma 2.2, PQ, ...) encodes \
        and decodes values below 0. Above 1 the curve just goes on. Such values come from colors \
        outside the gamut of the RGB space, kept with `Gamut.KEEP`.

    * `MIRROR`: f(-x) = -f(x), the curve turned around 0. sYCC, scRGB-nl and xvYCC \
        (IEC 61966-2-1 Amd. 1, 2-2, 2-4), CSS Color 4 (section 19 sample code), Apple, Android and Skia do this.
    * `LINEAR`: the curve's linear segment near 0 goes on below 0 (sRGB: 12.92 x), which is the \
        piecewise formula of the standard as written. colour-science, Little CMS and OpenColorIO \
        (by default) do this. A curve without a linear segment (gamma 2.2, PQ, HLG) mirrors instead.
    * `CLAMP`: values below 0 become 0.

    The styles agree from 0 up. For sRGB, a linear -0.1 encodes to -0.349 (MIRROR), -1.292 (LINEAR) or 0 (CLAMP).

    ### References:
        - IEC 61966-2-1:1999/AMD1:2003 (sYCC): https://webstore.iec.ch/en/publication/6168
        - IEC 61966-2-2:2003 (scRGB-nl), read in the free preview: \
            https://cdn.standards.iteh.ai/samples/35876/24e0310d04e54233abf5d067e49a8eb7/IEC-61966-2-2-2003.pdf
        - IEC 61966-2-4:2006 (xvYCC): https://webstore.iec.ch/en/publication/6173
        - CSS Color 4, 19, the sample code: https://www.w3.org/TR/css-color-4/#color-conversion-code
    """
    MIRROR = 0
    LINEAR = 1
    CLAMP = 2


# Print and video


class CMYKFormula(Enum):
    """### Formulas for converting between RGB and CMYK without an ICC profile. Both take K from the \
        largest of R, G and B, so K is the same; they differ in C, M and Y.

    * `MULTIPLICATIVE`: C, M and Y are relative to the part of the color that isn't black, so dark \
        colors keep their full hue in them.
    * `POSTSCRIPT`: C, M and Y are the ink left after black replaces the grey part (black generation \
        and undercolor removal both equal to K). PDF uses the same formulas. The black generation \
        and undercolor removal functions are device settings; returning K \
        unchanged is one of the choices both documents allow.

    ### References:
        - Adobe PostScript Language Reference, 3rd edition, 7.2.3 and 7.2.4 (the POSTSCRIPT formula): \
            https://www.adobe.com/jp/print/postscript/pdfs/PLRM.pdf
        - ISO 32000-1:2008 (PDF 1.7), 10.3.4 and 10.3.5 (the POSTSCRIPT formula): \
            https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
    """
    MULTIPLICATIVE = 0 # C = (1 - R - K) / (1 - K), back with R = (1 - C)(1 - K).
    POSTSCRIPT = 1     # C = (1 - R) - K          , back with R = 1 - min(1, C + K).


class ICCRenderingIntent(Enum):
    """### What a conversion with ICC profiles does with the colors that the target can't show

    * `PERCEPTUAL`           : moves all colors a little, so that the steps between them stay. How is up to the \
                               maker of the profile. Best for photos.
    * `RELATIVE_COLORIMETRIC`: keeps the colors that the target can show, and gives the others the nearest one. \
                               White becomes the white of the target, such as its paper. Best for single colors.
    * `SATURATION`           : keeps colors vivid rather than exact, for charts and presentations
    * `ABSOLUTE_COLORIMETRIC`: like `RELATIVE_COLORIMETRIC`, but white keeps its color too, so a print also shows \
                               the paper of the source. For proofs of another print.

    The profile decides how much the first three differ. The library's own CMYK profile has one table for them, so \
        there they give almost the same inks.

    ### References:
        - ICC.1:2022, 6.2 and 7.2.15 (the values): https://www.color.org/specification/ICC.1-2022-05.pdf
    """
    PERCEPTUAL = 0
    RELATIVE_COLORIMETRIC = 1
    SATURATION = 2
    ABSOLUTE_COLORIMETRIC = 3


class YCbCrStandard(Enum):
    """### Standards for converting between R'G'B' and Y'CbCr. They differ in their luma weights \
        (Kr, Kg, Kb), which are in `YCBCR_WEIGHTS`, keyed by these members.

    * `BT_601`    : ITU-R BT.601, standard definition TV. With full range codes at 8 bits, JPEG.
    * `BT_709`    : ITU-R BT.709, HDTV
    * `BT_2020`   : ITU-R BT.2020, UHDTV (non-constant luminance)
    * `BT_470_6`  : ITU-R BT.470-6, analogue TV. The same weights as BT.601.
    * `SMPTE_240M`: SMPTE 240M, early HDTV

    ### References:
        - ITU-R BT.601-7, 2.5.1: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf
        - ITU-T T.871, 7 (JPEG): https://www.itu.int/rec/T-REC-T.871
        - ITU-R BT.709-6, item 3.2: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf
        - ITU-R BT.2020-2, Table 4: https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf
        - ITU-R BT.470-6, Table 2, item 2.4: \
            https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.470-6-199811-S!!PDF-E.pdf
        - ITU-T H.273, Table 4, value 7 (SMPTE_240M): https://www.itu.int/rec/T-REC-H.273
    """
    BT_601 = "ITU-R BT.601"
    BT_709 = "ITU-R BT.709"
    BT_2020 = "ITU-R BT.2020"
    BT_470_6 = "ITU-R BT.470-6"
    SMPTE_240M = "SMPTE 240M"


# Whites, observers and the matrices between color spaces


class Illuminant(Enum):
    """### CIE illuminants and other reference whites. Their tristimulus values are in \
        `ILLUMINANTS`, per observer, keyed by these members.

    The functions that take a white (`white`, `xyz_white`, `source_white`, ...) take one of these \
        members, or the X, Y, Z values of any other white, such as a measured one, in a tuple, a \
        list or a numpy array. Any scale works: (95.047, 100, 108.883) and (0.95047, 1, 1.08883) \
        are the same white. The `observer` argument is then the observer the values were measured for.

    * `A`  : Incandescent/tungsten
    * `B`  : Old direct sunlight at noon (deprecated by CIE 015:2018)
    * `C`  : Old daylight
    * `D50`: Horizon daylight. The ICC profile connection space white, used for printing and by Photoshop.
    * `D55`: Mid-morning daylight
    * `D65`: Noon daylight, with a correlated color temperature of about 6504 K. sRGB, Adobe RGB.
    * `D75`: North sky daylight
    * `E`  : Equal energy
    * `FL1` : Daylight Fluorescent
    * `FL2` : Cool fluorescent
    * `FL3` : White Fluorescent
    * `FL4` : Warm White Fluorescent
    * `FL5` : Daylight Fluorescent
    * `FL6` : Lite White Fluorescent
    * `FL7` : Daylight fluorescent, D65 simulator
    * `FL8` : Sylvania F40, D50 simulator
    * `FL9` : Cool White Fluorescent
    * `FL10`: Ultralume 50, Philips TL85
    * `FL11`: Ultralume 40, Philips TL84
    * `FL12`: Ultralume 30, Philips TL83
    * `FL3_1`-`FL3_3`   : Standard halophosphate fluorescent
    * `FL3_4`-`FL3_6`   : Deluxe fluorescent
    * `FL3_7`-`FL3_11`  : Three-band fluorescent
    * `FL3_12`-`FL3_14` : Multi-band fluorescent
    * `FL3_15`          : Fluorescent D65 simulator
    * `HP1`             : Standard high pressure sodium lamp
    * `HP2`             : Color enhanced high pressure sodium lamp
    * `HP3`-`HP5`       : High pressure metal halide lamps
    * `LED_B1`-`LED_B5` : Phosphor-converted blue LEDs
    * `LED_BH1`         : Phosphor-converted blue LED mixed with a red LED (blue-hybrid)
    * `LED_RGB1`        : Red, green and blue LEDs mixed
    * `LED_V1`, `LED_V2`: Phosphor-converted violet LEDs
    * `CIE_D65`         : D65 exactly as printed by CIE 015:2018
    * `ICC_D50`         : D50 exactly as printed by ICC.1:2022 (2° only)
    * `CSS_D50`         : D50 as CSS Color 4 defines it (2° only)
    * `CSS_D65`         : D65 as CSS Color 4 defines it, from sRGB's xy (2° only). The white of Oklab.
    * `ACES`, `DCI_P3`, `BLACKMAGIC_WIDE_GAMUT`: the white points of those color spaces (2° only)

    `F1`-`F12` are aliases of `FL1`-`FL12`, their names before CIE 015:2018.

    With the 10° observer, `ICC_D50` and `CSS_D50` use the 10° values of `D50`, and `CSS_D65` those of
    `D65`: they are D50 and D65, rounded for the 2° observer. `ACES`, `DCI_P3` and `BLACKMAGIC_WIDE_GAMUT` \
        are chromaticities defined for 2° only, with no 10° values, so they raise.

    ### References:
        - CIE 015:2018, 4.1 and 11.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
        - The CIE's data tables, the spectra of the illuminants: https://cie.co.at/data-tables
        - Wikipedia, Standard illuminant, the white points and their descriptions: \
            https://en.wikipedia.org/wiki/Standard_illuminant#White_points_of_standard_illuminants
        - ICC.1:2022, 7.2.16 and Annex A (ICC_D50): https://www.color.org/specification/ICC.1-2022-05.pdf
        - CSS Color 4, 2 (CSS_D50): https://www.w3.org/TR/css-color-4/#d50
        - CSS Color 4, 19, the sample code (CSS_D65): https://www.w3.org/TR/css-color-4/#color-conversion-code
    """
    A = "A"
    B = "B"
    C = "C"
    D50 = "D50"
    D55 = "D55"
    D65 = "D65"
    D75 = "D75"
    E = "E"
    FL1 = "FL1"
    FL2 = "FL2"
    FL3 = "FL3"
    FL4 = "FL4"
    FL5 = "FL5"
    FL6 = "FL6"
    FL7 = "FL7"
    FL8 = "FL8"
    FL9 = "FL9"
    FL10 = "FL10"
    FL11 = "FL11"
    FL12 = "FL12"
    FL3_1 = "FL3.1"
    FL3_2 = "FL3.2"
    FL3_3 = "FL3.3"
    FL3_4 = "FL3.4"
    FL3_5 = "FL3.5"
    FL3_6 = "FL3.6"
    FL3_7 = "FL3.7"
    FL3_8 = "FL3.8"
    FL3_9 = "FL3.9"
    FL3_10 = "FL3.10"
    FL3_11 = "FL3.11"
    FL3_12 = "FL3.12"
    FL3_13 = "FL3.13"
    FL3_14 = "FL3.14"
    FL3_15 = "FL3.15"
    HP1 = "HP1"
    HP2 = "HP2"
    HP3 = "HP3"
    HP4 = "HP4"
    HP5 = "HP5"
    LED_B1 = "LED-B1"
    LED_B2 = "LED-B2"
    LED_B3 = "LED-B3"
    LED_B4 = "LED-B4"
    LED_B5 = "LED-B5"
    LED_BH1 = "LED-BH1"
    LED_RGB1 = "LED-RGB1"
    LED_V1 = "LED-V1"
    LED_V2 = "LED-V2"
    CIE_D65 = "CIE D65"
    ICC_D50 = "ICC D50"
    CSS_D50 = "CSS D50"
    CSS_D65 = "CSS D65"
    ACES = "ACES"
    DCI_P3 = "DCI-P3"
    BLACKMAGIC_WIDE_GAMUT = "BLACKMAGIC WIDE GAMUT"
    # Aliases
    F1 = "FL1"
    F2 = "FL2"
    F3 = "FL3"
    F4 = "FL4"
    F5 = "FL5"
    F6 = "FL6"
    F7 = "FL7"
    F8 = "FL8"
    F9 = "FL9"
    F10 = "FL10"
    F11 = "FL11"
    F12 = "FL12"


class Observer(Enum):
    """### The CIE standard colorimetric observers, CIE 015:2018, 3.1 and 3.2

    * `DEG_2` : the CIE 1931 standard colorimetric observer (2°), for fields of about 1° to 4°. \
                RGB color spaces define their colors with it.
    * `DEG_10`: the CIE 1964 standard colorimetric observer (10°), for fields larger than 4°

    ### References:
        - CIE 015:2018, 3.1 and 3.2: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    DEG_2 = 2
    DEG_10 = 10


class Adaptation(Enum):
    """### Chromatic adaptation transforms (CATs) for converting XYZ values between illuminants

    The matrices are in `ADAPTATION_MATRICES`. `BRADFORD` (the default) is the one the ICC recommends.

    ### References:
        - Bruce Lindbloom, the chromatic adaptation equations (XYZ_SCALING, BRADFORD and VON_KRIES): \
            http://brucelindbloom.com/index.html?Eqn_ChromAdapt.html
        - ICC.1:2022, Annex E, the Bradford recommendation: https://www.color.org/specification/ICC.1-2022-05.pdf
        - colour-science 0.4.7, the matrices from BRADFORD to PC_BIANCO2010: \
            https://github.com/colour-science/colour/blob/v0.4.7/colour/adaptation/datasets/cat.py
        - Wikipedia, CIECAM02, post-adaptation (HUNT_POINTER_ESTEVEZ): \
            https://en.wikipedia.org/wiki/CIECAM02#Post-adaptation
    """
    XYZ_SCALING = 0
    BRADFORD = 1
    VON_KRIES = 2
    FAIRCHILD = 3
    CAT02 = 4
    SHARP = 5
    CMCCAT2000 = 6
    CAT02_BRILL2008 = 7
    CAT16 = 8
    BIANCO2010 = 9
    PC_BIANCO2010 = 10
    HUNT_POINTER_ESTEVEZ = 11


class MatrixSource(Enum):
    """### Where the RGB <-> XYZ matrices of the color spaces come from, set with `settings.matrix_source`

    * `CALCULATED_XY_WHITE`: calculated from the color space's primaries and its own xy white point, both \
        as its standard defines them. The standards' printed matrices, CSS Color 4 and Color.js do the same. \
        For most D65 spaces, RGB white is then a little off the D65 white of the illuminant table (sRGB \
        white has b* -0.014 in L*a*b*). The default.
    * `CALCULATED_TABLE_WHITE`: calculated from the primaries and the white of the color space's illuminant \
        in the illuminant table, so RGB white is exactly that white and grays are neutral in L*a*b* and \
        L*u*v*. Results differ from other tools by up to 0.018 dE*ab for most D65 spaces, and up to 0.2 \
        for EBU Tech 3213 and Mac, whose xy white is (0.313, 0.329).
    * `PUBLISHED`: the matrices printed in the color space's standard, both directions as printed. They're \
        rounded, so round trips aren't exact, and two color spaces with the same primaries can give \
        different XYZ. Bruce RGB and Mac have none and use `CALCULATED_XY_WHITE`. `colorimetry.RGB_to_RGB` \
        also uses the matrices documents print from one RGB color space to another, with the chromatic \
        adaptation each document chose (see `colorimetry.get_conversion_matrix`). sRGB in the `ICC_D50` \
        white uses the ICC's printed matrix for ICC profiles instead of an adaptation.

    The matrices are adapted to other whites the same way for all three.

    ### References:
        - Bruce Lindbloom, the RGB to XYZ matrix from the primaries and the white: \
            http://www.brucelindbloom.com/index.html?Eqn_RGB_XYZ_Matrix.html
        - SMPTE RP 177, the matrix derivation: https://pub.smpte.org/pub/rp177/rp0177-1993_stable2010.pdf
        - CSS Color 4, 19, matrices calculated from the xy of R, G, B and W: \
            https://www.w3.org/TR/css-color-4/#color-conversion-code
    """
    CALCULATED_XY_WHITE = 0
    CALCULATED_TABLE_WHITE = 1
    PUBLISHED = 2
