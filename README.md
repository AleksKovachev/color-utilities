## **Color Utilities**

This is a package I put up for working with colors. It's sole purpose is to be as simple to use as possible which
is why I took the procedural approach with it. Everything inside is over-commented and every function has a detailed
docstring.

### The package is still in development! There are things that are not yet tested or documented.
If you spot any issues, please don't hesitate to contact me.

### **Python version: 3.10 or above**

##### I'm using VSCode for the development. Along with it, I'm using the extension `better comments` with ID aaron-bond.better-comments
Install it if you want to be able to view all comments color coded and use the settings at the bottom of this file.


## ***Contents***


### **tests**
`tests/tester.py` is a `unittest` suite, with its test data in `tests/constants.py`. Run it from the project folder
with `python -m unittest tests.tester`. Not every function has tests yet, it's a work-in-progress.

### ***color_utilities folder***


### **\_\_init__**
The __init__ file provides a shortcut to every function in the package, as well as some combo functions.
The additional functions are not yet complete, but at the moment are:

#### *hsv_to_hsi & hsi_to_hsv*
Converts HSV color to HSI and vice-versa.

#### *hsv_to_hsp & hsp_to_hsv*
Converts HSV color to HSP and vice-versa.

#### *hsl_to_hsi & hsi_to_hsl*
Converts HSL color to HSI and vice-versa.

#### *hsl_to_hsp & hsp_to_hsl*
Converts HSL color to HSP and vice-versa.

#### *hsi_to_hsp & hsp_to_hsi*
Converts HSI color to HSP and vice-versa.

#### *rgb_to_lab & lab_to_rgb*
Converts an sRGB color to CIE L*ab and vice-versa.

#### *rgb_to_yxy & yxy_to_rgb*
Converts an sRGB color to Yxy, and a Yxy color to RGB in any color space (a `ColorSpace` member, sRGB by default).


### **color_spaces**
This module contains data for various color spaces in the `COLOR_SPACES` dictionary, keyed by the members of the
`ColorSpace` enum (in `constants`). The enum's aliases (other names of a color space, in parentheses below) find the
same entries. It contains the following color spaces:
ACES2065-1 (ACES), ACEScc, ACEScct, ACEScg, ACESproxy, ARRI Wide Gamut 3 (ALEXA Wide Gamut), ARRI Wide Gamut 4,
Adobe RGB, Adobe Wide Gamut, Apple RGB, Best RGB, Beta RGB, Blackmagic Wide Gamut, Bruce RGB, CIE RGB,
Cinema Gamut, Colormatch RGB, DaVinci Wide Gamut, DCI-P3, DCI-P3-P, DJI D-Gamut, Display P3,
DON RGB (DON RGB 4), Dragoncolor, Dragoncolor 2, EBU TECH. 3213-E, ECI RGB (ECI RGB v2), EKTA Space PS 5, ERIMM,
FUJI F-Gamut, Filmlight E-Gamut, ITU-T H.273 - 22 Unspecified, ITU-T H.273 - Generic Film, M.A.C (BO.650-2),
MAX RGB, Nikon N-Gamut, NTSC 1953 (BT.470 525 lines), NTSC 1987 (SMPTE-C, BO.786, MUSE, Hi-Vision), P3-D65,
PAL (SECAM, BT.470 625 lines, Rec. 601 625 lines), ProPhoto (ROMM RGB), Protune Native, Rec. 601 525 lines (BT.601),
Rec. 709 (BT.709), Rec. 2020 (BT.2020), Rec. 2100 (BT.2100, with PQ), REDCOLOR, REDCOLOR2, REDCOLOR3, REDCOLOR4,
Red Wide Gamut RGB, RIMM, Russell RGB, Sony S-Gamut, Sony S-Gamut 3, Sony S-Gamut 3 Cine, SHARP RGB, SMPTE 240M,
sRGB, Panasonic V-Gamut, Venice S-Gamut 3, Venice S-Gamut 3 Cine, XTREME RGB

DCDM and scRGB are kept in `UNCHECKED_COLOR_SPACES`, without a `ColorSpace` member: they don't work as RGB color
spaces in this library yet (DCDM decodes to absolute luminance, and scRGB needs values outside 0-1).


### **transfer_functions**
Contains transfer functions methods for various color spaces. Encoding/Decoding, EOTF, OETF, CCTF. All functions
convert a color in both directions - to linear and to a given color space. It consists of the following functions:

srgb, rec709, rec2020, pq, hlg, romm, eci, rimm, erimm, blackmagic_film_gen5, davinci_intermediate, dcdm, slog, slog2,
slog3, vlog, flog, nlog, dji_dlog, filmlight_tlog, arri_log_c3, arri_log_c4, red_log, red_log_film, log3_g10, log3_g12,
acescc, acescct, acesproxy, protune, smpte240m, gamma_function, linear.

`rec709` also covers Rec. 601, which defines the same OETF.

Some of these are used for more than one color space since the calculations are the same. gamma_function is used for
typical gamma encoding/decoding using the gamma of a given color space and is being used for multiple color spaces.

The functions take the values first, then the options of the curve (if it has any), then `decode`, `depth` and
`output`. `rimm` and `erimm` take `decode` before their exposure options.


### **converters**
This module consists of functions for converting a color from one form to another.
It consists of the following functions:


#### *rgb_to_web_safe*
Converts an 8-bit sRGB color to a web safe color.

#### *hex_to_rgb & rgb_to_hex*
Converts a hexadecimal color representation to RGB set of values and vice-versa.

#### *rgb_to_hsl & hsl_to_rgb*
Converts an RGB color to its HSL (Hue, Saturation, Lightness) representation and vice-versa.

#### *rgb_to_hls & hls_to_rgb*
Converts an RGB color to its HLS (Hue, Lightness, Saturation) representation and vice-versa.
`rgb_to_hls` is practically the same as `rgb_to_hsl` but in a different order and ~1.75 times faster due to
a different calculation method.

#### *rgb_to_hsv & hsv_to_rgb*
Converts an RGB color to its HSV (Hue, Saturation, Value) representation and vice-versa.

#### *hsv_to_hsl & hsl_to_hsv*
Converts HSV color to HSL and vice-versa.

#### *rgb_to_hsi & hsi_to_rgb*
Converts an RGB color to its HSI (Hue, Saturation, Intensity) representation and vice-versa.

#### *rgb_to_hsp & hsp_to_rgb*
Converts an RGB color to its HSP (Hue, Saturation, Perceived brightness) representation and vice-versa
Although HSP isn't an actual standard, one could find it useful. Here, the Hue and the Saturation are
calculated the same way as the ones in HSV (as opposed to the other actual standards where the Saturation is
different despite sharing the name)

#### *rgb_to_hcl & hcl_to_rgb*
Converts an RGB color to its HCL (Hue, Chroma, Luminance) representation and vice-versa, with the method of
Sarifuddin and Missaoui (2005). This isn't CIE LCh(uv) or LCh(ab), which some libraries also call HCL.

#### *rgb_to_ihls & ihls_to_rgb*
Converts an RGB color to its IHLS (Improved HLS: Hue, Luminance, Saturation) representation and vice-versa.

#### *rgb_to_xyz & xyz_to_rgb*
Converts an RGB color in any color space (a `ColorSpace` member, sRGB by default) to its XYZ representation and
vice-versa, for any illuminant and observer.
Many references contradict one-another and there's no really one single official way to do it, which is why
converting an RGB color to XYZ using different converters gives various results (They mostly vary after the
3rd / 4th digit after the decimal point). More info on that can be found in the `additionals` module

#### *srgb_to_xyz & xyz_to_srgb*
The same as `rgb_to_xyz` and `xyz_to_rgb`, for sRGB only. They give the same results.

#### *rgb_to_xyz_custom & xyz_to_rgb_custom*
The same as `rgb_to_xyz` and `xyz_to_rgb`, with a white given as X, Y, Z values (`white`) instead of an
`Illuminant` member, such as a measured white. Any scale works: (95.047, 100, 108.883) and (0.95047, 1, 1.08883)
are the same white. RGB white always converts to exactly that white, even when it's the color space's own white.

#### *rgb_to_ycbcr & ycbcr_to_rgb*
Converts an R'G'B' color to Y'CbCr (luma and color differences) and vice-versa, for any bit depth, with legal
(video) or full range codes. The standard (a `YCbCrStandard` member, BT.601 by default) sets the luma weights.
BT.601 with full range codes at 8 bits is JPEG's Y'CbCr.

#### *xyz_to_lab & lab_to_xyz*
Converts an XYZ color to its CIE L*ab representation and vice-versa.

#### *xyz_to_yxy & yxy_to_xyz*
Converts between XYZ and Yxy colors.

#### *rgb_to_cmyk & cmyk_to_rgb*
Converts an RGB color to its CMYK (Cyan, Magenta, Yellow, Key) representation and vice-versa, with the
multiplicative or the PostScript/PDF formula (`CMYKFormula`). These are device CMYK formulas without color
management: they work on the R, G, B values directly, with no white point, inks or paper. Applications like
Adobe Photoshop convert through an ICC profile of the output device, so their results differ.

#### *srgb_to_adobe_rgb & adobe_rgb_to_srgb*
Converts a color from sRGB to Adobe RGB color space.
These are still in test mode. They should be working but the documentation isn't finished and the
code isn't refined yet.

#### *adobe_rgb_to_xyz*
Converts an RGB color in Adobe RGB color space to its XYZ representation
This one might be deleted (or at least moved to the `additionals` module) since the `rgb_to_xyz`
function allows input from any supported color space (which includes Adobe RGB)!

#### *convert_range*
Converts a number in a given range to the same position in a new range, e.g. 10000 in range -16000 to 16000 is
81.25 in range 0-100.


### **color_utils**
Contains numerous useful functions for working with colors.
It contains the following functions:


#### *get_color_brightness*
Takes an RGB color and returns its brightness based on the chosen calculation method. There are 13 methods,
chosen with the `BrightnessMethod` enum. The default is CIE L* (perceived lightness).

#### *get_mean_color*
Takes an unlimited number of colors and returns the mean (average) color of all. The mean can be taken in
three color spaces (`MixSpace`, see [CSS Color 4, 13.3](https://www.w3.org/TR/css-color-4/#interpolation-space)):
the gamma-encoded sRGB values as they are (the default), linear-light sRGB (as colored lights mix) or CIE Lab
(with the `CSS D50` white, as in CSS). Black and white give (128, 128, 128), (188, 188, 188) and (119, 119, 119).
Float input isn't rounded to integers first.

#### *interpolate_color*
Takes two colors and returns a color between them based on a factor, mixed in any of the `get_mean_color` spaces.

#### *get_gradient & get_gradient_alt*
Takes two colors and returns the desired amount of equally spaced colors between them, spaced evenly in any of
the `get_mean_color` spaces. The alt version does the same, except that it uses the interpolate_color function
to do so, which makes it ~2.25 times slower.

#### *half_color*
Takes an RGB color and makes it darker or brighter by half, chosen with the `BrightnessChange` enum.
Darkening halves each R, G, B value; brightening multiplies them by 1.5, up to the maximum. There are 2
alternative calculation methods commented inside. They may be included as a "method" parameter in the future.

#### *get_hue*
Takes an RGB color and returns its Hue.
This function is used by most of the functions converting to/from representations that include Hue.
This makes the other functions a bit slower but the code a lot cleaner.

#### *color_change*
Takes an RGB color and brightens/darkens it based on a value and mode. The operation is chosen with the
`BrightnessChange` enum and the mode with the `ColorModel` enum (RGB, HSL, HSV, HSP or HSI).
RGB adds the value to R, G and B, and HSL moves the color toward white or black. HSV, HSP and HSI all
multiply R, G and B by the same number, so the hue and the saturation stay; they differ in how big a step
is (the largest channel, the perceived brightness or the mean). Brightening stops when the largest channel
reaches the maximum, so HSV, HSP and HSI give the same color when they brighten that far.

#### *saturate*
Takes an RGB color and saturates it based on a value and mode (any `ColorModel` member, HSV by default).
The hue models raise the saturation and keep the lightness, value, perceived brightness or intensity. HSP and HSI
stop at the most saturation the color can have inside the RGB range. RGB uses the `saturate()` filter of
[Filter Effects](https://www.w3.org/TR/filter-effects-1/#funcdef-filter-saturate), which keeps the luminance.
A grey stays grey in every mode, because it has no hue.

#### *desaturate*
Takes an RGB color and desaturates it based on a value and mode, the same way as `saturate`.

#### *complementary_color*
Takes an RGB color and returns its complementary color.

#### *monochrome_scheme*
Takes an RGB color and returns a desired amount of new colors with the same Hue but
varying Saturation and Brightness based on a seed and mode (any `ColorModel` member, HSL by default). In RGB mode
the new colors are the input mixed with random greys (tints, tones and shades). The seed is used by a
random generator of the function's own, so it doesn't change the random numbers of the code calling it.

#### *monochrome_scheme_alt*
Takes an RGB color and returns new colors (4 by default) with the same Hue and HSL lightness values spaced around
the input's. The lightness gap between the colors (`step`), how fast it grows (`growth`), a random change of each gap
(`step_variation`) and of each saturation (`saturation_variation`) and the lightness range can be set, and
`keep_chroma` keeps the input's colorfulness instead of its HSL saturation. With the defaults, the input and
the 4 colors get 5 evenly spaced lightness values (0.16 apart) in the range 0.1-0.9, and the saturations vary with a
fixed seed, so a color always gives the same scheme (`seed=None` gives different colors on every call).
A grey gives greys.

#### *analogous_scheme*
Takes an RGB color and returns it with new colors whose hue is the same or 30 degrees away, with random
saturation and brightness, based on a seed and mode (any `ColorModel` member, HSL by default). In RGB mode the
colors are turned with the `hue-rotate()` filter of
[Filter Effects](https://www.w3.org/TR/filter-effects-1/#funcdef-filter-hue-rotate) and mixed with random greys.

#### *triadic_scheme*
Takes an RGB color and returns two new colors forming a triad or a split complementary with the input color.

#### *tetradic_scheme*
Takes an RGB color and returns three new colors forming a tetrad with the input color.

#### *convert_bit_depth*
Takes an RGB color in given bit depth and returns it in the desired bit depth.

#### *blend & alpha_blend*
These two take 2 colors in any supported format, each with its own alpha, and return the new color and its alpha.
`alpha_blend` places the first color over the second (simple alpha compositing, W3C Compositing Level 1, 5.1).
`blend` mixes the two by a percentage, with premultiplied alpha (CSS Color 4, 13.5). The alphas and the
percentage can be ints in range 0-100 or floats in range 0-1. The alpha is returned in the same form as
the color's R, G and B (`output`), e.g. `('ffe1c2', 'd6')` for hex.


### **internal_helpers**
A collection of internal function that help with values integrity checking, returning correct type of values.
It contains the following functions:


#### *check_color*
Takes an RGB color, checks if it's in valid range, checks its type and the type of its values and
returns the desired type of values. With `round_output=False`, it returns floats in the bit depth's range
(0-255 at 8 bits) without rounding float input to integers.

#### *srgb_to_space & space_to_srgb*
Convert sRGB values to the space a `MixSpace` member names (encoded sRGB, linear sRGB or CIE Lab with the
`CSS D50` white) and back. Both take and give R, G, B as unrounded floats in the bit depth's range, and the
callers format the result with `return_rgb`. `get_mean_color`, `interpolate_color` and `get_gradient` mix
colors with them.

#### *check_hsw*
Takes an HSW color, where W stands for Wildcard which could be anything in the range 0-100. Checks
the type of the input and all of the values and returns the desired type of values.

#### *check_hcl*
Checks an HCL color and returns H in radians (-pi to pi) and C, L in range 0-1, the form `hcl_to_rgb` works in.

#### *add_to_triplets*
This internal function's sole purpose is to help `get_mean_color()` from the `color_utils` module.
It groups the loose R, G, B values passed to `get_mean_color()` into (R, G, B) triplets.

#### *check_percent*
Takes a percentage (an alpha, a mix weight) as an int in range 0-100 or a float in range 0-1, checks it
and returns it as a float in range 0-1.

#### *model_converters*
Returns the RGB-to-model and model-to-RGB converters of a hue model (HSL, HSV, HSP or HSI).

#### *scheme_color*
Makes one color of a monochrome or analogous scheme from a hue, a saturation and a lightness in a given
`ColorModel`. Greys get no saturation, so they stay grey, and HSP and HSI colors stay inside the RGB range.

#### *scheme_lightness & bisect_largest*
`scheme_lightness` spaces the lightness values of `monochrome_scheme_alt` around the input's, and shrinks the
gaps when they don't fit in the lightness range. `bisect_largest` finds the largest value in range 0-1 that
passes a test; `scheme_lightness` and `max_saturation` use it.

#### *max_brightness & max_saturation*
Return the highest brightness (lightness, value, perceived brightness or intensity) a hue and saturation can
have inside the RGB range, and the highest saturation a hue and brightness can have. Only HSP and HSI have
limits below 1.

#### *color_matrix, saturate_matrix & hue_rotate_matrix*
`color_matrix` multiplies R, G and B by a 3x3 matrix and clamps the result to range 0-1. The other two
return the `saturate` and `hueRotate` matrices of
[Filter Effects](https://www.w3.org/TR/filter-effects-1/#feColorMatrixElement).

#### *check_xyz*
Takes XYZ values and checks the type of the input and all of the values. Returns the desired type of values.

#### *check_yxy*
Checks Yxy values and returns them with Y in range 0-1. x and y must be in range 0-1, with x + y <= 1.

#### *check_ycbcr, check_ycbcr_standard & ycbcr_integer_weights*
`check_ycbcr` checks Y'CbCr values (int code values in legal or full range, or normalized floats) and returns
them as the normalized signals E'Y, E'CB and E'CR. `check_ycbcr_standard` returns the luma weights (Kr, Kb) of a
`YCbCrStandard` member, and `ycbcr_integer_weights` returns them as integers over a common denominator, for the
exact integer path of `rgb_to_ycbcr`.

#### *MATRIX_RGB_TO_YC1C2 & MATRIX_YC1C2_TO_RGB*
The matrices between R, G, B and the Y, C1, C2 values that `rgb_to_ihls` and `ihls_to_rgb` work with.

#### *return_rgb*
Takes an RGB color, checks it's bit depth and returns its values in the desired type. The hex and round
outputs round with `round_half_up`.

#### *round_half_up*
Rounds to the nearest integer, with halves towards +infinity (126.5 gives 127), as
[CSS Color 4](https://www.w3.org/TR/css-color-4/#rgb-functions) rounds color components. Python's `round`
gives halves to the even integer (126.5 gives 126). Every function that rounds R, G, B or an alpha uses it.

#### *return_alpha*
Takes an alpha in range 0-1 and returns it in the same form as `return_rgb` returns one of R, G and B.
The hex forms have no pound sign.

#### *return_hsw*
Takes an HSW color, where W stands for Wildcard which could be anything in the range 0-100.
Returns its values in the desired type.

#### *return_scalar & return_scale*
`return_scalar` takes a value in a given range and returns it in the desired type (a `ScaleOut` member).
`return_scale` does the same for a set of values.


###  **xyz_data**
Contains the data for working with XYZ colors, with the sources in comments. It imports nothing else from the
package, so every module can use it.

#### *ILLUMINANTS*
A dictionary containing tristimulus values for various illuminants in both observer angles, keyed by `Observer`
and `Illuminant` members (in `constants`). Not every illuminant has 10° values: with the 10° observer, `ICC_D50`
and `CSS_D50` use the 10° values of `D50`, and `ACES`, `DCI_P3` and `BLACKMAGIC_WIDE_GAMUT` raise.

#### *ADAPTATION_MATRICES*
A dictionary with various CATs (Chromatic Adaptation Transforms), keyed by `Adaptation` members.

#### *MAT_D65_10_TO_D50_2*
The ICC White Paper 55 transform from D65/10° to D50/2°, used to estimate 10° values for RGB colors.


###  **xyz_helpers**
Contains the functions for working with XYZ colors: chromatic adaptation and the RGB <-> XYZ matrices.
It contains the following functions:

#### *get_adaptation_matrix*
Takes the tristimulus values of the source and target whitepoints and the desired adaptation method
and returns an adaptation matrix to be used with X, Y, Z values.

#### *apply_chromatic_adaptation*
Takes an X, Y, Z color and uses `get_adaptation_matrix()` to apply chromatic adaptation to it.

#### *refine_args*
Takes any of (illuminant, observer, color space, adaptation) and checks that each is a member of its enum and
that the illuminant has values for the observer. Also returns the illuminant of the input color space.

#### *check_white*
Checks a white given as X, Y, Z values (3 numbers greater than 0) and returns it scaled to Y = 1, the form of
`ILLUMINANTS`.

#### *estimate_10_degrees*
Turns an RGB -> XYZ matrix for the 2° observer into an estimate for the 10° observer (ICC White Paper 55),
for a given 10° white.

#### *working_space_matrix & working_space_matrix_custom*
Create a matrix for converting between R, G, B and X, Y, Z colors in various color spaces, for an `Illuminant`
member or, in the custom version, for a white given as X, Y, Z values.


### **constants**
Contains the constants and the enums used throughout the library. The options of the functions are enum members,
not strings (except the old versions kept in `additionals`).

#### *Constants*
* `SRGB_SLOPE`, `SRGB_ENCODED_THRESHOLD` and `SRGB_LINEAR_THRESHOLD`: the linear segment of the sRGB transfer
  function (IEC 61966-2-1)
* `CIE_E` and `CIE_K`: epsilon and kappa of CIELAB, as exact fractions (CIE 015:2018, 8.2.1)
* `ROMM_LINEAR_THRESHOLD`: the end of the linear segment of the ROMM RGB encoding (also known as `KODAK_E`)
* `REDLOG_BLACK_OFFSET` and `REDLOGFILM_BLACK_OFFSET`: the default black offsets of `red_log` and `red_log_film`
* `YCBCR_WEIGHTS`: the luma weights (Kr, Kb) of each `YCbCrStandard` member

#### *Enums*
* `Adaptation`: chromatic adaptation transforms (Bradford, CAT02, CAT16, ...)
* `BrightnessChange`: darken or brighten, for `half_color` and `color_change`
* `BrightnessMethod`: the 13 brightness methods of `get_color_brightness`
* `CMYKFormula`: the multiplicative or the PostScript/PDF formula for RGB <-> CMYK
* `ColorModel`: RGB, HSL, HSV, HSP or HSI, for the functions that work in a color model
* `ColorSpace`: the RGB color spaces of `COLOR_SPACES` in the `color_spaces` module, with their other names as aliases
* `Illuminant`: the illuminants and other reference whites of `ILLUMINANTS`
* `MixSpace`: the spaces colors are averaged or mixed in (encoded sRGB, linear sRGB or CIE Lab)
* `Observer`: the CIE 1931 (2°) and CIE 1964 (10°) standard observers
* `RGBOut`, `HueOut` and `ScaleOut`: the output forms of RGB colors, of colors with a hue, and of other values
  (XYZ, Yxy, CMYK, Y'CbCr): hex, rounded, normalized or direct
* `LabOut`: the output forms of CIE L*a*b* values: rounded or direct
* `YCbCrStandard`: the Y'CbCr standards (BT.601, BT.709, BT.2020, BT.470-6, SMPTE 240M)

Each enum's docstring describes its members.


### **types**
Contains the type aliases of the function signatures. Types with one argument, like `Sequence[int]` and
`tuple[int, ...]`, have no fixed length, so the number of values is in the names and the docstrings.

* `Triplet`: 3 ints or 3 floats in a tuple or a list
* `TupleTriplet`: 3 ints or 3 floats in a tuple
* `HueTriplet`: a color with a hue: a `TupleTriplet`, or an int hue with 2 floats (`HueOut.HALF_NORMALIZED`)
* `YxyTriplet`: Y, x, y: 3 floats, or an int Y with float x and y (`ScaleOut.ROUND`)
* `CMYKColor`: C, M, Y, K: 4 ints or 4 floats in a tuple
* `AnyColor`: an RGB color as a function takes it: a hex string, 3 separate values, or a `Triplet`, either ints
  in range 0-(2^depth - 1) or floats in range 0-1
* `NumericColor`: a color without a hex form (HSL, HSV, XYZ, L*ab, CMYK, ...): separate values or a `Triplet`
* `ColorSeq`: an RGB color as one argument: a hex string or a `Triplet`
* `HexOrTuple`: a hex string or a `TupleTriplet`, as the RGB functions and the transfer functions return them


### **additionals**
This module contains all kinds of alternatives to the values used throughout the package. Also
contains a lot of information that's not included in the other modules and a few alternative
functions. This module is more like an information table with lots of references.
It contains the following:
TODO: Add contents!

#### *General reading material and references for anything color-related.*

#### *Luma values for various color spaces*
The luma weights of Rec.2020 and Rec.2100 (`REC2020_LUMA`, `REC2100_LUMA`), and the Y of the NTSC (1953) and sRGB
primaries from Bruce Lindbloom's working space table (`NTSC_PRIMARIES_Y`, `SRGB_PRIMARIES_Y`), as (R, G, B) tuples.

#### *bit_values cheat sheet*

#### *ILLUMINANTS*
Two full sets of alternative values for the illuminants and ILLUMINANT_VARIANTS dictionary
containing 5-6 different alternative sets of values for both D65 and D50 illuminants.

#### *ILLUMINANT_WHITEPOINTS*
Two full sets of different values for the various white point values in both observer angles. These
values are used to calculate the R, G, B primary colors of different color spaces.

#### *Tristimulus values and matrices for converting to/from non-illuminant 4200K and 6800K.*

#### *COLOR_SPACE_MATRICES*
A set of pre-calculated matrices for converting between various color spaces. It contains various
additional versions for some matrices in the EXTRA section.

#### *color_space_props*
The color spaces that the `color_spaces` module doesn't have, because of missing information. At the moment it
only has NTSC-J, whose D93 white has no tristimulus values in `ILLUMINANTS`.

#### *get_hue*
Alternative calculation method for the `get_hue()` function in the `color_utils` module.

#### *color_change_old*
An old version of the `color_change()` function. It only takes 8-bit hex colors and changes R, G and B by
the value, with the operation chosen with the `BrightnessChange` enum.

#### *darker_color & brighter_color*
Before `color_change` came to existence in the `color_utils` module, it was split into these two functions.
They change the lightness or the value, chosen with `ColorModel.HSL` or `ColorModel.HSV`.

#### *interpolate_hsl*
An alternative color interpolation function to `interpolate_color` in `color_utils` that uses HSL and runs slower.

#### *hsl2rgb*
An alternative calculation method for converting H, S, L values to R, G, B. Needs speed testing.

#### *convert_to_linear & convert_linear_to*
These 2 functions were the ones used before the code was refactored to use the transfer_functions module


### **alexa_transfer_function_helpers**
This module contains data for Alexa Log C curve conversion


### ***Better comments extension settings***:
Paste these in VSCode's settings.json file after installing the extension and restart so the changes can take effect.

```
"better-comments.tags": [
    {
    "tag": "!",
    "color": "#FF2D00",
    "strikethrough": false,
    "underline": false,
    "backgroundColor": "transparent",
    "bold": false,
    "italic": false
    },
    {
    "tag": "?",
    "color": "#3498DB",
    "strikethrough": false,
    "underline": false,
    "backgroundColor": "transparent",
    "bold": false,
    "italic": false
    },
    {
    "tag": "//",
    "color": "#474747",
    "strikethrough": true,
    "underline": false,
    "backgroundColor": "transparent",
    "bold": false,
    "italic": false
    },
    {
    "tag": "todo",
    "color": "#FF8C00",
    "strikethrough": false,
    "underline": false,
    "backgroundColor": "transparent",
    "bold": false,
    "italic": false
    },
    {
    "tag": "*",
    "color": "#98C379",
    "strikethrough": false,
    "underline": false,
    "backgroundColor": "transparent",
    "bold": false,
    "italic": false
    },
    {
    "tag": "=",
    "color": "#FF6624",
    "strikethrough": false,
    "underline": false,
    "backgroundColor": "transparent",
    "bold": false,
    "italic": false
    },
    {
    "tag": "+",
    "color": "#F8FF24",
    "strikethrough": false,
    "underline": false,
    "backgroundColor": "transparent",
    "bold": false,
    "italic": false
    },
    {
    "tag": "~",
    "color": "#cc39e5",
    "strikethrough": false,
    "underline": false,
    "backgroundColor": "transparent",
    "bold": true,
    "italic": false
    }
]
```
