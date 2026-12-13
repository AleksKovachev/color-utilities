## **Color Utilities**

This is a package I put up for working with colors. It's sole purpose is to be as simple to use as possible which
is why I took the procedural approach with it. Everything inside is over-commented and every function has a detailed
docstring.

### The package is still in development! There are things that are not yet tested or documented.
If you spot any issues, please don't hesitate to contact me.

### **Python version: 3.10 or above**

##### I'm using VSCode for the development. Along with it, I'm using the extension `better comments` with ID aaron-bond.better-comments
Install it if you want to be able to view all comments color coded and use the settings at the bottom of this file.


### **Start with `constants` and `types`**
Every option of the functions is an enum member. The enums are in the `constants` module, and each
enum's docstring describes its members. The custom types of the function signatures (`AnyColor`,
`HexOrTuple`, ...) are in the `types` module. Get acquainted with both modules first: they tell you
what every function takes and returns.

### **Library settings**
Choices that hold for a whole program are in `settings`, not in the function arguments:
```python
import color_utilities as cu

cu.settings.matrix_source = cu.MatrixSource.PUBLISHED   # For the whole program
with cu.settings(allow_imaginary_colors=False):         # Only inside the block, in this thread
    ...
```
* `matrix_source`: where the RGB <-> XYZ matrices come from (`MatrixSource`, see below)
* `allow_imaginary_colors`: whether values only colors outside the spectral locus have (negative XYZ, L*
  below 0, ...) are accepted. They are by default.

### **RGB <-> XYZ matrices are calculated**
By default, every RGB color space's matrix is calculated from its primaries and white point at full
precision, the way CSS Color 4's sRGB matrix is. `settings.matrix_source` can calculate it with the
illuminant table's white instead, or use the matrices printed in the standards (`"published matrix"` in
`color_spaces`). Those are rounded, often to 4 decimals, so results with the calculated matrices can
differ slightly from tools that use the printed ones:
* Up to about 2e-4 in XYZ (0-1 scale), a dE*ab under 0.06 for the common spaces
* In 8-bit output, a few percent of colors change by 1 code (up to 3 near black in spaces with a pure
  power curve, such as Adobe RGB)
* The differences don't build up over a chain of conversions: each XYZ -> RGB matrix is the exact inverse
  of its RGB -> XYZ matrix, so a chain that returns to its first color space gives the starting color
  back. Rounding to 8 bits at every step does drift, with any matrices.

In return, two color spaces with the same primaries (sRGB and Rec. 709) always give the same XYZ.


## **Contents**


### **tests**
`tests/tester.py` is a `unittest` suite, with its test data in `tests/constants.py`. Run it from the project folder
with `python -m unittest tests.tester`. Not every function has tests yet, it's a work-in-progress.

### **`color_utilities` directory**
___


### **constants**
Contains the constants and the enums used throughout the library.

#### *Constants*
* `SRGB_SLOPE`, `SRGB_ENCODED_THRESHOLD` and `SRGB_LINEAR_THRESHOLD`: the linear segment of the sRGB
  transfer function (IEC 61966-2-1)
* `CIE_E` and `CIE_K`: epsilon and kappa of CIELAB (CIE 015:2018)
* `ROMM_LINEAR_THRESHOLD`: the end of the linear segment of the ROMM RGB encoding (also known as `KODAK_E`)
* `REDLOG_BLACK_OFFSET` and `REDLOGFILM_BLACK_OFFSET`: the default black offsets of `REDlog` and `REDlogFilm`
* `YCBCR_WEIGHTS`: the luma weights (Kr, Kb) of each `YCbCrStandard` member

#### *Enums*
| Enum | Description |
| - | - |
| `Adaptation` | chromatic adaptation transforms (Bradford, CAT02, CAT16, ...) |
| `BrightnessChange` | darken or brighten, for `halve_color` and `change_color_brightness` |
| `BrightnessMethod` | the brightness methods of `get_color_brightness` |
| `CMYKFormula` | the multiplicative or the PostScript/PDF formula for RGB <-> CMYK |
| `ColorModel` | RGB, HSL, HSV, HSP or HSI, for the functions that work in a color model |
| `ColorSpace` | the RGB color spaces of the `color_spaces` module, with their other names as aliases |
| `Gamut` | what a conversion does with a color outside the RGB range: clip it, keep its values or map it |
| `GamutMapping` | the algorithms `Gamut.MAP` can use: binary search (the default), EdgeSeeker or Ray Trace, as in CSS Color 4 |
| `HueInterpolation` | the ways from one hue to another (shorter, longer, increasing, decreasing), as in CSS Color 4 |
| `Illuminant` | the illuminants and other reference whites |
| `MatrixSource` | where the RGB <-> XYZ matrices come from: calculated with the xy white (the default) or the illuminant table's white, or published |
| `MixSpace` | the spaces colors are averaged or mixed in (encoded sRGB, linear sRGB, CIE Lab or Oklab) |
| `Negatives` | how the power curves (sRGB, gamma, PQ, ...) encode values below 0: mirror, linear or clamp |
| `Observer` | the CIE 1931 (2°) and CIE 1964 (10°) standard observers |
| `RGBOut`, `HueOut` and `ScaleOut` | the output forms of different color values: **hex**, **rounded**, **normalized** or **direct**. |
| `LabOut` | the output forms of CIE L*a*b* values: rounded or direct |
| `YCbCrStandard` | the Y'CbCr standards (BT.601, BT.709, BT.2020, BT.470-6, SMPTE 240M) |


### **types**
Contains the type aliases of the function signatures.

| type | composition |
| - | - |
| `Triplet` | 3 ints or 3 floats in a tuple or a list
| `TupleTriplet` | 3 ints or 3 floats in a tuple
| `HueTriplet` | a color with a hue: a `TupleTriplet`, or an int hue with 2 floats (`HueOut.HALF_NORMALIZED`)
| `YxyTriplet` | Y, x, y: 3 floats, or an int Y with float x and y (`ScaleOut.ROUND`)
| `CMYKColor` | C, M, Y, K: 4 ints or 4 floats in a tuple
| `AnyColor` | an RGB color as a function takes it: a hex string, 3 separate values, or a `Triplet`, either ints in range [0-(2^depth - 1)] or floats in range [0-1]
| `NumericColor` | a color without a hex form (HSL, HSV, XYZ, L*ab, CMYK, ...): separate values or a `Triplet`
| `ColorSeq` | an RGB color as one argument: a hex string or a `Triplet`
| `HexOrTuple` | a hex string or a `TupleTriplet`, as the RGB functions and the transfer functions return them


### **\_\_init__**
The __init__ file provides a shortcut to every function in the package (`from color_utilities import *`), as well
as some combo functions, each made of two converters:

| Functions | Description |
| --- | --- |
| **`HSV_to_HSI`** & **`HSI_to_HSV`** | Convert HSV color to HSI and vice-versa. |
| **`HSV_to_HSP`** & **`HSP_to_HSV`** | Convert HSV color to HSP and vice-versa. |
| **`HSL_to_HSI`** & **`HSI_to_HSL`** | Convert HSL color to HSI and vice-versa. |
| **`HSL_to_HSP`** & **`HSP_to_HSL`** | Convert HSL color to HSP and vice-versa. |
| **`HSI_to_HSP`** & **`HSP_to_HSI`** | Convert HSI color to HSP and vice-versa. |
| **`RGB_to_Lab`** & **`Lab_to_RGB`** | Convert an RGB color in any color space to CIE L*ab and vice-versa. |
| **`RGB_to_LChab`** & **`LChab_to_RGB`** | Convert an RGB color in any color space to CIE LCh(ab) and vice-versa. |
| **`RGB_to_Luv`** & **`Luv_to_RGB`** | Convert an RGB color in any color space to CIE L*u*v* (CIELUV) and vice-versa. |
| **`RGB_to_LChuv`** & **`LChuv_to_RGB`** | Convert an RGB color in any color space to CIE LCh(uv) and vice-versa. |
| **`RGB_to_Oklab`** & **`Oklab_to_RGB`** | Convert an RGB color in any color space to Oklab and vice-versa. |
| **`RGB_to_OkLCh`** & **`OkLCh_to_RGB`** | Convert an RGB color in any color space to OkLCh and vice-versa. |
| **`RGB_to_Yxy`** & **`Yxy_to_RGB`** | Converts an RGB color in any color space to Yxy and vice-versa. |
| **`sRGB_to_AdobeRGB`** & **`AdobeRGB_to_sRGB`** | Convert a color from sRGB to Adobe RGB and vice-versa. |


### **color_spaces**
This module contains data for various color spaces in the `COLOR_SPACES` dictionary, keyed by the members of the
`ColorSpace` enum. It contains the following color spaces (other names in parentheses):
ACES2065-1 (ACES), ACEScc, ACEScct, ACEScg, ACESproxy, ARRI Wide Gamut 3 (ALEXA Wide Gamut), ARRI Wide Gamut 4,
Adobe RGB, Adobe Wide Gamut, Apple RGB, Best RGB, Beta RGB, Blackmagic Wide Gamut, Bruce RGB, CIE RGB,
Cinema Gamut, Colormatch RGB, DaVinci Wide Gamut, DCI-P3, DCI-P3-P, DJI D-Gamut, Display P3,
DON RGB (DON RGB 4), Dragoncolor, Dragoncolor 2, EBU TECH. 3213-E, ECI RGB (ECI RGB v2), EKTA Space PS 5, ERIMM,
FUJI F-Gamut, Filmlight E-Gamut, ITU-T H.273 - 22 Unspecified, ITU-T H.273 - Generic Film, M.A.C (BO.650-2),
MAX RGB, Nikon N-Gamut, NTSC 1953 (BT.470 525 lines), NTSC 1987 (SMPTE-C, BO.786, MUSE, Hi-Vision), P3-D65,
PAL (SECAM, BT.470 625 lines, Rec. 601 625 lines), ProPhoto (ROMM RGB), Protune Native, Rec. 601 525 lines (BT.601),
Rec. 709 (BT.709), Rec. 2020 (BT.2020), Rec. 2100 (BT.2100, with PQ), REDCOLOR, REDCOLOR2, REDCOLOR3, REDCOLOR4,
Red Wide Gamut RGB, RIMM, Russell RGB, Sony S-Gamut, Sony S-Gamut 3, Sony S-Gamut 3 Cine, scRGB (16-bit codes),
SHARP RGB, SMPTE 240M, sRGB, sRGB linear, Panasonic V-Gamut, Venice S-Gamut 3, Venice S-Gamut 3 Cine, XTREME RGB

DCDM, which is X'Y'Z' rather than RGB, has its own functions, `XYZ_to_DCDM` and `DCDM_to_XYZ`.


### **transfer_functions**
Contains transfer functions methods for various color spaces. Encoding/Decoding, EOTF, OETF, CCTF. All functions
convert a color in both directions - to linear and to a given color space. It consists of the following functions:

sRGB, Rec709, Rec2020, PQ, HLG, ROMM, ECI, RIMM, ERIMM, BlackmagicFilmGen5, DaVinciIntermediate, DCDM, SLog, SLog2,
SLog3, VLog, FLog, NLog, DJI_DLog, FilmLight_TLog, ARRI_LogC3, ARRI_LogC4, REDlog, REDlogFilm, Log3G10, Log3G12,
ACEScc, ACEScct, ACESproxy, Protune, SMPTE_240M, gamma_function, linear, scRGB.

Some of these are used for more than one color space since the calculations are the same (`Rec709` also covers
Rec. 601). gamma_function is used for typical gamma encoding/decoding using the gamma of a given color space and is
being used for multiple color spaces.
The power curves (sRGB, Rec709, Rec2020, PQ, HLG, ROMM, ECI, SMPTE_240M, gamma_function) take values outside 0-1
and a `negatives` option (`Negatives`): mirrored (the default), the linear segment continued, or clamped.
Display curves: `sRGB` can use a pure 2.2 power (`pure_gamma`), and `Rec709` and `Rec2020` the reference display
EOTF of ITU-R BT.1886 (`bt1886`), instead of their usual curves.


### **converters**
This module consists of functions for converting a color from one form to another.
It consists of the following functions:

| Function | Description |
| --- | --- |
| **`RGB_to_WebSafe`** | Converts an 8-bit sRGB color to a web safe color. |
| **`Hex_to_RGB`** & **`RGB_to_Hex`** | Converts a hexadecimal color representation to RGB set of values and vice-versa. |
| **`RGB_to_HSL`** & **`HSL_to_RGB`** | Converts an RGB color to its HSL (Hue, Saturation, Lightness) representation and vice-versa. |
| **`RGB_to_HLS`** & **`HLS_to_RGB`** | Converts an RGB color to its HLS (Hue, Lightness, Saturation) representation and vice-versa. It's practically the same as the above but in a different order and ~1.75 times faster due to a different calculation method. |
| **`RGB_to_HSV`** & **`HSV_to_RGB`** | Converts an RGB color to its HSV (Hue, Saturation, Value) representation and vice-versa. |
| **`HSV_to_HSL`** & **`HSL_to_HSV`** | Converts HSV color to HSL and vice-versa. |
| **`RGB_to_HSI`** & **`HSI_to_RGB`** | Converts an RGB color to its HSI (Hue, Saturation, Intensity) representation and vice-versa. |
___
#### **`RGB_to_HSP`** & **`HSP_to_RGB`**
Converts an RGB color to its HSP (Hue, Saturation, Perceived brightness) representation and vice-versa
Although HSP isn't an actual standard, one could find it useful. Here, the Hue and the Saturation are
calculated the same way as the ones in HSV (as opposed to the other actual standards where the Saturation is
different despite sharing the name)

|  |  |
| --- | --- |
| **`RGB_to_HCL`** & **`HCL_to_RGB`** | Converts an RGB color to its HCL (Hue, Chroma, Luminance) representation and vice-versa, with the method of Sarifuddin and Missaoui (2005). This isn't CIE LCh, which some libraries also call HCL. |
| **`RGB_to_IHLS`** & **`IHLS_to_RGB`** | Converts an RGB color to its IHLS (Improved HLS: Hue, Luminance, Saturation) representation and vice-versa. |
___
#### **`RGB_to_XYZ`** & **`XYZ_to_RGB`**
Converts an RGB color in any color space to its XYZ representation and vice-versa, for any illuminant,
observer and chromatic adaptation method.
Many references contradict one-another and there's no really one single official way to do it, which is why
converting an RGB color to XYZ using different converters gives various results (They mostly vary after the
3rd / 4th digit after the decimal point).
Some color spaces' transfer functions take options (such as `EI` for ARRI LogC3): every function with a
`color_space` takes them as keyword arguments. The `ColorSpace` docstring lists them.
A color outside the target color space is clipped by default. `gamut=Gamut.KEEP` keeps its values outside 0-1
instead, so float outputs stay exact and round trips through wide color spaces lose nothing. The power curves
(sRGB, gamma, Rec. 709, PQ, ...) then encode values below 0 as their `negatives` option says (`Negatives`).
`gamut=Gamut.MAP` lowers the chroma in OkLCh at the same lightness and hue until the color fits, as CSS Color 4's
gamut mapping does. `mapping` picks its algorithm (`GamutMapping`): CSS's binary search by default, EdgeSeeker or
Ray Trace.
|  |  |
| --- | --- |
**`sRGB_to_XYZ`** & **`XYZ_to_sRGB`** | The same as `RGB_to_XYZ` and `XYZ_to_RGB`, for sRGB only. |
| **`RGB_to_XYZ_custom`** & **`XYZ_to_RGB_custom`** | The same as `RGB_to_XYZ` and `XYZ_to_RGB`, with a white given as X, Y, Z values instead of an illuminant, such as a measured white. |
| **`XYZ_to_Lab`** & **`Lab_to_XYZ`** | Converts an XYZ color to its CIE L*ab representation and vice-versa. |
| **`Lab_to_LChab`** & **`LChab_to_Lab`** | Converts a CIE L*ab color to CIE LCh(ab) (lightness, chroma, hue angle) and vice-versa (CIE 015:2018). |
| **`XYZ_to_Luv`** & **`Luv_to_XYZ`** | Converts an XYZ color to CIE L*u*v* (CIELUV) and vice-versa (CIE 015:2018). |
| **`Luv_to_LChuv`** & **`LChuv_to_Luv`** | Converts a CIE L*u*v* color to CIE LCh(uv) (lightness, chroma, hue angle) and vice-versa. |
| **`XYZ_to_Oklab`** & **`Oklab_to_XYZ`** | Converts an XYZ color to Oklab (Ottosson 2020, with CSS Color 4's matrices) and vice-versa. |
| **`Oklab_to_OkLCh`** & **`OkLCh_to_Oklab`** | Converts an Oklab color to OkLCh (lightness, chroma, hue angle) and vice-versa. |
| **`XYZ_to_Yxy`** & **`Yxy_to_XYZ`** | Converts between XYZ and Yxy colors. |
| **`XYZ_to_DCDM`** & **`DCDM_to_XYZ`** | Converts between XYZ and the DCDM X'Y'Z' codes of digital cinema, with XYZ relative to the 48 cd/m^2 cinema white or in cd/m^2. |
___
#### **`RGB_to_CMYK`** & **`CMYK_to_RGB`**
Converts an RGB color to its CMYK (Cyan, Magenta, Yellow, Key) representation and vice-versa, with the
multiplicative or the PostScript/PDF formula. These are device CMYK formulas without color management, so
the results differ from those of applications like Adobe Photoshop, which convert through an ICC profile.
|  |  |
| --- | --- |
| **`RGB_to_YCbCr`** & **`YCbCr_to_RGB`** | Converts an R'G'B' color to Y'CbCr (luma and color differences) and vice-versa, for the BT.601, BT.709, BT.2020, BT.470-6 and SMPTE 240M standards, at any bit depth (input and output depths can differ), with legal (video) or full range codes (ITU-T H.273). BT.601 with full range codes at 8 bits is JPEG's Y'CbCr. |


### **color_utils**
Contains numerous useful functions for working with colors.
It contains the following functions:

| Function | Description |
| --- | --- |
| **`get_color_brightness`** | Takes an RGB color and returns its brightness based on the chosen calculation method. There are 13 methods, CIE L* (perceived lightness) by default. |
| **`get_mean_color`** | Takes an unlimited number of colors and returns the mean (average) color of all, mixed in encoded sRGB (the default), linear sRGB, CIE Lab or Oklab, as in [CSS Color 4](https://www.w3.org/TR/css-color-4/#interpolation-space). |
| **`interpolate_color`** | Takes two colors and returns a color between them based on a factor, mixed in the same spaces. |
| **`get_gradient`** & **`get_gradient_alt`** | Takes two or more colors and returns a gradient through them, with the desired amount of equally spaced colors between each pair. The alt version does the same, except that it uses the interpolate_color function to do so, which makes it 1.6 to 2.7 times slower. |
| **`halve_color`** | Takes an RGB color and makes it darker or brighter by half. There are 2 alternative calculation methods commented inside. They may be included as a "method" parameter in the future. |
| **`get_hue`** | Takes an RGB color and returns its Hue. This function is used by most of the functions converting to/from representations that include Hue. This makes the other functions a bit slower but the code a lot cleaner. |
| **`get_Luv_saturation`** | Returns the CIE 1976 u,v saturation (s_uv) of a CIE L*u*v* color. |
| **`get_DeltaE2000`** | Returns the CIEDE2000 color difference of two CIE L*a*b* colors (CIE 015:2018). |
| **`get_DeltaE_OK`** | Returns the deltaEOK color difference of two Oklab colors (CSS Color 4). |
| **`is_in_gamut`** | Checks whether an XYZ color is inside the gamut of an RGB color space. |
| **`map_into_gamut`** | Maps R, G, B values outside the gamut (as `Gamut.KEEP` gives them) into it, as `Gamut.MAP` does. |
| **`get_max_chroma`** | Returns the largest OkLCh chroma an RGB color space can show at an OkLCh lightness and hue. |
| **`change_color_brightness`** | Takes an RGB color and brightens/darkens it based on a value and mode (RGB, HSL, HSV, HSP or HSI). |
| **`saturate`** & **`desaturate`** | Takes an RGB color and saturates/desaturates it based on a value and mode (RGB, HSL, HSV, HSP or HSI). A negative value does the opposite. The RGB mode uses the `saturate()` filter of [Filter Effects](https://www.w3.org/TR/filter-effects-1/#funcdef-filter-saturate). |
| **`get_complementary_color`** | Takes an RGB color and returns its complementary color. |
| **`make_monochrome_scheme`** | Takes an RGB color and returns a desired amount of new colors with the same Hue but varying Saturation and Brightness based on a seed and mode. |
| **`make_monochrome_scheme_alt`** | Takes an RGB color and returns new colors (4 by default) with the same Hue and lightness values spaced around the input's. The spacing and its random variation can be set. It offers a lot more parameters and is much more flexible than `make_monochrome_scheme` in creating a variety of different schemes. |
| **`make_analogous_scheme`** | Takes an RGB color and returns it with new colors whose hue is the same or 30 degrees away, with random saturation and brightness based on a seed and mode. |
| **`make_triadic_scheme`** | Takes an RGB color and returns two new colors forming a triad or a split complementary with the input color. |
| **`make_tetradic_scheme`** | Takes an RGB color and returns three new colors forming a tetrad with the input color. |
| **`convert_bit_depth`** | Takes an RGB color in given bit depth and returns it in the desired bit depth. |
| **`convert_range`** | Converts a number in a given range to the same position in a new range. |
| **`interpolate_color_with_alpha`** & **`composite_colors`** | These two take 2 RGBA colors (an RGB color is fully opaque) and return the new RGBA color. `composite_colors` places the first color over the second (W3C Compositing Level 1), and `interpolate_color_with_alpha` mixes the two by a percentage (CSS Color 4). |


### **xyz_data**
Contains the data for working with XYZ colors, with the sources in comments.

| Constant | Description |
| --- | --- |
| **`ILLUMINANTS`** | A dictionary containing tristimulus values for various illuminants in both observer angles. |
| **`ADAPTATION_MATRICES`** | A dictionary with various CATs (Chromatic Adaptation Transforms). |
| **`MAT_D65_10_TO_D50_2`** | The ICC White Paper 55 transform from D65/10° to D50/2°, used to estimate 10° values for RGB colors. |
| **`OKLAB_MATRICES`** | A dictionary with the Oklab matrices of CSS Color 4: XYZ to LMS, LMS to Lab and their inverses. |


### **xyz_helpers**
Contains the functions for working with XYZ colors.
It contains the following functions:

| Function | Description |
| --- | --- |
| **`get_adaptation_matrix`** | Takes the tristimulus values of the source and target whitepoints and the desired adaptation method and returns an adaptation matrix to be used with X, Y, Z values. |
| **`apply_chromatic_adaptation`** | Takes an X, Y, Z color and uses `get_adaptation_matrix()` to apply chromatic adaptation to it. |
| **`check_white`** | Checks a white given as X, Y, Z values and returns it scaled to Y = 1. |
| **`estimate_10_degrees`** | Turns an RGB -> XYZ matrix for the 2° observer into an estimate for the 10° observer (ICC White Paper 55). |
| **`get_working_space_matrix`** & **`get_working_space_matrix_custom`** | Create a matrix for converting between R, G, B and X, Y, Z colors in various color spaces and illuminants, or, in the custom version, for a white given as X, Y, Z values. |  


### **settings**
Contains `settings`, the library-wide settings object described at the top. Each setting is checked when it's
set, and a `with cu.settings(...)` block keeps its values to its own thread.


### **internal_helpers**
A collection of internal functions that help with values integrity checking, returning correct type of values.
The package doesn't export them.


### **alexa_transfer_function_data**
This is a data module that contains data for Alexa Log C curve conversion


### **additionals**
This module isn't part of the library's API. It's a notebook of the development: reading material,
alternative values according to different standards and formulas, legacy versions of functions and
unfinished work, kept for reference. The other modules don't use it. The package exports its constants
and legacy functions, but not the alternative tables or the unfinished work. It contains the following:

* General reading material and references for anything color-related
* Luma values for various color spaces (`REC2020_LUMA`, `REC2100_LUMA`) and the Y of the NTSC and sRGB primaries
  (`NTSC_PRIMARIES_Y`, `SRGB_PRIMARIES_Y`)
* `bit_values`: a bit depth cheat sheet
* Alternative values for the illuminants: `ILLUMINANTS`, `ILLUMINANTS2`, `ILLUMINANTS_CIE`, `ILLUMINANTS_CALCULATED`
  and `ILLUMINANT_VARIANTS` (5-6 different sets of values for both D65 and D50)
* White points of the illuminants in both observer angles: `ILLUM_WHITEPOINTS` and `ILLUMINANT_WHITEPOINTS`
* `T4200K`, `T6800K`, `wp_4200K` and `wp_6800K`: characterization matrices and white points for the 4200K and
  6800K calibration illuminants
* `COLOR_SPACE_MATRICES`: pre-calculated matrices for converting between various color spaces
* `LIGHT_SOURCES`: the chromaticities of various light sources
* `color_space_props`: unfinished data of the color spaces that the `color_spaces` module doesn't have
* Older and alternative functions:
    * `get_hue_legacy`: an alternative calculation method for `get_hue()` in `color_utils`
    * `change_color_brightness_legacy`: an old version of `change_color_brightness()`
    * `darken_color_legacy & brighten_color_legacy`: the two functions `change_color_brightness` was split into before it
      existed
    * `interpolate_HSL_legacy`: an alternative to `interpolate_color` that uses HSL and runs slower
    * `HSL_to_RGB_legacy`: the alternative HSL to RGB formula of Wikipedia's
      [HSL and HSV](https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_RGB_alternative) article. Needs speed testing.
    * `convert_to_linear_legacy & convert_linear_to_legacy`: used before the code was refactored to use the
      transfer_functions module


### **Better comments extension settings**:
If you want to see colored comments for easier reading of the comments in the files,
paste these in VSCode's settings.json file after installing the
[Better comments](https://marketplace.visualstudio.com/items?itemName=aaron-bond.better-comments)
extension and restart so the changes can take effect.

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
