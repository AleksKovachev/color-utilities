## **Color Utilities**

This is a package I put up for working with colors. It's sole purpose is to be as simple to use as possible which
is why I took the procedural approach with it. Everything inside is over-commented and every function has a detailed
docstring. Don't worry, though, I haven't forgotten about you! Yes, you! The one that likes OOP! I added a `Color`
class inside a new `color_class.py` module just for you!

### The package is still in development!
If you spot any issues, please don't hesitate to contact me.

### **Python version: 3.10 or above**

### **Installation**
The only dependency is numpy (1.21.3 or later). From the project folder, `pip install -e .` installs the package
in editable mode: other projects import it from this folder, and changes take effect without a new install. The
notebooks don't need it: the ones that use the package add the project folder to the import path themselves.

### **License**
MIT, see the `LICENSE` file. The ICC profile for CMYK, `FOGRA39L_coated.icc`, comes from the
[colorprofiles](https://ctan.org/tex-archive/support/colorprofiles) package of CTAN, under the zlib license (the file beside
it in `color_utilities/data/profiles`). It's made from the characterisation data FOGRA39 by [Fogra](https://www.fogra.org),
which doesn't endorse it. The notebooks quote and link material by others, which stays under its own terms.

The Jupyter notebook `notebooks/notes.ipynb`, called "the notes" in this file, keeps reference material,
alternative values and formulas, and older versions of functions. It isn't part of the package (see
[The notes](#the-notes)).

##### I'm using VSCode for the development. Along with it, I'm using the extension `better comments` with ID aaron-bond.better-comments
Install it if you want to be able to view all comments color coded and use the settings at the bottom of this file.


### **Which color space to use**
Most work only needs sRGB colors, the hex and R, G, B values of screens and the web, and the functions for them:
generating colors, schemes and gradients, and changing the hue, saturation and brightness. The other spaces are
for special cases when those aren't enough. The words in *italics* are explained in the vocabulary below.

#### *Color spaces*
**The sRGB color and other ways to describe it**
* **sRGB**: the standard color space of screens. Web pages, phones, most monitors and most image files (JPEG, PNG)
  use it. Hex strings and 8-bit R, G, B values are sRGB unless they're said to be in another color space.
* **HSL and HSV** (and **HLS**, HSL with its values in another order): an sRGB color described by
  its *hue*, its *saturation* and its *lightness* (HSL) or *value* (HSV). Color pickers in design and
  drawing programs use them. The scheme, saturation and brightness functions can work in them (`ColorModel`).
* **HSI**: like HSV, but its brightness (the *intensity*) is the average of R, G and B. Mostly used
  in computer vision and image analysis.
* **HSP**: like HSV, but its brightness weighs the colors the way the eye does (*perceived brightness*):
  green looks brightest and blue darkest. Used to tell how bright a color looks.
* **HCL** and **IHLS**: two research models, only for image analysis. HCL (hue, chroma and luminance, by Sarifuddin
  and Missaoui, 2005) was made for searching images and videos by their colors, and IHLS (an improved HLS, by Hanbury
  and Serra, 2002) for calculating with the hues and saturations of an image's pixels. They aren't meant for choosing
  or changing colors, so they're in a module of their own, `research_models`. For the hue, chroma and lightness people
  see, use LCh(ab) or OkLCh below.
* **CMYK**: the amounts of cyan, magenta, yellow and black (key) ink, for printing. How much a
  color needs depends on the printer, the inks and the paper, which an *ICC profile* describes. The
  library has one for European offset printing on coated paper, and takes those of other presses
  (see [Printed colors](#printed-colors)).
  There are also simple formulas that estimate the inks without a profile.

**Other RGB color spaces** (the `color_space` argument, see `ColorSpace`)
* **Display P3**: more saturated colors than sRGB. Apple's devices and other wide-gamut screens use it.
* **Adobe RGB**: more saturated colors than sRGB, made to hold most colors printers can print. Used
  in photography and in preparing images for print.
* **ProPhoto RGB**: a very large color space by Kodak, for editing photos without losing colors.
* **Rec. 709**: HD television and video. **Rec. 2020**: Ultra HD (4K and 8K) television.
  **Rec. 2100**: *HDR* television and video.
* **DCI-P3**: digital cinema projection.
* **ACES**: the film industry's system for passing footage between cameras, visual effects and
  editing without losing colors.
* **Camera color spaces** (ARRI, Sony, RED, Panasonic, Canon, ...): footage as it comes out of
  professional cameras, before it's color graded.
* **scRGB**: sRGB extended past its limits, with values below 0 for more saturated colors and above
  1 for brighter ones. Windows uses it to put together the screen in HDR mode.
* **Y'CbCr**: a color as its brightness (*luma*) and two color differences. Video files, digital
  television and JPEG images store their colors this way. It isn't a different set of colors: it's
  the R, G, B values of an RGB color space (sRGB in a JPEG) written in another form, and it's turned
  back into R, G, B for the screen. The form lets files keep less color detail than brightness detail,
  which the eye notices less. That's why a TV's or a computer's "RGB or YCbCr" setting should show
  the same colors either way. The differences you might see: with YCbCr 4:2:2 or 4:2:0, fine colored
  details such as small colored text can look a little blurred. Video also often uses a narrower
  range of codes (16 to 235 at 8 bits instead of 0 to 255), and if the device and the TV disagree on
  the range, blacks look gray and washed out, or dark details turn black.

**Color spaces that don't depend on a device**
* **XYZ** (CIE 1931): a color as its three *tristimulus values*. Every color a person can see has
  XYZ values, whatever device shows it, so conversions between color spaces go through XYZ, and
  color measuring instruments report it. Y is the *luminance*.
* **Yxy**: XYZ split into the luminance Y and the *chromaticity* x, y. Standards use x, y to give the
  *white points* and the *primaries* of screens, and the horseshoe-shaped chromaticity diagram is drawn with them.
* **L\*a\*b\* (CIELAB)**: CIE 1976, the *lightness* L\* with a\* (green to red) and b\* (blue to yellow),
  spaced so that equal distances look about equally different. Printing, paint, textiles and other
  industries use it to measure color differences (*delta E*), and ICC profiles and Photoshop's Lab mode use it too.
* **LCh(ab)**: L\*a\*b\* in *polar form*: the lightness, the *chroma* and the *hue*. Used to change
  a color's colorfulness or hue without changing its lightness.
* **L\*u\*v\* (CIELUV)** and **LCh(uv)**: the other CIE 1976 color space and its polar form, built on another
  chromaticity diagram (u', v'). Used in computer graphics and other work with colored lights.
* **Oklab** and **OkLCh**: a newer color space (Ottosson, 2020) and its polar form, more even than L\*a\*b\*,
  especially in hue and in the blues. CSS mixes colors and makes gradients in it, and fits colors into a screen's
  *gamut* with it. Here, colors can be converted to it (`RGB_to_Oklab`, `RGB_to_OkLCh`) and mixed in it (`MixSpace`),
  and `get_DeltaE_OK`, `get_max_chroma` and the gamut mapping use it.

#### *Vocabulary*
* **Color space**: a way to describe colors with numbers, usually three. The same color has different numbers in
  different color spaces.
* **Hue**: which color it is: red, orange, yellow, green, blue, purple. It's given as an angle around a color
  circle, 0 to 360 degrees.
* **Saturation** and **chroma**: how strong a color is, from gray to its most vivid. Chroma is the colorfulness
  itself, and saturation is the colorfulness compared with how light the color is.
* **Lightness**: how light or dark a color looks, from black to white. L\* is the CIE's lightness: 0 for black
  and 100 for white, spaced about the way people see lightness.
* **Polar form**: a way to give the same color with other numbers. L\*a\*b\* says how far a color is toward red
  or green and toward yellow or blue, like a position on a grid. The polar form gives the distance from gray (the
  chroma) and the direction around the color circle (the hue), like a compass direction and a distance on a map.
* **Tristimulus values**: the eye has three kinds of color receptors, so any color can be matched by
  mixing three lights in the right amounts. Those amounts are the color's tristimulus values. The
  CIE's three lights are imaginary ones, chosen so that the amounts are never negative for a real
  color, and their amounts are X, Y and Z.
* **Luminance** and **luma**: the luminance (Y) is how much light a color gives, weighted the way
  the eye sees it. Luma (Y') is a similar sum of the *encoded* R, G, B values, which video uses.
* **Chromaticity**: the color without its brightness: the same chromaticity can be dark or bright.
  It's given as x, y (CIE 1931) or u', v' (CIE 1976), a point on a chromaticity diagram.
* **Primaries**: the red, green and blue an RGB color space mixes all its colors from. Primaries
  farther apart give more saturated colors.
* **Gamut**: all the colors a color space or a device can show. A color from a larger color space
  can fall outside it, and `Gamut` decides whether it's clipped, kept as it is or mapped into it.
* **Encoded and linear values**: the R, G, B values in files and hex strings are encoded with a
  *transfer function* (a gamma curve), which gives more of the values to the dark tones, where the eye
  notices small steps more. Linear values are proportional to the light. Mixing light, the conversion
  matrices and the luminance need linear values; the `transfer_functions` package converts between the two.
* **Transfer function**: the curve that encodes linear values and decodes them back. Each RGB color
  space has its own.
* **Illuminant** and **white point**: the light a color is seen under, and the white of a color space.
  D65 (average daylight) is the white of sRGB, the web and television; D50 (a warmer daylight) is the
  white of print and ICC profiles.
* **Chromatic adaptation**: the eye adjusts to the light around it, so white paper looks white both
  in daylight and under a lamp. A chromatic adaptation converts a color from one illuminant to another
  in the same way (`Adaptation`).
* **Observer**: the CIE measured how real people, the observers, match colors, and averaged the results into a
  "standard observer", a model of normal color vision. The 2° observer (1931) is for small spots of color seen
  in the center of vision, and the 10° observer (1964) for larger areas. RGB color spaces use the 2° observer.
* **Delta E**: the difference between two colors, 0 for the same color. About 2 in `get_DeltaE2000`
  and about 0.02 in `get_DeltaE_OK` is just big enough to see. `colorimetry` has the older formulas too, and each
  one gives other values, so only differences of the same formula can be compared.
* **HDR** (high dynamic range): video with much brighter highlights than standard video. The PQ curve
  gives absolute brightness up to 10000 cd/m^2, and the HLG curve gives brightness relative to the screen.
* **ICC profile**: a file that says what the colors of a device look like: a screen, a printer, or a press with its
  inks and paper. Programs use the profiles of two devices to show the same color on both.
* **Rendering intent**: what happens to the colors that a device can't show (`ICCRenderingIntent`).
* **Black point compensation**: making the black of one device the black of the other, so the details in the shadows
  stay. The black of a press is a dark gray compared with the black of a screen.
* **Soft proof**: a print simulated on a screen (`simulate_print`).

### **What to import**
The top level has what most work needs: the functions of `rgb`, `hue_models`, `cmyk`, `perceptual`, `measure`, `adjust`,
`mixing`, `schemes`, `blur` and `lut`, with `convert`, the options, the types, `settings` and `Color`. The advanced functions and the data are
one import away:
```python
import color_utilities as cu                              # Or: from color_utilities import *
from color_utilities import colorimetry, transfer_functions as tf, video
from color_utilities.data.illuminants import ILLUMINANTS

cu.saturate("ff8040", value=20)
colorimetry.RGB_to_XYZ("ff8040")
tf.SLog3((0.5, 0.5, 0.5), decode=True)
video.RGB_to_YCbCr("ff8040")
```
`import *` doesn't give the names of the packages themselves, but `cu.colorimetry` works without another import.

### **Start with `options` and `types`**
Every option of the functions is an enum member. The enums are in the `options` module, and each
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
* `allow_nan`: whether an array of many colors can hold NaN, as some HDR images do. It can't by default.
* `threads`: how many threads convert an array of many colors, 1 by default. 4 threads convert a photo about twice as
  fast.

### **Many colors at once**
Nearly all functions that convert, change, compare or measure colors also take numpy arrays of many
colors, such as images. That's usually 30 to 140 times faster than calling them for each color, with
the same results. Non-numpy calculation is still faster for up to ~30 colors. Only the color
schemes, `get_gradient` and the `Color` class take single colors.
```python
import numpy
from PIL import Image                                          # pip install pillow
from color_utilities import HueOut, RGB_to_Hex, RGB_to_HSL, RGBOut, saturate
from color_utilities.colorimetry import simulate_print

photo = numpy.asarray(Image.open("notebooks/img/Venice.jpg"))  # uint8, with the shape (667, 1000, 3)
HSL = RGB_to_HSL(photo, output=HueOut.NORMALIZED)              # An array of floats with the same shape
hexes = RGB_to_Hex(photo)                                      # An array of strings: (667, 1000)
vivid = saturate(photo, value=20, output=RGBOut.ROUND)         # uint8 again
printed = simulate_print(vivid)                                # How the vivid photo looks on paper
Image.fromarray(printed).save("printed.png")
```
* The last axis holds the values of each color. An array with only one axis is a single color.
* Arrays of ints hold code values and arrays of floats values in range 0-1, as for a single color. The `depth` isn't taken
  from the type of the array: a 16-bit image needs `depth=16`.
* Ints of C, M, Y, K are percentages. The CMYK images of Pillow have values in range 0-255, so they need to be divided
  first: `CMYK_to_RGB(image / 255)`.
* Rounded R, G, B values come back in the smallest type that holds the depth, such as `uint8`. Calculating with them can
  overflow: 200 + 100 is 44 in `uint8`. Float results are `float32` if the array is, and `float64` otherwise.
* The transfer functions don't clamp, and these types can't hold a value outside the range of the depth. `RGBOut.ROUND`
  raises an error for it, as the hex formats do. `NORMALIZED` and `DIRECT` keep it.
* `Gamut.MAP` takes longer the more colors are outside the gamut. With many of them, `GamutMapping.RAY_TRACE` is about
  3 times and `EDGE_SEEKER` about 5 times faster than the default `BINARY_SEARCH`.
* The functions of two colors, such as `interpolate_color` and `get_DeltaE2000`, take two arrays of the same shape or an
  array and a single color: `get_DeltaE2000(image, (50, 0, 0))` compares each color of the image with one gray.
* `adjust`, `mixing` and `get_complementary_color` give hex strings by default, also for an array. Images need
  `output=RGBOut.ROUND`.
* `get_mean_color` gives one color for a whole array.
* The functions of `blur` need a whole image, with the shape (rows, columns, 3), since they mix pixels with their neighbors.
* Images with transparency only work in `composite_colors` and `interpolate_color_with_alpha`. The other functions need
  `image[..., :3]`.
* `get_max_chroma` takes the lightness and the hue as two arrays, or as an array and a number.
* For only a few colors, calling a function for each one is faster.

The notebook [`printing.ipynb`](#printed-colors-the-notebook) shows more with a photo: its inks, its print and the colors
that can't be printed.

### **Printed colors**
`RGB_to_CMYK` gives the inks for a color, and `simulate_print` shows what they look like on paper. Both need to know the
press, which its ICC profile describes:
```python
from color_utilities import CMYK_to_RGB, Color, RGB_to_CMYK, RGBOut

RGB_to_CMYK("c86432")                            # (4, 64, 83, 19), with the library's own profile
CMYK_to_RGB(0, 97, 99, 0, output=RGBOut.HEX)     # "e41b17", the red that these inks print

color = Color("0000ff")
printed = color.simulate_print()                 # "#3c4492": presses can't print the blue of a screen
color.get_DeltaE2000(printed)                    # 15.8, far from the input color
```
* **The library's own profile** is for European offset printing on coated paper (FOGRA39). It's used when no `profile`
  is given.
* **Other presses and papers**, such as SWOP in the US, newspapers and office printers, need their own. Printing companies
  give the ones of their presses, and many programs install some. Windows keeps them in
  `C:/Windows/System32/spool/drivers/color`: `RGB_to_CMYK("c86432", profile="C:/Windows/.../USWebCoatedSWOP.icc")`.
  `get_profile_info` of `colorimetry` tells what a profile is for.
* **Colors that can't be printed**, such as the blue above, get the nearest ones that the profile has. `is_printable` of
  `colorimetry` finds them. The other way round, some printed colors, such as pure cyan, are outside sRGB: the `gamut`
  argument of `CMYK_to_RGB` says whether they're clipped (the default), kept or mapped.
* **Photoshop** gives almost the same values with the same profile and settings (the notebook shows both). With another
  profile, the inks differ, even for the same kind of press: each one divides a color between the black and the other inks
  in its own way.
* **A real print** also depends on the press that day, the light and the screen it's compared with. A profile describes
  a press that follows its standard.

The notebook [`printing.ipynb`](#printed-colors-the-notebook) shows all of this with colors.

### **RGB <-> XYZ matrices are calculated**
By default, every RGB color space's matrix is calculated from its primaries and white point at full
precision, the way CSS Color 4's sRGB matrix is. `settings.matrix_source` can calculate it with the
illuminant table's white instead, or use the matrices printed in the standards (`published_matrices` in
`COLOR_SPACES`). Those are rounded, often to 4 decimals, so results with the calculated matrices can
differ slightly from tools that use the printed ones:
* Up to about 2e-4 in XYZ (0-1 scale), a dE*ab under 0.06 for the common spaces
* In 8-bit output, a few percent of colors change by 1 code (up to 3 near black in spaces with a pure
  power curve, such as Adobe RGB)
* The differences don't build up over a chain of conversions: each XYZ -> RGB matrix is the exact inverse
  of its RGB -> XYZ matrix, so a chain that returns to its first color space gives the starting color
  back. Rounding to 8 bits at every step does drift, with any matrices.

In return, two color spaces with the same primaries (sRGB and Rec. 709) always give the same XYZ.

With `PUBLISHED`, `RGB_to_RGB` also uses the matrices some documents print from one RGB color space
to another (the `to_color_spaces` matrices in `COLOR_SPACES`): ITU-R BT.2087 and BT.2407 between Rec. 709 and
Rec. 2020, the ACES specifications between ACES2065-1 and AP1, and ARRI's, DJI's, Panasonic's and
RED's for their cameras. sRGB in the ICC D50 white (`Illuminant.ICC_D50`, the default of `RGB_to_Lab`)
uses the ICC's printed sRGB -> XYZ matrix for ICC profiles. A printed matrix keeps the chromatic
adaptation its document chose.


## **Contents**


### **tests**
A `unittest` suite with one file per module, such as `tests/test_mixing.py`, and the test data in
`tests/constants.py`. Run it from the project folder with `python -m unittest`, or only one file with
`python -m unittest tests.test_mixing`. Every public function has tests. GitHub runs them on every push, on Python 3.10
to 3.15 (`.github/workflows/tests.yml`).

### **`color_utilities` directory**
The modules of the top level come first, then the advanced ones, which are imported by name (see
[What to import](#what-to-import)).
___


### **\_\_init__**
The `__init__` file only imports and exports: it makes the top level described in [What to import](#what-to-import).


### **options**
Contains the enums whose members are the options of the functions.

| Enum | Description |
| - | - |
| `ColorModel` | the ways to describe the colors of an RGB color space (HSL, HLS, HSV, HSP, HSI, IHLS, HCL, approximate CMYK, Y'CbCr), and the inks of a press (CMYK), for `convert`. The functions that work in a color model take RGB, HSL, HSV, HSP or HSI. |
| `ColorSpace` | the RGB color spaces of `COLOR_SPACES`, with their other names as aliases |
| `IndependentSpace` | the color spaces that don't depend on a device (XYZ, Yxy, L*a*b*, LCh(ab), L*u*v*, LCh(uv), Oklab, OkLCh), for `convert` and `Color` |
| `RGBOut`, `HueOut` and `ScaleOut` | the output forms of different color values: **hex**, **rounded**, **normalized** or **direct**. |
| `LStarOut` | the output forms of values with the CIE lightness L* (L*a*b*, LCh(ab), L*u*v*, LCh(uv)): rounded or direct |
| `BrightnessMethod` | the brightness methods of `get_color_brightness` |
| `BrightnessChange` | darken or brighten, for `halve_color` and `change_color_brightness` |
| `MixSpace` | the spaces colors are averaged or mixed in (encoded sRGB, linear sRGB, CIE Lab, Oklab, CIE LCh(ab) or OkLCh) |
| `HueInterpolation` | the ways from one hue to another (shorter, longer, increasing, decreasing), as in CSS Color 4 |
| `CMCWeights` | the weights of `get_DeltaE_CMC`: for whether a difference can be accepted (2:1) or seen (1:1) |
| `LUTInterpolation` | how a color is mixed from the points of a 3D LUT: from 4 (tetrahedral, the default) or from 8 (trilinear) |
| `EdgeMode` | what the blurs take for the pixels beyond the edges of an image: the nearest pixel, a mirror or the other side |
| `Gamut` | what a conversion does with a color outside the RGB range: clip it, keep its values or map it |
| `GamutMapping` | the algorithms `Gamut.MAP` can use: binary search (the default), EdgeSeeker or Ray Trace, as in CSS Color 4 |
| `Negatives` | how the power curves (sRGB, gamma, PQ, ...) encode values below 0: mirror, linear or clamp |
| `CMYKFormula` | the multiplicative or the PostScript/PDF formula for RGB <-> CMYK |
| `ICCRenderingIntent` | what a conversion with an ICC profile does with the colors that the target can't show |
| `YCbCrStandard` | the Y'CbCr standards (BT.601, BT.709, BT.2020, BT.470-6, SMPTE 240M) |
| `Illuminant` | the illuminants and other reference whites |
| `Observer` | the CIE 1931 (2°) and CIE 1964 (10°) standard observers |
| `Adaptation` | chromatic adaptation transforms (Bradford, CAT02, CAT16, ...) |
| `MatrixSource` | where the RGB <-> XYZ matrices come from: calculated with the xy white (the default) or the illuminant table's white, or published |

The default `output` depends only on the kind of result:

| Result | Default |
| --- | --- |
| Colors made by the functions of `adjust`, `mixing` and `schemes` | `HEX` |
| Other RGB colors, and the color models (HSL, HSV, CMYK, Y'CbCr, ...) | `ROUND` |
| XYZ, Yxy, L*a*b*, L*u*v* and their LCh forms, and single numbers such as a brightness or a hue | `DIRECT` |
| Encoded values of the transfer functions | `NORMALIZED` |
| Oklab and OkLCh | no `output`, always unrounded floats |


### **types**
Contains the type aliases of the function signatures, and the named tuple `LUT`.

| type | composition |
| - | - |
| `Triplet` | 3 ints or 3 floats in a tuple or a list
| `TupleTriplet` | 3 ints or 3 floats in a tuple
| `HueTriplet` | a color with a hue: a `TupleTriplet`, or an int hue with 2 floats (`HueOut.HALF_NORMALIZED`)
| `YxyTriplet` | Y, x, y: 3 floats, or an int Y with float x and y (`ScaleOut.ROUND`)
| `CMYKColor` | C, M, Y, K: 4 ints or 4 floats in a tuple
| `AnyColor` | an RGB color as a function takes it: a hex string, 3 separate values, a `Triplet` or a numpy array, either ints in range [0-(2^depth - 1)] or floats in range [0-1]
| `NumericColor` | a color without a hex form (HSL, HSV, XYZ, L*ab, CMYK, ...): separate values, a `Triplet` or a numpy array
| `ColorSeq` | an RGB color as one argument: a hex string, a `Triplet` or a numpy array
| `HexOrTuple` | a hex string or a `TupleTriplet`, as the RGB functions and the transfer functions return them
| `LUT` | the tables of a LUT as numpy arrays (`table_1D` and `table_3D`), the range of their input and the title

A numpy array has one axis for a single color, and more for many colors (see [Many colors at once](#many-colors-at-once)).

#### *Errors*
Every function that takes a color raises the same errors for a wrong one, so not every docstring repeats them:
* `TypeError`: it isn't a hex string or numbers, or it mixes ints and floats where they mean different ranges
* `ValueError`: the number of values is wrong, a value is NaN, infinite or outside its range, or the hex string isn't valid

The other arguments follow the same rule: a wrong type, such as a string instead of an enum member, raises a
`TypeError`, and a value outside its range a `ValueError`. True/False arguments aren't checked: any value counts as
one of the two. The docstrings list the errors that are special to a function. Only the functions of
[`kernels`](#kernels) don't check anything.


### **settings**
Contains `settings`, the library-wide settings object described at the top. Each setting is checked when it's
set, and a `with cu.settings(...)` block keeps its values to its own thread.


### **rgb**
This module consists of the functions for hexadecimal and web safe colors, and for bit depths and ranges:

| Function | Description |
| --- | --- |
| **`RGB_to_WebSafe`** | Converts an 8-bit sRGB color to a web safe color. |
| **`Hex_to_RGB`** & **`RGB_to_Hex`** | Converts a hexadecimal color representation to RGB set of values and vice-versa. |
| **`convert_bit_depth`** | Takes an RGB color in given bit depth and returns it in the desired bit depth. For the result of another function, take its `RGBOut.NORMALIZED` output, so the color is rounded only once. |
| **`convert_range`** | Converts a number in a given range to the same position in a new range. |


### **hue\_models**
This module consists of functions for converting a color between RGB and the hue models, and from one hue model to another.
The pairs without a function of their own, such as HSV and HLS, are for [`convert`](#convert).

| Function | Description |
| --- | --- |
| **`RGB_to_HSL`** & **`HSL_to_RGB`** | Converts an RGB color to its HSL (Hue, Saturation, Lightness) representation and vice-versa. |
| **`RGB_to_HLS`** & **`HLS_to_RGB`** | Converts an RGB color to its HLS (Hue, Lightness, Saturation) representation and vice-versa. These are the values of HSL in another order. |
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
| **`HSV_to_HSI`** & **`HSI_to_HSV`** | Convert HSV color to HSI and vice-versa. |
| **`HSV_to_HSP`** & **`HSP_to_HSV`** | Convert HSV color to HSP and vice-versa. |
| **`HSL_to_HSI`** & **`HSI_to_HSL`** | Convert HSL color to HSI and vice-versa. |
| **`HSL_to_HSP`** & **`HSP_to_HSL`** | Convert HSL color to HSP and vice-versa. |
| **`HSI_to_HSP`** & **`HSP_to_HSI`** | Convert HSI color to HSP and vice-versa. |


### **cmyk**
This module consists of the following functions:

#### **`RGB_to_CMYK`** & **`CMYK_to_RGB`**
Converts an RGB color in any color space to the inks that print it and vice-versa, with the ICC profile of the press
(`profile`: the path of an .icc or .icm file, or its contents, by default the library's own, see
[Printed colors](#printed-colors)). `intent` says what happens to the colors that can't be printed (`ICCRenderingIntent`),
and `black_point_compensation` keeps the details in the shadows, as in Adobe's applications. `gamut` is for the printed
colors outside the RGB color space.

#### **`RGB_to_CMYK_approx`** & **`CMYK_to_RGB_approx`**
Converts an RGB color to its approximate CMYK (Cyan, Magenta, Yellow, Key) representation and vice-versa, with the
multiplicative or the PostScript/PDF formula. These are device CMYK formulas without color management, so
the results differ from those of `RGB_to_CMYK` and of applications like Adobe Photoshop, which convert through an ICC
profile.


### **perceptual**
This module gives the top level the functions of `colorimetry` that design work needs most: `RGB_to_Lab`, `Lab_to_RGB`,
`RGB_to_Oklab`, `Oklab_to_RGB`, `RGB_to_OkLCh`, `OkLCh_to_RGB`, `get_DeltaE2000` and `get_DeltaE_OK`. They're
described under `colorimetry`.


### **measure**
This module consists of the functions that measure an RGB color:

| Function | Description |
| --- | --- |
| **`get_color_brightness`** | Takes an RGB color and returns its brightness based on the chosen calculation method. There are 13 methods, CIE L* (perceived lightness) by default. |
| **`get_hue`** | Takes an RGB color and returns its Hue, the same one as in the models of `hue_models`. |


### **adjust**
This module consists of the functions that change one RGB color:

| Function | Description |
| --- | --- |
| **`change_color_brightness`** | Takes an RGB color and brightens/darkens it based on a value and mode (RGB, HSL, HSV, HSP or HSI). |
| **`halve_color`** | Takes an RGB color and makes it darker or brighter by half. The notes keep 2 alternative calculation methods, which may become a "method" parameter in the future. |
| **`saturate`** & **`desaturate`** | Takes an RGB color and saturates/desaturates it based on a value and mode (RGB, HSL, HSV, HSP or HSI). A negative value does the opposite. The RGB mode uses the `saturate()` filter of [Filter Effects](https://www.w3.org/TR/filter-effects-1/#funcdef-filter-saturate). |


### **mixing**
This module consists of the functions that mix RGB colors:

| Function | Description |
| --- | --- |
| **`get_mean_color`** | Takes an unlimited number of colors, each one as a separate argument, and returns the mean (average) color of all, mixed in encoded sRGB (the default), linear sRGB, CIE Lab, Oklab, CIE LCh(ab) or OkLCh (`MixSpace`), as in [CSS Color 4](https://www.w3.org/TR/css-color-4/#interpolation-space). |
| **`interpolate_color`** | Takes two colors and returns a color between them based on a factor from 0 to 1 (0.5 is an equal mix), mixed in the same spaces. In LCh(ab) and OkLCh the mix goes around the color wheel and stays colorful, and `hue_method` picks which way (`HueInterpolation`). |
| **`get_gradient`** | Takes two or more colors and returns a gradient through them, with the desired amount of equally spaced colors between each pair, mixed like in `interpolate_color`. |
| **`interpolate_color_with_alpha`** & **`composite_colors`** | These two take 2 RGBA colors (an RGB color is fully opaque) and return the new RGBA color. `composite_colors` places the first color over the second (W3C Compositing Level 1), and `interpolate_color_with_alpha` mixes the two based on the same factor (CSS Color 4). |


### **schemes**
This module consists of the functions that make a color scheme from an RGB color:

| Function | Description |
| --- | --- |
| **`make_monochrome_scheme`** | Takes an RGB color and returns a desired amount of new colors with the same Hue but varying Saturation and Brightness based on a seed and mode. |
| **`make_spaced_monochrome_scheme`** | Takes an RGB color and returns new colors (4 by default) with the same Hue and lightness values spaced around the input's. The spacing and its random variation can be set. It offers a lot more parameters and is much more flexible than `make_monochrome_scheme` in creating a variety of different schemes. |
| **`make_analogous_scheme`** | Takes an RGB color and returns it with new colors whose hue is the same or 30 degrees away, with random saturation and brightness based on a seed and mode. |
| **`get_complementary_color`** | Takes an RGB color and returns its complementary color. |
| **`make_triadic_scheme`** | Takes an RGB color and returns two new colors forming a triad or a split complementary with the input color. |
| **`make_tetradic_scheme`** | Takes an RGB color and returns three new colors forming a tetrad with the input color. |


### **blur**
Blurs for whole images, as numpy arrays. They average the encoded sRGB values by default, and `space` picks another `MixSpace`
without a hue. Sizes and strengths can differ for the rows and the columns: `blur_box(photo, 3, 25)` blurs mostly sideways.
`notebooks/blurring.ipynb` shows them all on a photo.

| Function | Description |
| --- | --- |
| **`blur_box`** | The mean of a window around each pixel. With `angle`, a thin window gives the blur of a motion. |
| **`blur_gaussian`** | A mean where nearer pixels count more, the usual soft blur ([Filter Effects](https://www.w3.org/TR/filter-effects-1/#feGaussianBlurElement)). It can be turned too. |
| **`blur_disk`** | The mean of a circle or a turned ellipse, like a lens that is out of focus. |
| **`blur_median`** | The middle value of a window, which removes noise and keeps edges. |
| **`blur_bilateral`** | A mean of similar colors, which smooths surfaces and keeps edges. |
| **`blur_kuwahara`** | The mean of the most even quarter of a window, which looks painted. |
| **`blur_zoom`** & **`blur_spin`** | The mean along lines toward a center, or along arcs around it, like a camera that zooms or turns. |


### **lut**
LUTs (lookup tables): colors converted with a table of results, as photo and video programs do. A 1D LUT has a curve for each
of R, G and B, and a 3D LUT the results for evenly spaced colors. A LUT only fits the kind of image that it was made for,
such as the log footage of one camera.
```python
from functools import partial
import numpy
from PIL import Image
from color_utilities import RGBOut, apply_LUT, make_3D_LUT, read_cube_file, write_cube_file
from color_utilities.colorimetry import simulate_print

photo = numpy.asarray(Image.open("notebooks/img/Venice.jpg"))
preview = make_3D_LUT(partial(simulate_print, output=RGBOut.NORMALIZED), title="Print preview")
write_cube_file("print.cube", preview)                              # For other programs
printed = apply_LUT(photo, read_cube_file("print.cube"))            # And from them
```

| Function | Description |
| --- | --- |
| **`read_cube_file`** & **`write_cube_file`** | Read and write .cube files with a 1D table, a 3D table or both, as [Adobe](https://web.archive.org/web/2020/https://wwwimages2.adobe.com/content/dam/acom/en/products/speedgrade/cc/pdfs/cube-lut-specification-1.0.pdf) and DaVinci Resolve describe them. |
| **`apply_LUT`** | Converts an image or a color with a LUT. |
| **`make_3D_LUT`** & **`make_1D_LUT`** | Make a LUT from a function that changes colors, or from one that changes R, G and B alone, such as a transfer function. |


### **convert**
Contains `convert`, which converts a color between any two color forms: a `ColorSpace`, a `ColorModel` or an
`IndependentSpace`. It gives the results of the functions named after the conversions, and also covers the pairs
that have no function of their own.
```python
from color_utilities import ColorModel, ColorSpace, IndependentSpace, RGBOut, YCbCrStandard, convert

convert((20, 100, 62), source=ColorModel.HSL, target=IndependentSpace.LAB)                     # HSL to L*a*b*
convert("ff8040", source=ColorSpace.SRGB, target=ColorSpace.DISPLAY_P3, output=RGBOut.HEX)     # "ef8750"
convert("ff8040", source=ColorSpace.REC_709, target=ColorModel.YCBCR,                          # (145, 87, 186)
        target_options={"standard": YCbCrStandard.BT_709})
```
* `ColorModel.CMYK` stands for the inks of a press, by default the one of the library's own ICC profile. Another one is
  given with `target_options={"profile": "USWebCoatedSWOP.icc"}`. `intent` and `black_point_compensation` work as in `RGB_to_CMYK`.
* A color model describes the R, G, B values of an RGB color space: the one on the other side, or sRGB. The
  `color_space` argument chooses another one.
* Every setting has the default of the named functions: the whites, the output format and the options in
  `source_options` and `target_options`


### **color_class**
Contains `Color`, for working with color objects instead of functions. A color is stored as it was given (R, G,
B values in an RGB color space, or the values of an `IndependentSpace` with its white and observer), with
an alpha, and can't be changed: its methods call the library's functions and return new colors.
```python
from color_utilities import Color, ColorSpace, IndependentSpace, MatrixSource

color = Color("ff8040")                                   # An sRGB color
p3 = color.convert_to(ColorSpace.DISPLAY_P3)              # The same color in Display P3
lab = color.convert_to(IndependentSpace.LAB)              # In L*a*b*, keeping sRGB's D65 white
p3.get_hex(), lab.values, color.get_DeltaE2000(p3)        # "#ef8750", (67.33, 44.13, 55.35), ~0
gradient = color.get_gradient("0000ff", steps=1)          # Colors "#ff8040", "#8040a0" and "#0000ff"
glass = Color.from_HSL(20, 100, 63, alpha=0.5)            # A half-transparent sRGB color from HSL
published = Color("ff8040", settings={"matrix_source": MatrixSource.PUBLISHED})  # Settings of its own
```
* `space`, `values`, `white`, `observer`, `depth` and `options`: the color as it's stored
* `convert_to`: to any `ColorSpace` or `IndependentSpace`, as `convert` does
* `from_HSL`, `from_HLS`, `from_HSV`, `from_HSI`, `from_HSP`, `from_HCL`, `from_IHLS`, `from_CMYK`,
  `from_CMYK_approx`, `from_YCbCr` and `from_DCDM`: new colors from the values of other color models
* `get_RGB`, `get_hex`, `get_HSL`, `get_HLS`, `get_HSV`, `get_HSI`, `get_HSP`, `get_HCL`,
  `get_IHLS`, `get_CMYK_approx`, `get_YCbCr` and `get_WebSafe_color`: an RGB color's values in other forms
* `get_CMYK`: the inks that print any color, with the ICC profile of the press as in `RGB_to_CMYK`, which `from_CMYK`
  takes too
* `simulate_print`: what any color looks like when it's printed, so `color.get_DeltaE2000(color.simulate_print())`
  tells how far the print is from the color itself. `is_printable` tells whether a press can print it.
* The functions for RGB colors, under their own names: `get_color_brightness`, `get_hue`,
  `saturate`, `desaturate`, `change_color_brightness`, `halve_color`, `get_complementary_color`, the five
  `make_..._scheme` functions, `interpolate_color`, `get_gradient`, `get_mean_color`, `composite_colors`,
  `interpolate_color_with_alpha` and `map_into_gamut`. They read the values as sRGB, as the functions do.
* The methods that take other colors take a `Color` (converted to this color's color space), or a
  hex string or values read in this color's color space and bit depth
* For any color: `is_in_gamut`, `get_max_chroma`, `get_Luv_saturation`, `get_DCDM`, `get_DeltaE2000`,
  `get_DeltaE_OK`, and the older `get_DeltaE1994`, `get_DeltaE_CMC` and `get_DeltaE1976`
* `alpha`: given as a 4th value, 8 hex digits or the `alpha` argument. Every method keeps it, the
  mixing methods mix it, and `get_RGB` and `get_hex` add it on request.
* `settings`: the color's own settings, which hold instead of the library's only inside its methods,
  and pass to the colors they return. `change_settings` returns the same color with other ones.


### **Advanced packages and modules**
___


### **colorimetry**
This package contains the conversions between RGB, XYZ, the CIE color spaces and Oklab, the chromatic adaptation,
the matrices of the color spaces, the color differences, the gamuts and the conversions with ICC profiles. All of the functions can be imported from `colorimetry` itself.
The pairs without a function of their own, such as L*a*b* and Oklab, are for [`convert`](#convert).
___
#### **`RGB_to_XYZ`** & **`XYZ_to_RGB`**
Converts an RGB color in any color space to its XYZ representation and vice-versa, for any white,
observer and chromatic adaptation method. Both functions are in the `rgb_xyz` module.
Every `white` argument takes an `Illuminant` member or the X, Y, Z values of another white, such as a measured one:
`white=Illuminant.D50` or `white=(0.9642, 1.0, 0.8249)`.
Many references contradict one-another and there's no really one single official way to do it, which is why
converting an RGB color to XYZ using different converters gives various results (They mostly vary after the
3rd / 4th digit after the decimal point).
Some color spaces' transfer functions take options (such as `EI` for ARRI LogC3): every function with a
`color_space` takes them as a dictionary, `options={"EI": 1600}`, as `Color` does. The `ColorSpace` docstring
lists them.
A color outside the target color space is clipped by default. `gamut=Gamut.KEEP` keeps its values outside 0-1
instead, so float outputs stay exact and round trips through wide color spaces lose nothing. The power curves
(sRGB, gamma, Rec. 709, PQ, ...) then encode values below 0 as their `negatives` option says (`Negatives`).
`gamut=Gamut.MAP` lowers the chroma in OkLCh at the same lightness and hue until the color fits, as CSS Color 4's
gamut mapping does. `mapping` picks its algorithm (`GamutMapping`): CSS's binary search by default, EdgeSeeker or
Ray Trace.
| Function | Module | Description |
| --- | --- | --- |
| **`RGB_to_RGB`** | `rgb_xyz` | Converts an RGB color from one color space to another with one matrix, a printed one with `MatrixSource.PUBLISHED` when a document prints it. |
| **`XYZ_to_Lab`** & **`Lab_to_XYZ`** | `cie` | Converts an XYZ color to its CIE L*ab representation and vice-versa. |
| **`Lab_to_LChab`** & **`LChab_to_Lab`** | `cie` | Converts a CIE L*ab color to CIE LCh(ab) (lightness, chroma, hue angle) and vice-versa (CIE 015:2018). |
| **`XYZ_to_Luv`** & **`Luv_to_XYZ`** | `cie` | Converts an XYZ color to CIE L*u*v* (CIELUV) and vice-versa (CIE 015:2018). |
| **`Luv_to_LChuv`** & **`LChuv_to_Luv`** | `cie` | Converts a CIE L*u*v* color to CIE LCh(uv) (lightness, chroma, hue angle) and vice-versa. |
| **`get_Luv_saturation`** | `cie` | Returns the CIE 1976 u,v saturation (s_uv) of a CIE L*u*v* color. |
| **`XYZ_to_Yxy`** & **`Yxy_to_XYZ`** | `cie` | Converts between XYZ and Yxy colors. |
| **`RGB_to_Lab`** & **`Lab_to_RGB`** | `cie` | Convert an RGB color in any color space to CIE L*ab and vice-versa. |
| **`RGB_to_LChab`** & **`LChab_to_RGB`** | `cie` | Convert an RGB color in any color space to CIE LCh(ab) and vice-versa. |
| **`RGB_to_Luv`** & **`Luv_to_RGB`** | `cie` | Convert an RGB color in any color space to CIE L*u*v* (CIELUV) and vice-versa. |
| **`RGB_to_LChuv`** & **`LChuv_to_RGB`** | `cie` | Convert an RGB color in any color space to CIE LCh(uv) and vice-versa. |
| **`RGB_to_Yxy`** & **`Yxy_to_RGB`** | `cie` | Converts an RGB color in any color space to Yxy and vice-versa. |
| **`XYZ_to_Oklab`** & **`Oklab_to_XYZ`** | `oklab` | Converts an XYZ color to Oklab (Ottosson 2020, with CSS Color 4's matrices) and vice-versa. |
| **`Oklab_to_OkLCh`** & **`OkLCh_to_Oklab`** | `oklab` | Converts an Oklab color to OkLCh (lightness, chroma, hue angle) and vice-versa. |
| **`RGB_to_Oklab`** & **`Oklab_to_RGB`** | `oklab` | Convert an RGB color in any color space to Oklab and vice-versa. |
| **`RGB_to_OkLCh`** & **`OkLCh_to_RGB`** | `oklab` | Convert an RGB color in any color space to OkLCh and vice-versa. |
| **`get_adaptation_matrix`** | `adaptation` | Takes the tristimulus values of the source and target whites and the desired adaptation method and returns an adaptation matrix to be used with X, Y, Z values. |
| **`apply_chromatic_adaptation`** | `adaptation` | Takes an X, Y, Z color and uses `get_adaptation_matrix()` to apply chromatic adaptation to it. |
| **`estimate_10_degrees`** | `adaptation` | Turns an RGB -> XYZ matrix for the 2° observer into an estimate for the 10° observer (ICC White Paper 55). |
| **`get_working_space_matrix`** | `matrices` | Creates a matrix for converting between R, G, B and X, Y, Z colors in various color spaces and for any white. |  
| **`get_conversion_matrix`** | `matrices` | Returns the matrix from one color space's linear R, G, B to another's, which `RGB_to_RGB` uses. |
| **`get_DeltaE2000`** | `difference` | Returns the CIEDE2000 color difference of two CIE L*a*b* colors (CIE 015:2018). |
| **`get_DeltaE1994`**, **`get_DeltaE_CMC`** & **`get_DeltaE1976`** | `difference` | Return the older color differences CIE 1994, CMC(l:c) and CIE 1976 of two CIE L*a*b* colors, for comparing with older results (CIE 015:2018). |
| **`get_DeltaE_OK`** | `difference` | Returns the deltaEOK color difference of two Oklab colors (CSS Color 4). |
| **`is_in_gamut`** | `gamut` | Checks whether an XYZ color is inside the gamut of an RGB color space. |
| **`map_into_gamut`** | `gamut` | Maps R, G, B values outside the gamut (as `Gamut.KEEP` gives them) into it, as `Gamut.MAP` does. |
| **`get_max_chroma`** | `gamut` | Returns the largest OkLCh chroma an RGB color space can show at an OkLCh lightness and hue. |
| **`Lab_to_CMYK`** & **`CMYK_to_Lab`** | `icc` | Converts a CIE L*ab color to the inks that print it and vice-versa, with the ICC profile of the press. |
| **`convert_with_profiles`** | `icc` | Converts a color between any two devices, given by their ICC profiles (RGB, CMYK, gray, up to 15 inks, ...), by a `ColorSpace` or as L*a*b*. |
| **`simulate_print`** | `icc` | Returns what an RGB color looks like when it's printed (a soft proof), with or without the color of the paper and the real black of the press. |
| **`is_printable`** | `icc` | Checks whether a press can print an RGB color, like the gamut warning of Photoshop. |
| **`convert_with_device_link`** | `icc` | Converts a color with a DeviceLink profile, which goes straight from one device to another. |
| **`get_named_colors`** & **`get_named_device_colors`** | `icc` | Return the L*a*b* values and the inks of the colors in a NamedColor profile, such as a book of spot colors, by name. |
| **`get_profile_info`** | `icc` | Returns what an ICC profile is and what it's for: its name, its class, its color space, the names of its inks, ... |
___
#### Common conversions between RGB color spaces
`RGB_to_RGB` converts between any two color spaces of `ColorSpace`, for example:
```python
from color_utilities import ColorSpace
from color_utilities.colorimetry import RGB_to_RGB

RGB_to_RGB("ff8040", source=ColorSpace.SRGB, target=ColorSpace.ADOBE_RGB)         # sRGB to Adobe RGB
RGB_to_RGB(255, 128, 64, source=ColorSpace.ADOBE_RGB, target=ColorSpace.SRGB)     # Adobe RGB to sRGB
RGB_to_RGB("ff8040", source=ColorSpace.SRGB, target=ColorSpace.DISPLAY_P3)        # sRGB to Display P3
RGB_to_RGB(0.2, 0.5, 0.9, source=ColorSpace.REC_709, target=ColorSpace.REC_2020)  # Rec. 709 to Rec. 2020
RGB_to_RGB("ff8040", source=ColorSpace.SRGB, target=ColorSpace.PROPHOTO)          # sRGB to ProPhoto RGB
```


### **video**
This package contains the conversions for video and digital cinema. All of them can be imported from `video` itself.

| Function | Module | Description |
| --- | --- | --- |
| **`RGB_to_YCbCr`** & **`YCbCr_to_RGB`** | `ycbcr` | Converts an R'G'B' color to Y'CbCr (luma and color differences) and vice-versa, for the BT.601, BT.709, BT.2020, BT.470-6 and SMPTE 240M standards, at any bit depth (input and output depths can differ), with legal (video) or full range codes (ITU-T H.273). BT.601 with full range codes at 8 bits is JPEG's Y'CbCr. |
| **`XYZ_to_DCDM`** & **`DCDM_to_XYZ`** | `dcdm` | Converts between XYZ and the DCDM X'Y'Z' codes of digital cinema, with XYZ relative to the 48 cd/m^2 cinema white or in cd/m^2. |


### **research\_models**
This module consists of the conversions between RGB and two hue models of image analysis research. They're only for
that work: for choosing and changing colors, use the models of `hue_models` or OkLCh. The top level doesn't export
them (`from color_utilities import research_models`).

| Function | Description |
| --- | --- |
| **`RGB_to_HCL`** & **`HCL_to_RGB`** | Converts an RGB color to its HCL (Hue, Chroma, Luminance) representation and vice-versa, with the method of Sarifuddin and Missaoui (2005), made for searching images and videos by their colors. This isn't CIE LCh, which some libraries also call HCL. |
| **`RGB_to_IHLS`** & **`IHLS_to_RGB`** | Converts an RGB color to its IHLS (Improved HLS: Hue, Luminance, Saturation) representation and vice-versa, with the method of Hanbury and Serra (2002), made for image processing and analysis. |


### **transfer_functions**
This package contains transfer functions for various color spaces. Encoding/Decoding, EOTF, OETF, CCTF. All functions
convert a color in both directions - to linear and to a given color space. They're in one module per family, and all
of them can be imported from `transfer_functions` itself:

| Module | Functions |
| --- | --- |
| `display` | sRGB, Rec709, Rec2020, SMPTE_240M, gamma_function, linear, scRGB |
| `hdr` | PQ, HLG, DCDM |
| `photo` | ROMM, RIMM, ERIMM, ECI |
| `aces` | ACEScc, ACEScct, ACESproxy |
| `camera` | SLog, SLog2, SLog3, VLog, FLog, NLog, DJI_DLog, ARRI_LogC3, ARRI_LogC4, REDlog, REDlogFilm, Log3G10, Log3G12, Protune, BlackmagicFilmGen5, DaVinciIntermediate, FilmLight_TLog |

All of them take the color (a hex string, or a list/tuple of numbers), `decode`, `depth` and `output` in this order,
and their options by name only: `sRGB("ff8040", True)` decodes, and `ARRI_LogC3(color, EI=1600)` sets an option.

Some of these are used for more than one color space since the calculations are the same (`Rec709` also covers
Rec. 601). gamma_function is used for typical gamma encoding/decoding using the gamma of a given color space and is
being used for multiple color spaces.
The power curves (sRGB, Rec709, Rec2020, PQ, HLG, ROMM, ECI, SMPTE_240M, gamma_function) take values outside 0-1
and a `negatives` option (`Negatives`): mirrored (the default), the linear segment continued, or clamped.
Display curves: `sRGB` can use a pure 2.2 power (`pure_gamma`), and `Rec709` and `Rec2020` the reference display
EOTF of ITU-R BT.1886 (`bt1886`), instead of their usual curves.

These modules also hold the constants of their functions:
* `SRGB_SLOPE`, `SRGB_ENCODED_THRESHOLD` and `SRGB_LINEAR_THRESHOLD` (`display`): the linear segment of the sRGB
  transfer function (IEC 61966-2-1)
* `ROMM_LINEAR_THRESHOLD` (`photo`): the end of the linear segment of the ROMM RGB encoding (also known as `KODAK_E`)
* `REDLOG_BLACK_OFFSET` and `REDLOGFILM_BLACK_OFFSET` (`camera`): the default black offsets of `REDlog` and
  `REDlogFilm`


### **kernels**
The math of the conversions alone, for loops over colors that are already checked. These functions don't check, round or
clamp anything, so they're about 2 to 14 times faster than the public functions of the same names, but a wrong input gives
a wrong result instead of a clear error. For single colors, and for arrays such as images, use the public functions: with
an array, the checks take little of the time. The top level doesn't export the kernels
(`from color_utilities import kernels`).
```python
from color_utilities import kernels

kernels.RGB_to_HSL((1.0, 0.5, 0.25))  # (0.0555..., 1.0, 0.625), with the hue in turns
```
Every color is one tuple, and so are the results, so the result of one function can go straight into the next. A tuple can
also hold an array for each value, such as all R, all G and all B, and then the result does too. The
docstring of the module describes the ranges of the values, how to make a loop between RGB and XYZ even faster, and how to
convert many colors to CMYK.

| Functions | Description |
| --- | --- |
| **`RGB_to_HSL`**, **`HLS`**, **`HSV`**, **`HSI`**, **`HSP`**, their inverses, **`HSV_to_HSL`**, **`HSL_to_HSV`** & **`get_hue`** | The hue models |
| **`RGB_to_HCL`**, **`RGB_to_IHLS`** & their inverses | The research models |
| **`get_ICC_conversion`** | Prepares a conversion with ICC profiles, such as RGB to CMYK, and returns it as a function |
| **`RGB_to_CMYK_approx`**, **`RGB_to_YCbCr`** & their inverses | Approximate CMYK and Y'CbCr |
| **`RGB_to_XYZ`** & **`XYZ_to_RGB`** | RGB of any color space and XYZ |
| **`XYZ_to_Lab`**, **`XYZ_to_Luv`**, **`XYZ_to_Yxy`**, **`Lab_to_LChab`**, **`Luv_to_LChuv`** & their inverses | The CIE color spaces |
| **`XYZ_to_Oklab`**, **`Oklab_to_OkLCh`** & their inverses | Oklab |
| **`apply_matrix`** & **`clip_RGB`** | The product of a 3x3 matrix and 3 values, and the clipping to the RGB range |


### **data**
This package contains the data tables, with the sources in comments. Each one is imported from its module, for example
`from color_utilities.data.illuminants import ILLUMINANTS`. The tables are read-only: assigning to them raises an error.

| Constant | Module | Description |
| --- | --- | --- |
| **`COLOR_SPACES`** | `color_spaces` | A dictionary with the data of various RGB color spaces, each one an `RGBColorSpace` record. |
| **`ILLUMINANTS`** | `illuminants` | A dictionary containing tristimulus values for various illuminants in both observer angles. |
| **`ADAPTATION_MATRICES`** | `adaptation_matrices` | A dictionary with various CATs (Chromatic Adaptation Transforms). |
| **`MAT_D65_10_TO_D50_2`** | `adaptation_matrices` | The ICC White Paper 55 transform from D65/10° to D50/2°, used to estimate 10° values for RGB colors. |
| **`OKLAB_MATRICES`** | `oklab` | A dictionary with the Oklab matrices of CSS Color 4: XYZ to LMS, LMS to Lab and their inverses. |
| **`CIE_E`** & **`CIE_K`** | `constants` | Epsilon and kappa of CIELAB (CIE 015:2018). |
| **`YCBCR_WEIGHTS`** | `constants` | A dictionary with the luma weights (Kr, Kg, Kb) of each `YCbCrStandard` member. |
| **`DEFAULT_CMYK_PROFILE`** | `constants` | The path of the library's own ICC profile for CMYK. |
| **`DATA_ALEXA_LOG_C_CURVE_CONVERSION`** | `arri_logc3` | The parameters of the ARRI LogC3 curve, per firmware version and exposure index. |

The `profiles` folder holds the library's own ICC profile for CMYK, `FOGRA39L_coated.icc`, and its license.

#### *Color spaces*
The `COLOR_SPACES` dictionary is keyed by the members of the `ColorSpace` enum. Each value is an `RGBColorSpace`
record, whose fields have names: `illuminant`, `primaries`, `whitepoint`, `transfer_function`, `transfer_kernel`
(its math alone, see [`kernels`](#kernels)), `published_matrices` and `linear_minimum`. For example, `COLOR_SPACES[ColorSpace.SRGB].primaries.xr` is
0.64. The dictionary contains the following color spaces (other names in parentheses):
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


## **Notebooks**
The Jupyter notebooks in the `notebooks` directory. They aren't part of the package.


### **Printed colors: the notebook**
`printing.ipynb` shows, when its cells are run, how colors look on paper, with color swatches: the inks for a color, the simulated print and its
difference from the input color, which colors can be printed, inks that a screen can't show, a formula against an ICC profile, the color of the paper, the details in the shadows,
L\*a\*b\* colors, other presses and the rendering intents. Then it prints a whole photo with the same settings, and
shows its four inks, and how close a 3D LUT comes to the real conversion. The last part compares the library and its profile with Photoshop and PhotoCraft. The photo needs
Pillow (`pip install pillow`).


### **Blurring images: the notebook**
`blurring.ipynb` shows the blurs of `blur` on a photo: the shape and the strength of each one, blurs in one direction and at an
angle, the color spaces, the edges of the image, removing noise, and the time each one takes. It needs Pillow
(`pip install pillow`).


### **The notes**
The notes aren't part of the library. They're a notebook of the development: reading material, alternative
values according to different standards and formulas, legacy versions of functions and unfinished work, kept
for reference. The package doesn't import or export anything from them. They contain the following:

* General reading material and references for anything color-related
* Luma values for various color spaces (`REC2020_LUMA`, `REC2100_LUMA`) and the Y of the NTSC and sRGB primaries
  (`NTSC_PRIMARIES_Y`, `SRGB_PRIMARIES_Y`)
* A bit depth cheat sheet: pure red at higher bit depths
* Alternative values for the illuminants: `ILLUMINANTS`, `ILLUMINANTS2`, `ILLUMINANTS_CIE`, `ILLUMINANTS_CALCULATED`
  and `ILLUMINANT_VARIANTS` (5-6 different sets of values for both D65 and D50)
* White points of the illuminants in both observer angles: `ILLUM_WHITEPOINTS` and `ILLUMINANT_WHITEPOINTS`
* `T4200K`, `T6800K`, `wp_4200K` and `wp_6800K`: characterization matrices and white points for the 4200K and
  6800K calibration illuminants
* `COLOR_SPACE_MATRICES`: pre-calculated matrices for converting between various color spaces
* `LIGHT_SOURCES`: the chromaticities of various light sources
* `color_space_props`: unfinished data of the color spaces that `COLOR_SPACES` doesn't have
* Older and alternative functions:
    * `get_hue_legacy`: an alternative calculation method for `get_hue()` in `measure`
    * `change_color_brightness_legacy`: an old version of `change_color_brightness()`
    * `darken_color_legacy & brighten_color_legacy`: the two functions `change_color_brightness` was split into before it
      existed
    * `interpolate_HSL_legacy`: an alternative to `interpolate_color` that uses HSL and runs slower
    * `HSL_to_RGB_legacy`: the alternative HSL to RGB formula of Wikipedia's
      [HSL and HSV](https://en.wikipedia.org/wiki/HSL_and_HSV#HSL_to_RGB_alternative) article. Needs speed testing.
    * `convert_to_linear_legacy & convert_linear_to_legacy`: used before the code was refactored to use the
      transfer_functions package
* Alternative formulas, each under the library function it belongs to:
    * `get_Lab_f_rounded`: `XYZ_to_Lab` with the rounded slope 7.787
    * `get_Lab_inverse_f_alternatives`: three other forms of the inverse in `Lab_to_XYZ`
    * `get_RGB_with_numpy`: the matrix product of `XYZ_to_RGB` with numpy
    * `get_YCbCr_with_bit_shifts`: the integer codes of `RGB_to_YCbCr` with bit shifts
    * `get_halved_color_alternatives`: the more literal alternatives of `halve_color`
    * `CMYK_to_RGB_with_dot_gain` and `CMYK_to_RGB_from_16_colors`: `CMYK_to_RGB_approx` with the dot gain of a press and
      with the colors of its full inks, and how little or how much they help
    * `get_ratio_matrix`: the ratio matrix of `get_adaptation_matrix` written out
* Alternative implementations, which give the results of a library function in another, slower way:
    * `get_gradient_alt`: `get_gradient` built from `interpolate_color` calls


### **Initial research**
The research behind the library's first version, `initial_research.ipynb`: how colors work in the digital world,
from color models and bit depth to HSV, CIE XYZ, CIELAB, chromatic adaptation and color schemes, with its sources.
It has its own versions of the functions and doesn't use the library. It needs `opencv-python-headless`, `pandas`,
`scipy`, `seaborn`, `scikit-image` and `matplotlib`.

`make_channel_images.py` makes the notebook's RGB channel images. `--embed` embeds them in the notebook (close it
in the editor first) and `--output <directory>` saves them as PNG files.


## **Better comments extension settings**:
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
