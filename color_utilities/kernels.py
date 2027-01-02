"""The math of the conversions alone, for loops over colors that are already checked

The functions have the names of the public ones, but they don't check, round or clamp anything, \
    and they don't read the settings. A wrong input gives a wrong result or an error that doesn't \
    explain it. The only errors of their own are for values that have no result, such as an \
    overflow in the HCL functions. For single colors, and for arrays such as images, use the public functions: \
    with an array, the checks take little of the time.

### Conventions:
    - Every color is one tuple of floats, in the order of the name: `RGB_to_HSL((R, G, B))`. The \
        results are tuples of unrounded floats too, so the result of one function can go straight \
        into the next. Only `get_hue` returns a single float.
    - A tuple can also hold one numpy array for each value, such as all R, all G and all B. Then so do the \
        results, and `get_hue` returns one array.
    - R, G, B are encoded values in range 0-1
    - The hue models have their hue in turns (0-1, where 1 is 360 degrees) and their other values in range 0-1. \
        So are C, M, Y, K. Y'CbCr is E'Y in range 0-1, and E'CB and E'CR in range -0.5 to 0.5.
    - HCL and IHLS are the exceptions: their hue is in radians, above -pi and up to pi for HCL and \
        from 0 to 2 pi for IHLS. The C and L of HCL are on the scale of R, G, B, but can be above 1.
    - X, Y, Z are on the 0-1 scale, with Y = 1 at the white. `white` is the X, Y, Z of the white with Y = 1, \
        such as a value of `ILLUMINANTS`. `RGB_to_XYZ` and `XYZ_to_RGB` also take an `Illuminant` member.
    - L* is on the 0-100 scale, and the L of Oklab and OkLCh on the 0-1 scale
    - The hues of the LCh spaces are in degrees: 0-360 in the results (360 excluded) and any angle in the arguments
    - Values outside the RGB range come back as they are. `clip_RGB` clips them.
    - The other arguments are the options of the public functions, without defaults. \
        `matrix_source` is the setting of the same name, a `MatrixSource` member.

### Loops over colors of one color space:
    `RGB_to_XYZ` and `XYZ_to_RGB` find the matrix and the transfer function again for every color. A loop that \
        finds them once, as below, takes about 40% less time. `transfer_kernel` encodes linear values without \
        `decode`, and `get_working_space_matrix` gives the matrix from XYZ to RGB with `to_xyz=False`.
    >>> from color_utilities import ColorSpace, Illuminant, Observer, kernels
    >>> from color_utilities.colorimetry import get_working_space_matrix
    >>> from color_utilities.data.color_spaces import COLOR_SPACES
    >>> from color_utilities.data.illuminants import ILLUMINANTS
    >>> decode = COLOR_SPACES[ColorSpace.SRGB].transfer_kernel
    >>> matrix = get_working_space_matrix(ColorSpace.SRGB, Illuminant.D50)
    >>> white = ILLUMINANTS[Observer.DEG_2][Illuminant.D50]
    >>> colors = ((1.0, 0.5, 0.25), (0.2, 0.4, 0.6))
    >>> XYZ = [kernels.apply_matrix(matrix, decode(RGB, decode=True)) for RGB in colors]
    >>> Lab = [kernels.XYZ_to_Lab(values, white) for values in XYZ]

### CMYK and other conversions with ICC profiles:
    `get_ICC_conversion` prepares a conversion and returns it as a function, which takes about half the time of \
        `RGB_to_CMYK`. Each side is the path or the contents of a profile, a `ColorSpace`, or `IndependentSpace.LAB` \
        or `XYZ` with the ICC D50 white. Inks are in range 0-1, L*a*b* has its usual values, and R, G, B can be \
        above 1.
    >>> from color_utilities import ICCRenderingIntent, MatrixSource
    >>> from color_utilities.data.constants import DEFAULT_CMYK_PROFILE
    >>> intent, matrix_source = ICCRenderingIntent.RELATIVE_COLORIMETRIC, MatrixSource.CALCULATED_XY_WHITE
    >>> to_inks = kernels.get_ICC_conversion(ColorSpace.SRGB, DEFAULT_CMYK_PROFILE, intent, True, matrix_source)
    >>> CMYK = [to_inks(RGB) for RGB in colors]
"""
from ._internal.numeric import apply_matrix, clip_RGB
from ._kernels.cie import (Lab_to_LChab, Lab_to_XYZ, LChab_to_Lab, LChuv_to_Luv, Luv_to_LChuv, Luv_to_XYZ,
                           XYZ_to_Lab, XYZ_to_Luv, XYZ_to_Yxy, Yxy_to_XYZ)
from ._kernels.cmyk import CMYK_to_RGB_approx, RGB_to_CMYK_approx
from ._kernels.hue_models import (HLS_to_RGB, HSI_to_RGB, HSL_to_HSV, HSL_to_RGB, HSP_to_RGB, HSV_to_HSL,
                                  HSV_to_RGB, RGB_to_HLS, RGB_to_HSI, RGB_to_HSL, RGB_to_HSP, RGB_to_HSV, get_hue)
from ._kernels.icc_conversions import get_ICC_conversion
from ._kernels.oklab import OkLCh_to_Oklab, Oklab_to_OkLCh, Oklab_to_XYZ, XYZ_to_Oklab
from ._kernels.research_models import HCL_to_RGB, IHLS_to_RGB, RGB_to_HCL, RGB_to_IHLS
from ._kernels.rgb_xyz import RGB_to_XYZ, XYZ_to_RGB
from ._kernels.ycbcr import RGB_to_YCbCr, YCbCr_to_RGB

__all__ = [
    "apply_matrix", "clip_RGB",
    "get_hue", "RGB_to_HSL", "HSL_to_RGB", "RGB_to_HLS", "HLS_to_RGB", "RGB_to_HSV", "HSV_to_RGB",
    "HSV_to_HSL", "HSL_to_HSV", "RGB_to_HSI", "HSI_to_RGB", "RGB_to_HSP", "HSP_to_RGB",
    "RGB_to_HCL", "HCL_to_RGB", "RGB_to_IHLS", "IHLS_to_RGB",
    "get_ICC_conversion", "RGB_to_CMYK_approx", "CMYK_to_RGB_approx", "RGB_to_YCbCr", "YCbCr_to_RGB",
    "RGB_to_XYZ", "XYZ_to_RGB",
    "XYZ_to_Lab", "Lab_to_XYZ", "Lab_to_LChab", "LChab_to_Lab", "XYZ_to_Luv", "Luv_to_XYZ", "Luv_to_LChuv",
    "LChuv_to_Luv", "XYZ_to_Yxy", "Yxy_to_XYZ",
    "XYZ_to_Oklab", "Oklab_to_XYZ", "Oklab_to_OkLCh", "OkLCh_to_Oklab"]
