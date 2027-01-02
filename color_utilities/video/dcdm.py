"""Conversions between XYZ and the DCDM X'Y'Z' codes of digital cinema"""
# pylint: disable=invalid-name, unpacking-non-sequence
from numpy import ndarray

from .._internal import arrays, inputs, outputs
from .._kernels.transfer_functions import hdr as hdr_kernels
from ..options import RGBOut, ScaleOut
from ..types import AnyColor, HexOrTuple, NumericColor, TupleTriplet

__all__ = ["XYZ_to_DCDM", "DCDM_to_XYZ"]


def XYZ_to_DCDM(
    *XYZ: NumericColor,
    big_float: bool = True,
    absolute: bool = False,
    depth: int = 12,
    output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Encodes XYZ values to the DCDM X'Y'Z' values of digital cinema

    DCDM (Digital Cinema Distribution Master) stores CIE 1931 XYZ as it is, with no RGB primaries and no \
        chromatic adaptation: X, Y and Z are each encoded with the DCDM curve, see `transfer_functions.DCDM`.

    ### Args:
        `XYZ` (NumericColor): X, Y, Z as 3 values or a list/tuple containing the same. Relative: as in the other \
            XYZ functions, int(0, 100), float(0, 100) or float(0, 1). Absolute: ints or floats in cd/m^2. \
            A numpy array of many colors, such as an image, gives an array of the same shape.
        `big_float` (bool, optional): Whether relative float XYZ values are in range 0-100. Defaults to True.
        `absolute` (bool, optional): False reads the values as relative, with Y = 100 (or 1) at the reference \
            white of cinema, 48 cd/m^2. True reads them in cd/m^2. Defaults to False.
        `depth` (int): The bit depth of the output codes. Defaults to 12-bit (range 0-4095), the depth \
            DCI requires.
        `output` (RGBOut, optional): The output format, see `RGBOut`, for X', Y', Z' instead of R, G, B. \
            Defaults to RGBOut.ROUND.

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If a value is below 0 or above 52.37 cd/m^2 (relative: above 109.1 or 1.091), the largest \
            value the codes can hold

    ### Returns:
        HexOrTuple | ndarray: X', Y', Z' in the form set by `output`
        >>> XYZ_to_DCDM(100, 100, 100)
        (3960, 3960, 3960)

    ### References:
        - ITU-T H.273, Table 3, value 17, which relates 1 to 48 cd/m^2: https://www.itu.int/rec/T-REC-H.273
        - DCI Digital Cinema System Specification 1.5.1, 3.2.2.2, the 12-bit codes: \
            https://documents.dcimovies.com/DCSS/release/1.5.1/
    """
    if len(XYZ) == 1 and isinstance(XYZ[0], ndarray):
        return arrays.convert_array(
            XYZ_to_DCDM, XYZ[0], big_float=big_float, absolute=absolute, depth=depth, output=output)
    depth = inputs.check_depth(depth)

    # Check values integrity, and get them in cd/m^2
    if absolute:
        X, Y, Z = (i / 1 for i in inputs.check_numbers(XYZ, 3, "X, Y, Z"))    # As floats
    else:
        # Relative values have 1 at the 48 cd/m^2 white
        X, Y, Z = (48 * i for i in inputs.check_XYZ(XYZ, normalized=True, big_float=big_float))
    # The codes leave room above the white: 48 cd/m^2 encodes to 3960 (at 12 bits), and the largest
    # code, 4095, is 52.37 cd/m^2
    inputs.check_limits((X, Y, Z), ((0, 52.37),) * 3, ("X in cd/m^2", "Y in cd/m^2", "Z in cd/m^2"))

    encoded = hdr_kernels.DCDM((X, Y, Z))
    return outputs.return_RGB(encoded, depth=depth, normalized_input=True, clamp=False, output=output)


def DCDM_to_XYZ(
    *encoded: AnyColor,
    absolute: bool = False,
    depth: int = 12,
    output = ScaleOut.DIRECT) -> TupleTriplet | ndarray:
    """### Decodes the DCDM X'Y'Z' values of digital cinema to XYZ values

    DCDM (Digital Cinema Distribution Master) stores CIE 1931 XYZ as it is, with no RGB primaries and no \
        chromatic adaptation: X', Y' and Z' are each decoded with the DCDM curve, see `transfer_functions.DCDM`.

    ### Args:
        `encoded` (AnyColor): The encoded X', Y', Z' as a hex string, 3 values or a list/tuple containing the same: ints are \
            codes in range 0-4095 (at 12 bits), floats are in range 0-1, or a numpy array \
            of many colors, such as an image, which gives an array of the same shape
        `absolute` (bool, optional): False gives relative values, with Y = 100 (or 1) at the reference white of \
            cinema, 48 cd/m^2. True gives them in cd/m^2. Defaults to False.
        `depth` (int): The bit depth of the input codes. Defaults to 12-bit (range 0-4095), the depth \
            DCI requires.
        `output` (ScaleOut, optional): The output format, see `ScaleOut`. Relative values have the scale 0-100. \
            Absolute values are in cd/m^2 for every output: `ROUND` rounds them, `NORMALIZED` and `DIRECT` \
            give them as they are.

    ### Raises:
        TypeError: If a value isn't a number
        ValueError: If a value is outside 0-4095 (at 12 bits) or 0-1

    ### Returns:
        TupleTriplet | ndarray: X, Y, Z. Relative values can pass 100 (or 1): the codes reach 52.37 cd/m^2.

    ### References:
        - ITU-T H.273, Table 3, value 17, which relates 1 to 48 cd/m^2: https://www.itu.int/rec/T-REC-H.273
        - DCI Digital Cinema System Specification 1.5.1, 3.2.2.2, the 12-bit codes: \
            https://documents.dcimovies.com/DCSS/release/1.5.1/
    """
    if len(encoded) == 1 and isinstance(encoded[0], ndarray):
        return arrays.convert_array(
            DCDM_to_XYZ, encoded[0], absolute=absolute, depth=depth, output=output)
    depth = inputs.check_depth(depth)

    # Check values integrity
    encoded = inputs.check_color(encoded, depth=depth, normalized=True)
    # Decode to cd/m^2
    X, Y, Z = hdr_kernels.DCDM(encoded, decode=True)

    if absolute:
        return outputs.return_scale((X, Y, Z), output, scales=1)
    # Relative values have 1 at the 48 cd/m^2 white
    return outputs.return_scale((X / 48, Y / 48, Z / 48), output)
