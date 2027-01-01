"""The reader of ICC profiles: turns the bytes of a profile into named tuples, and refuses damaged ones

It reads everything that ICC.1 (versions 2 and 4) defines for color conversions, for all profile classes and
all color spaces. It doesn't calculate colors: the tables keep the codes of the file, and the named tuples say
what the codes are. The names (tag, transform, CLUT, ...) are those of the specification.

Specification: https://www.color.org/specification/ICC.1-2022-05.pdf. The sections in the comments are its
sections. Version 2 differs in the texts: https://www.color.org/icc_specs2.xalter
"""
# pylint: disable=invalid-name
import struct
import sys
from array import array
from collections.abc import Mapping, Sequence
from functools import lru_cache
from math import isfinite, prod
from os import PathLike, fspath
from os.path import abspath, dirname, join
from types import MappingProxyType
from typing import Final, NamedTuple

# The CMYK profile that the functions use when none is given: offset printing on coated paper, by Fogra's measurements
# FOGRA39. Its origin and license are in the file beside it.
DEFAULT_CMYK_PROFILE: Final[str] = join(
    dirname(dirname(abspath(__file__))), "data", "profiles", "FOGRA39L_coated.icc")

# The number of channels of each color space (7.2.6). From 2CLR to FCLR, the first character is the number.
CHANNELS: Final[Mapping[str, int]] = MappingProxyType(
    {"GRAY": 1, "CMYK": 4} | {space: 3 for space in ("XYZ", "Lab", "Luv", "YCbr", "Yxy", "RGB", "HSV", "HLS", "CMY")}
    | {f"{count:X}CLR": count for count in range(2, 16)})

# The profile classes by their signatures (7.2.5)
PROFILE_CLASSES: Final[Mapping[str, str]] = MappingProxyType({
    "scnr": "Input", "mntr": "Display", "prtr": "Output", "link": "DeviceLink", "spac": "ColorSpace",
    "abst": "Abstract", "nmcl": "NamedColor"})

# The classes of the profiles that say what the colors of a device or a color space look like. The other ones are for
# special conversions.
DEVICE_CLASSES: Final[tuple[str, ...]] = ("Input", "Display", "Output", "ColorSpace")

# The tags with a transform, by their signatures, and whether they go from the device to the connection space.
# The gamut tag tells if a color of the connection space is printable: it has a single output channel.
_TRANSFORM_TAGS: Final[Mapping[str, bool]] = MappingProxyType(
    {f"{direction}{intent}": direction in ("A2B", "D2B")
     for direction, intents in (("A2B", 3), ("B2A", 3), ("D2B", 4), ("B2D", 4)) for intent in range(intents)}
    | {"gamt": False})

# The number of parameters of each function type of a parametric curve (10.18) and of a formula segment (10.16.2.2)
_PARAMETRIC_SIZES: Final[tuple[int, ...]] = (1, 3, 4, 5, 7)
_FORMULA_SIZES: Final[tuple[int, ...]] = (4, 5, 5)


class SampledCurve(NamedTuple):
    """A curve given by its values at evenly spaced inputs from 0 to 1, with straight lines between them"""
    values: Sequence[int]   # Codes: `maximum` stands for 1
    maximum: int


class ParametricCurve(NamedTuple):
    """A curve given by one of the 5 formulas of the parametricCurveType, for inputs from 0 to 1"""
    function_type: int
    parameters: tuple[float, ...]   # g, a, b, c, d, e, f, as many as the function type has


class FormulaSegment(NamedTuple):
    """A segment of a `SegmentedCurve` given by one of 3 formulas"""
    function_type: int
    parameters: tuple[float, ...]


class SampledSegment(NamedTuple):
    """A segment of a `SegmentedCurve` given by its values at evenly spaced inputs

    The last one is at the end of the segment. The value at its start is the one that the segment before it ends with.
    """
    values: tuple[float, ...]


class SegmentedCurve(NamedTuple):
    """A curve for inputs of any size, in one or more segments. The first and the last one have no outer end."""
    break_points: tuple[float, ...]     # Where each segment but the last one ends, included in it
    segments: tuple[FormulaSegment | SampledSegment, ...]


Curve = SampledCurve | ParametricCurve | SegmentedCurve


class Matrix(NamedTuple):
    """A matrix, with a row for each output channel, and an offset to add to each output"""
    rows: tuple[tuple[float, ...], ...]
    offsets: tuple[float, ...]


class CLUT(NamedTuple):
    """A multi-dimensional lookup table: the outputs for every combination of evenly spaced inputs from 0 to 1

    The last input channel varies most rapidly in `values`, and the outputs of a grid point follow each other.
    """
    grid_points: tuple[int, ...]    # Of each input channel
    outputs: int
    values: Sequence[int] | Sequence[float]     # Codes: `maximum` stands for 1
    maximum: int                    # 1 for a table of floats


# An element of a transform. A tuple of curves has one for each channel.
Element = tuple[Curve, ...] | Matrix | CLUT


class Transform(NamedTuple):
    """A color transform between the device and the connection space, as elements to apply one after the other

    `type` is the tag type, by its name in the specification. It tells how the L*a*b* and XYZ values of the
    connection space are encoded.
    """
    type: str
    inputs: int
    outputs: int
    elements: tuple[Element, ...]


class NamedColor(NamedTuple):
    """A color of a NamedColor profile"""
    name: str                           # With the prefix and the suffix that all colors of the profile share
    connection_codes: tuple[int, ...]   # 16-bit L*a*b* or XYZ, encoded as in a lut16Type
    device_codes: tuple[int, ...]       # 16-bit, 65535 stands for 1. Empty if the profile doesn't have them.


class ICCProfile(NamedTuple):
    """The contents of an ICC profile that the conversions need

    `color_space` and `connection_space` are signatures without spaces at the end, and keys of `CHANNELS`. In a
    DeviceLink profile, `connection_space` is the color space of the second device.
    """
    version: tuple[int, int]
    profile_class: str                  # A name from `PROFILE_CLASSES`
    color_space: str
    connection_space: str
    rendering_intent: int               # 0 perceptual, 1 media-relative, 2 saturation, 3 ICC-absolute (7.2.15)
    description: str
    copyright: str
    media_white: tuple[float, ...] | None   # X, Y, Z
    transforms: Mapping[str, Transform]     # By the signature of the tag, such as "A2B0"
    curves: tuple[Curve, ...]           # Of the gray, or of the red, green and blue channel, to linear values
    colorants: Matrix | None            # From linear RGB to XYZ
    named_colors: tuple[NamedColor, ...]
    colorant_names: tuple[str, ...]     # The names of the inks, given for the color spaces 2CLR to FCLR


def check_ICC_profile(
    profile: str | PathLike | bytes, classes: Sequence[str] = DEVICE_CLASSES, color_space: str | None = None) -> str | bytes:
    """### Checks that an ICC profile can be read and that it's of the right kind, and returns what identifies it

    ### Args:
        `profile` (str | PathLike | bytes): The path of the profile, or its contents
        `classes` (Sequence[str], optional): The profile classes a function takes, names from `PROFILE_CLASSES`. \
            Defaults to the ones that describe a device or a color space.
        `color_space` (str | None, optional): The only color space a function takes, a key of `CHANNELS`, or None \
            for any. Defaults to None.

    ### Raises:
        TypeError: If `profile` is neither a path nor bytes
        OSError: If the file can't be read
        ValueError: If it isn't an ICC profile, it's damaged or of an unsupported version, or it's of another class \
            or color space

    ### Returns:
        str | bytes: The absolute path or the contents, for `get_ICC_profile`
    """
    if isinstance(profile, (str, PathLike)):
        # The absolute path, since the same relative one is another file after a change of the working directory
        profile = abspath(fspath(profile))
    elif not isinstance(profile, bytes):
        raise TypeError(f"The profile must be a path or bytes, got {type(profile).__name__}!")
    contents = get_ICC_profile(profile)
    if contents.profile_class not in classes:
        raise ValueError(f"The ICC profile {contents.description!r} is of the class {contents.profile_class}, but it "
                         f"must be of the class {' or '.join(classes)}!")
    if color_space not in (None, contents.color_space):
        raise ValueError(f"The ICC profile {contents.description!r} is for {contents.color_space} colors, not for "
                         f"{color_space}!")
    return profile


def get_ICC_profile(profile: str | bytes) -> ICCProfile:
    """### Returns an ICC profile. It's read once and kept, so a file that changes later isn't read again.

    ### Args:
        `profile` (str | bytes): The absolute path of the profile, or its contents

    ### Raises:
        OSError: If the file can't be read
        ValueError: If it isn't an ICC profile, or it's damaged or of an unsupported version
    """
    return read_ICC_profile(profile) if isinstance(profile, bytes) else _read_file(profile)


@lru_cache(maxsize=32)
def _read_file(path: str) -> ICCProfile:
    """Returns the ICC profile in a file"""
    with open(path, "rb") as file:
        data = file.read()
    try:
        return read_ICC_profile(data)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None


@lru_cache(maxsize=32)
def read_ICC_profile(data: bytes) -> ICCProfile:
    """### Reads the bytes of an ICC profile

    Tags that aren't for color conversions are skipped, and so are transforms with elements that the
    specification doesn't define, as 10.16.1 asks.

    ### Raises:
        ValueError: If the bytes aren't an ICC profile, or they're damaged or of an unsupported version
    """
    # 7.2: the header
    if len(data) < 132 or data[36:40] != b"acsp":
        raise ValueError("This isn't an ICC profile!")
    version = (data[8], data[9] >> 4)
    if not 2 <= version[0] <= 4:
        raise ValueError(f"ICC profiles of version {version[0]}.{version[1]} aren't supported, only versions 2 to 4!")
    class_signature, color_space, connection_space = (_read_text(data[i:i + 4]).rstrip() for i in (12, 16, 20))
    if class_signature not in PROFILE_CLASSES:
        raise ValueError(f"The ICC profile has an unknown class: {class_signature!r}!")
    allowed = CHANNELS if class_signature == "link" else ("XYZ", "Lab")
    if color_space not in CHANNELS or connection_space not in allowed:
        raise ValueError(f"The ICC profile has an unknown color space: {color_space!r} to {connection_space!r}!")
    # Only the 16 lower bits hold the intent. It's a suggestion, so an undefined one counts as the perceptual one
    # instead of making the profile unusable.
    rendering_intent = int.from_bytes(data[66:68], "big")
    if rendering_intent > 3:
        rendering_intent = 0

    tags = _read_tag_table(data)
    transforms = {}
    for signature, is_from_device in _TRANSFORM_TAGS.items():
        if signature in tags:
            transform = _read_tag(signature, tags[signature], _read_transform)
            sides = (CHANNELS[color_space], CHANNELS[connection_space])
            channels = (sides[1], 1) if signature == "gamt" else sides if is_from_device else sides[::-1]
            if transform is None:
                continue
            if (transform.inputs, transform.outputs) != channels:
                raise ValueError(
                    f"The {signature!r} tag of the ICC profile doesn't have the channels of its color spaces!")
            transforms[signature] = transform

    curves, colorants = _read_curves_and_colorants(tags, color_space, connection_space)
    named_colors = _read_tag("ncl2", tags["ncl2"], _read_named_colors) if "ncl2" in tags else ()
    if any(color.device_codes and len(color.device_codes) != CHANNELS[color_space] for color in named_colors):
        raise ValueError("The named colors of the ICC profile don't have the channels of its color space!")
    if not transforms and not curves and not named_colors:
        raise ValueError("The ICC profile has no data to convert colors with!")

    return ICCProfile(
        version=version,
        profile_class=PROFILE_CLASSES[class_signature],
        color_space=color_space,
        connection_space=connection_space,
        rendering_intent=rendering_intent,
        description=_read_localized_text(tags.get("desc", b"")),
        copyright=_read_localized_text(tags.get("cprt", b"")),
        media_white=_read_tag("wtpt", tags["wtpt"], _read_XYZ) if "wtpt" in tags else None,
        transforms=MappingProxyType(transforms),
        curves=curves,
        colorants=colorants,
        named_colors=named_colors,
        colorant_names=_read_tag("clrt", tags["clrt"], _read_colorant_names) if "clrt" in tags else ())


def _read_tag_table(data: bytes) -> dict[str, bytes]:
    """Returns the bytes of every tag by its signature (7.3)"""
    count = int.from_bytes(data[128:132], "big")
    if 132 + 12 * count > len(data):
        raise ValueError("The ICC profile is damaged: its tag table is cut off!")
    tags = {}
    for signature, offset, size in struct.iter_unpack(">4sII", data[132:132 + 12 * count]):
        name = _read_text(signature).rstrip()
        if offset + size > len(data):
            raise ValueError(f"The ICC profile is damaged or cut off: its {name!r} tag ends after the end of the file!")
        # Duplicates aren't allowed. The first one counts.
        tags.setdefault(name, data[offset:offset + size])
    return tags


def _read_tag(signature: str, tag: bytes, read):
    """Returns what the function `read` gets from the bytes of a tag, with a clear error if the tag is damaged

    `struct` raises an error for reading beyond the end of the tag, so the functions that read don't check it."""
    try:
        return read(tag)
    except (struct.error, ValueError) as error:
        reason = "it's cut off" if isinstance(error, struct.error) else error
        raise ValueError(f"The {signature!r} tag of the ICC profile is damaged: {reason}!") from None


def _read_text(field: bytes) -> str:
    """Returns the ASCII text of a field, up to the first null"""
    return field.partition(b"\0")[0].decode("latin-1")


def _read_localized_text(tag: bytes) -> str:
    """Returns the text of a description or copyright tag, in English if it has several languages

    A tag that isn't there or can't be read gives "": the texts don't affect the colors."""
    if tag[:4] == b"text":
        return _read_text(tag[8:]).rstrip()
    if tag[:4] == b"desc":  # textDescriptionType of version 2
        return _read_text(tag[12:12 + int.from_bytes(tag[8:12], "big")]).rstrip()
    if tag[:4] != b"mluc":
        return ""
    # 10.15: multiLocalizedUnicodeType
    try:
        count, size = struct.unpack_from(">II", tag, 8)
        records = [struct.unpack_from(">2s2sII", tag, 16 + size * i) for i in range(min(count, len(tag) // 12))]
    except struct.error:
        return ""
    if not records:
        return ""
    # max gives the first of equals, so the first record if none is in English
    _, _, length, offset = max(records, key=lambda record: (record[0] == b"en") + (record[:2] == (b"en", b"US")))
    return tag[offset:offset + length].decode("utf-16-be", errors="replace").rstrip("\0").rstrip()


def _read_XYZ(tag: bytes) -> tuple[float, ...]:
    """Returns the X, Y, Z of a tag (10.31, XYZType)"""
    if tag[:4] != b"XYZ ":
        raise ValueError("it isn't an XYZ color")
    return _read_fixed(tag, 8, 3)


def _read_fixed(data: bytes, offset: int, count: int) -> tuple[float, ...]:
    """Returns numbers stored as s15Fixed16Number, 32-bit fixed point (4.6)"""
    return tuple(value / 65536 for value in struct.unpack_from(f">{count}i", data, offset))


def _read_floats(data: bytes, offset: int, count: int) -> tuple[float, ...]:
    """Returns numbers stored as float32Number (4.3)"""
    values = struct.unpack_from(f">{count}f", data, offset)
    if not all(map(isfinite, values)):
        raise ValueError("it has values that aren't finite numbers")
    return values


def _read_codes(data: bytes, offset: int, count: int, precision: int) -> Sequence[int]:
    """Returns codes of 1 or 2 bytes, without making a Python number of each: a CLUT can have millions"""
    codes = data[offset:offset + count * precision]
    if len(codes) != count * precision:
        raise struct.error("the codes end after the end of the tag")
    if precision == 1:
        return codes
    values = array("H", codes)
    if sys.byteorder == "little":
        values.byteswap()
    return values


def _read_curve(data: bytes, offset: int) -> tuple[SampledCurve | ParametricCurve, int]:
    """Returns the curve that starts at an offset (10.6, curveType, or 10.18, parametricCurveType), and the
    offset of its end"""
    signature = data[offset:offset + 4]
    if signature == b"curv":
        count, = struct.unpack_from(">I", data, offset + 8)
        end = offset + 12 + 2 * count
        if count == 0:  # The identity
            return ParametricCurve(0, (1.0,)), end
        if count == 1:  # A gamma, as u8Fixed8Number
            return ParametricCurve(0, (struct.unpack_from(">H", data, offset + 12)[0] / 256,)), end
        return SampledCurve(_read_codes(data, offset + 12, count, 2), 65535), end
    if signature == b"para":
        function_type, = struct.unpack_from(">H", data, offset + 8)
        if function_type >= len(_PARAMETRIC_SIZES):
            raise ValueError(f"it has a parametric curve of the unknown type {function_type}")
        count = _PARAMETRIC_SIZES[function_type]
        return ParametricCurve(function_type, _read_fixed(data, offset + 12, count)), offset + 12 + 4 * count
    raise ValueError("it has a curve of an unknown type" if len(signature) == 4 else "it's cut off")


def _read_curves_and_colorants(
    tags: dict[str, bytes], color_space: str, connection_space: str) -> tuple[tuple[Curve, ...], Matrix | None]:
    """Returns the curves of a gray profile, or the curves and the colorants of a three-component matrix-based
    one (8.3.3), and nothing for the others"""
    def read_curve(tag: bytes) -> Curve:
        return _read_curve(tag, 0)[0]

    if color_space == "GRAY" and "kTRC" in tags:
        return (_read_tag("kTRC", tags["kTRC"], read_curve),), None
    # F.3: only the XYZ connection space can be used with this model
    names = [f"{channel}{kind}" for kind in ("TRC", "XYZ") for channel in "rgb"]
    if CHANNELS[color_space] != 3 or connection_space != "XYZ" or not all(name in tags for name in names):
        return (), None
    curves = tuple(_read_tag(name, tags[name], read_curve) for name in names[:3])
    # Each tag is a column of the matrix
    columns = [_read_tag(name, tags[name], _read_XYZ) for name in names[3:]]
    return curves, Matrix(tuple(zip(*columns)), (0.0, 0.0, 0.0))


def _read_transform(tag: bytes) -> Transform | None:
    """Returns the transform of a tag of any type, or None if it has elements the specification doesn't define"""
    signature = tag[:4]
    if signature in (b"mft1", b"mft2"):
        transform = _read_lut(tag, 1 if signature == b"mft1" else 2)
    elif signature in (b"mAB ", b"mBA "):
        transform = _read_lut_with_offsets(tag)
    elif signature == b"mpet":
        transform = _read_multi_process_elements(tag)
    else:
        raise ValueError("its type isn't one of a transform")
    if transform is not None:
        _check_channels(transform)
    return transform


def _check_channels(transform: Transform) -> None:
    """Checks that every element takes as many channels as the one before it gives"""
    channels = transform.inputs
    for element in transform.elements:
        if isinstance(element, Matrix):
            inputs, outputs = len(element.rows[0]), len(element.rows)
        elif isinstance(element, CLUT):
            inputs, outputs = len(element.grid_points), element.outputs
        else:
            inputs = outputs = len(element)
        if inputs != channels:
            raise ValueError("the channels of its elements don't match")
        channels = outputs
    if channels != transform.outputs:
        raise ValueError("the channels of its elements don't match")


def _read_CLUT(data: bytes, offset: int, grid_points: tuple[int, ...], outputs: int, precision: int) -> CLUT:
    """Returns the CLUT whose values start at an offset, with codes of 1 or 2 bytes or floats of 4"""
    if min(grid_points, default=0) < 2 or not outputs:
        raise ValueError("it has a table with fewer than 2 grid points in a channel")
    count = prod(grid_points) * outputs
    if offset + count * precision > len(data):
        raise struct.error("the table ends after the end of the tag")
    if precision == 4:
        return CLUT(grid_points, outputs, _read_floats(data, offset, count), 1)
    return CLUT(grid_points, outputs, _read_codes(data, offset, count, precision), 255 if precision == 1 else 65535)


def _read_lut(tag: bytes, precision: int) -> Transform:
    """Returns the transform of a lut8Type (10.11) or lut16Type (10.10) tag

    Its elements: a matrix, input curves, a CLUT and output curves. The matrix is there only for 3 inputs, and it's
    the identity unless they're XYZ."""
    inputs, outputs, grid_points = struct.unpack_from(">3B", tag, 8)
    values = _read_fixed(tag, 12, 9)
    maximum, offset, input_size, output_size = 255, 48, 256, 256
    if precision == 2:
        maximum, offset = 65535, 52
        input_size, output_size = struct.unpack_from(">HH", tag, 48)
        if min(input_size, output_size) < 2:
            raise ValueError("it has a curve with fewer than 2 values")

    def read_curves(offset: int, count: int, size: int) -> tuple[SampledCurve, ...]:
        return tuple(SampledCurve(_read_codes(tag, offset + i * size * precision, size, precision), maximum)
                     for i in range(count))

    elements: list[Element] = []
    if inputs == 3 and values != (1, 0, 0, 0, 1, 0, 0, 0, 1):
        elements.append(Matrix((values[:3], values[3:6], values[6:]), (0.0, 0.0, 0.0)))
    elements.append(read_curves(offset, inputs, input_size))
    offset += inputs * input_size * precision
    table = _read_CLUT(tag, offset, (grid_points,) * inputs, outputs, precision)
    elements.append(table)
    elements.append(read_curves(offset + len(table.values) * precision, outputs, output_size))
    return Transform("lut8Type" if precision == 1 else "lut16Type", inputs, outputs, tuple(elements))


def _read_lut_with_offsets(tag: bytes) -> Transform:
    """Returns the transform of a lutAToBType (10.12) or lutBToAType (10.13) tag

    Its elements, all optional: the A curves, a CLUT, the M curves, a matrix and the B curves, or the same
    backwards for lutBToAType."""
    is_from_device = tag[:4] == b"mAB "
    inputs, outputs = struct.unpack_from(">BB", tag, 8)
    b_offset, matrix_offset, m_offset, clut_offset, a_offset = struct.unpack_from(">5I", tag, 12)
    # The A curves are on the device's side, the other curves on the side of the connection space
    device, connection = (inputs, outputs) if is_from_device else (outputs, inputs)

    def read_curves(offset: int, count: int) -> tuple[Curve, ...]:
        curves = []
        for _ in range(count):
            curve, end = _read_curve(tag, offset)
            curves.append(curve)
            offset = (end + 3) // 4 * 4     # Every curve starts at a multiple of 4 bytes
        return tuple(curves)

    elements: list[Element] = []
    if a_offset:
        elements.append(read_curves(a_offset, device))
    if clut_offset:
        grid_points = struct.unpack_from(f">{inputs}B", tag, clut_offset)
        precision, = struct.unpack_from(">B", tag, clut_offset + 16)
        if precision not in (1, 2):
            raise ValueError(f"it has a table with values of {precision} bytes")
        elements.append(_read_CLUT(tag, clut_offset + 20, grid_points, outputs, precision))
    if m_offset:
        elements.append(read_curves(m_offset, connection))
    if matrix_offset:
        values = _read_fixed(tag, matrix_offset, 12)
        elements.append(Matrix((values[:3], values[3:6], values[6:9]), values[9:]))
    if b_offset:
        elements.append(read_curves(b_offset, connection))
    if not elements:
        raise ValueError("it has no elements")
    return Transform("lutAToBType" if is_from_device else "lutBToAType", inputs, outputs,
                     tuple(elements if is_from_device else elements[::-1]))


def _read_multi_process_elements(tag: bytes) -> Transform | None:
    """Returns the transform of a multiProcessElementsType tag (10.16), or None if it has elements the
    specification doesn't define"""
    inputs, outputs, count = struct.unpack_from(">HHI", tag, 8)
    if not count:
        raise ValueError("it has no elements")
    elements: list[Element] = []
    # The sizes in the table aren't used: LittleCMS writes them 8 bytes too small. What an element holds tells its
    # size, and it has to end inside the tag.
    for offset, _ in struct.iter_unpack(">II", _take(tag, 16, 8 * count)):
        data = tag[offset:]
        element_inputs, element_outputs = struct.unpack_from(">HH", data, 8)
        signature = data[:4]
        if signature in (b"bACS", b"eACS"):     # 10.16.2.5: placeholders that change nothing
            continue
        if signature == b"cvst":
            if element_inputs != element_outputs:
                raise ValueError("the channels of its elements don't match")
            positions = struct.iter_unpack(">II", _take(data, 12, 8 * element_inputs))
            elements.append(tuple(_read_segmented_curve(data[start:]) for start, _ in positions))
        elif signature == b"matf":
            if not element_inputs or not element_outputs:
                raise ValueError("it has an empty matrix")
            values = _read_floats(data, 12, (element_inputs + 1) * element_outputs)
            size = element_inputs * element_outputs
            rows = tuple(values[i:i + element_inputs] for i in range(0, size, element_inputs))
            elements.append(Matrix(rows, values[size:]))
        elif signature == b"clut":
            if element_inputs > 16:     # The field has room for 16
                raise ValueError("it has a table with more than 16 inputs")
            grid_points = struct.unpack_from(f">{element_inputs}B", data, 12)
            elements.append(_read_CLUT(data, 28, grid_points, element_outputs, 4))
        else:
            return None
    return Transform("multiProcessElementsType", inputs, outputs, tuple(elements))


def _take(data: bytes, offset: int, size: int) -> bytes:
    """Returns `size` bytes from an offset on"""
    if offset + size > len(data):
        raise struct.error("the bytes end after the end of the tag")
    return data[offset:offset + size]


def _read_segmented_curve(data: bytes) -> SegmentedCurve:
    """Returns a curve of a curve set element (10.16.2.2)"""
    if data[:4] != b"curf":
        raise ValueError("it has a curve of an unknown type")
    count, = struct.unpack_from(">H", data, 8)
    if not count:
        raise ValueError("it has a curve without segments")
    break_points = _read_floats(data, 12, count - 1)
    if any(low > high for low, high in zip(break_points, break_points[1:])):
        raise ValueError("the segments of its curves aren't in order")
    offset = 12 + 4 * (count - 1)
    segments: list[FormulaSegment | SampledSegment] = []
    for index in range(count):
        signature = data[offset:offset + 4]
        if signature == b"parf":
            function_type, = struct.unpack_from(">H", data, offset + 8)
            if function_type >= len(_FORMULA_SIZES):
                raise ValueError(f"it has a curve with a formula of the unknown type {function_type}")
            size = _FORMULA_SIZES[function_type]
            segments.append(FormulaSegment(function_type, _read_floats(data, offset + 12, size)))
        elif signature == b"samf":
            size, = struct.unpack_from(">I", data, offset + 8)
            # The first and the last segment have no outer end, so they can't have evenly spaced samples
            if not size or index in (0, count - 1):
                raise ValueError("it has a curve with samples where they aren't allowed")
            segments.append(SampledSegment(_read_floats(data, offset + 12, size)))
        else:
            raise ValueError("it has a curve segment of an unknown type")
        offset += 12 + 4 * size
    return SegmentedCurve(break_points, tuple(segments))


def _read_named_colors(tag: bytes) -> tuple[NamedColor, ...]:
    """Returns the colors of a namedColor2Type tag (10.17)"""
    if tag[:4] != b"ncl2":
        raise ValueError("its type isn't namedColor2Type")
    count, device_channels, prefix, suffix = struct.unpack_from(">II32s32s", tag, 12)
    if device_channels > 15:
        raise ValueError(f"its colors have {device_channels} device channels")
    record = struct.Struct(f">32s3H{device_channels}H")
    return tuple(
        NamedColor(f"{_read_text(prefix)}{_read_text(name)}{_read_text(suffix)}", tuple(codes[:3]), tuple(codes[3:]))
        for name, *codes in record.iter_unpack(_take(tag, 84, count * record.size)))


def _read_colorant_names(tag: bytes) -> tuple[str, ...]:
    """Returns the names of the inks of a colorantTableType tag (10.5)"""
    if tag[:4] != b"clrt":
        raise ValueError("its type isn't colorantTableType")
    count, = struct.unpack_from(">I", tag, 8)
    # A 32-byte name and the 3 codes of the color
    return tuple(_read_text(name) for name, _ in struct.iter_unpack(">32s6s", _take(tag, 12, 38 * count)))
