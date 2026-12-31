"""Builds small ICC profiles for the tests, byte by byte, as the ICC specification describes them

Real profiles belong to their makers, so the tests can't include them. Specification:
https://www.color.org/specification/ICC.1-2022-05.pdf
"""
# pylint: disable=invalid-name
import struct
from collections.abc import Sequence
from functools import cache
from itertools import product

import numpy


def pad(data: bytes) -> bytes:
    """Fills data with nulls up to a multiple of 4 bytes"""
    return data + bytes(-len(data) % 4)


def make_profile(tags: dict[str, bytes], profile_class: str = "prtr", color_space: str = "CMYK",
                 connection_space: str = "Lab", version: tuple[int, int] = (4, 4), intent: int = 0) -> bytes:
    """Builds a profile with the header fields the library reads"""
    offset = 132 + 12 * len(tags)
    table, contents = b"", b""
    for signature, tag in tags.items():
        table += struct.pack(">4sII", signature.encode(), offset + len(contents), len(tag))
        contents += pad(tag)
    header = struct.pack(
        ">I4sBBH4s4s4s12s4s", offset + len(contents), b"test", version[0], version[1] << 4, 0, profile_class.encode(),
        color_space.ljust(4).encode(), connection_space.ljust(4).encode(), bytes(12), b"acsp")
    header = header.ljust(64, b"\0") + struct.pack(">I3i", intent, 63190, 65536, 54061)
    return header.ljust(128, b"\0") + struct.pack(">I", len(tags)) + table + contents


def make_xyz(*values: float) -> bytes:
    """Builds an XYZType tag"""
    return struct.pack(">4s4x3i", b"XYZ ", *(round(value * 65536) for value in values))


def make_curve(*values: int) -> bytes:
    """Builds a curveType: no values are the identity, one is a gamma multiplied by 256, more are 16-bit codes"""
    return struct.pack(f">4s4xI{len(values)}H", b"curv", len(values), *values)


def make_parametric_curve(function_type: int, *parameters: float) -> bytes:
    """Builds a parametricCurveType"""
    return struct.pack(f">4s4xHxx{len(parameters)}i", b"para", function_type,
                       *(round(parameter * 65536) for parameter in parameters))


def make_text(text: str) -> bytes:
    """Builds a textType tag"""
    return b"text" + bytes(4) + text.encode() + b"\0"


def make_description(text: str) -> bytes:
    """Builds a textDescriptionType tag, as version 2 has it"""
    return b"desc" + bytes(4) + struct.pack(">I", len(text) + 1) + text.encode() + bytes(1 + 4 + 4 + 2 + 1 + 67)


def make_localized_text(*records: tuple[str, str, str]) -> bytes:
    """Builds a multiLocalizedUnicodeType tag from (language, country, text) records"""
    table, texts = b"", b""
    for language, country, text in records:
        encoded = text.encode("utf-16-be")
        table += struct.pack(">2s2sII", language.encode(), country.encode(), len(encoded),
                             16 + 12 * len(records) + len(texts))
        texts += encoded
    return b"mluc" + bytes(4) + struct.pack(">II", len(records), 12) + table + texts


def make_lut(
    precision: int,
    grid_points: int,
    input_curves: Sequence[Sequence[int]],
    table: Sequence[int],
    output_curves: Sequence[Sequence[int]],
    matrix: Sequence[float] = (1, 0, 0, 0, 1, 0, 0, 0, 1)) -> bytes:
    """Builds a lut8Type (precision 1) or lut16Type (precision 2) tag"""
    code = "B" if precision == 1 else "H"
    header = struct.pack(">4s4x3Bx9i", b"mft1" if precision == 1 else b"mft2", len(input_curves), len(output_curves),
                         grid_points, *(round(value * 65536) for value in matrix))
    if precision == 2:
        header += struct.pack(">HH", len(input_curves[0]), len(output_curves[0]))
    values = [value for curve in input_curves for value in curve] + list(table)
    values += [value for curve in output_curves for value in curve]
    return header + struct.pack(f">{len(values)}{code}", *values)


def make_lut_with_offsets(
    signature: str,
    channels: tuple[int, int],
    b_curves: Sequence[bytes] = (),
    matrix: Sequence[float] = (),
    m_curves: Sequence[bytes] = (),
    table: tuple[int, Sequence[int], Sequence[int]] | None = None,
    a_curves: Sequence[bytes] = ()) -> bytes:
    """Builds a lutAToBType ("mAB ") or lutBToAType ("mBA ") tag. The table is (precision, grid points, codes)."""
    clut = b""
    if table is not None:
        precision, grid_points, codes = table
        clut = bytes(grid_points).ljust(16, b"\0") + bytes((precision, 0, 0, 0))
        clut += struct.pack(f">{len(codes)}{'B' if precision == 1 else 'H'}", *codes)
    parts = (b"".join(map(pad, b_curves)), struct.pack(f">{len(matrix)}i", *(round(i * 65536) for i in matrix)),
             b"".join(map(pad, m_curves)), pad(clut), b"".join(map(pad, a_curves)))
    offsets, contents = [], b""
    for part in parts:
        offsets.append(32 + len(contents) if part else 0)
        contents += part
    return struct.pack(">4s4xBBxx5I", signature.encode(), *channels, *offsets) + contents


def make_positions(parts: Sequence[bytes], start: int) -> bytes:
    """Builds a table with the offset and the size of each part, for parts that follow it, and adds the parts"""
    offset, table = start + 8 * len(parts), b""
    for part in parts:
        table += struct.pack(">II", offset, len(part))
        offset += len(pad(part))
    return table + b"".join(map(pad, parts))


def make_multi_process_elements(channels: tuple[int, int], *elements: bytes) -> bytes:
    """Builds a multiProcessElementsType tag"""
    return struct.pack(">4s4xHHI", b"mpet", *channels, len(elements)) + make_positions(elements, 16)


def make_element(signature: str, channels: tuple[int, int], contents: bytes) -> bytes:
    """Builds an element of a multiProcessElementsType tag"""
    return struct.pack(">4s4xHH", signature.encode(), *channels) + contents


def make_floats(*values: float) -> bytes:
    """Builds a sequence of float32Numbers"""
    return struct.pack(f">{len(values)}f", *values)


def make_formula_segment(function_type: int, *parameters: float) -> bytes:
    """Builds a formula curve segment"""
    return struct.pack(">4s4xHxx", b"parf", function_type) + make_floats(*parameters)


def make_sampled_segment(*values: float) -> bytes:
    """Builds a sampled curve segment"""
    return struct.pack(">4s4xI", b"samf", len(values)) + make_floats(*values)


def make_segmented_curve(break_points: Sequence[float], *segments: bytes) -> bytes:
    """Builds a one-dimensional curve of a curve set element"""
    return struct.pack(">4s4xHxx", b"curf", len(segments)) + make_floats(*break_points) + b"".join(segments)


def make_named_colors(prefix: str, suffix: str, *colors: tuple[str, Sequence[int], Sequence[int]]) -> bytes:
    """Builds a namedColor2Type tag from (name, connection space codes, device codes) colors"""
    device_channels = len(colors[0][2]) if colors else 0
    tag = struct.pack(">4s4x4xII32s32s", b"ncl2", len(colors), device_channels, prefix.encode(), suffix.encode())
    for name, connection_codes, device_codes in colors:
        tag += struct.pack(f">32s3H{device_channels}H", name.encode(), *connection_codes, *device_codes)
    return tag


def make_colorant_table(*names: str) -> bytes:
    """Builds a colorantTableType tag"""
    return struct.pack(">4s4xI", b"clrt", len(names)) + b"".join(struct.pack(">32s6x", name.encode()) for name in names)


#* Whole profiles
# The L*, a* and b* that 100% of cyan, magenta and yellow add to the white of the paper of `make_press_profile`.
# Together they give a gray, L* = 20.
PRESS_INKS = numpy.array(((-30, -45, -5), (-40, 60, -20), (-40, -20, 60)))


def print_inks(C: float, M: float, Y: float, K: float) -> tuple[float, float, float]:
    """Returns the L*a*b* color that inks in range 0-1 print on the press of `make_press_profile`"""
    L, A, B = PRESS_INKS @ (C, M, Y)
    return (100 + L) * (1 - K / 2), A * (1 - K), B * (1 - K)


@cache
def make_press_profile() -> bytes:
    """Builds the profile of a CMYK press with simple inks, whose tables have the 16-bit codes of version 2

    The tables from CMYK give exactly the colors of `print_inks`. The ones to CMYK invert it with C, M and Y, and use K
    only for colors darker than C, M and Y together, L* = 20. The darkest color has the L* 10."""
    inks = [print_inks(*corner) for corner in product((0, 1), repeat=4)]
    from_CMYK = [round(code) for L, A, B in inks for code in (L * 652.8, (A + 128) * 256, (B + 128) * 256)]
    to_CMYK = []
    inverse = numpy.linalg.inv(PRESS_INKS)
    codes = [i / 16 * 65535 for i in range(17)]
    for L, A, B in product(codes, repeat=3):
        CMY = inverse @ (L / 652.8 - 100, A / 256 - 128, B / 256 - 128)
        to_CMYK += [round(min(max(ink, 0), 1) * 65535) for ink in (*CMY, 1 - L / 652.8 / 20)]
    line = (0, 65535)
    tags = {f"A2B{i}": make_lut(2, 2, [line] * 4, from_CMYK, [line] * 3) for i in range(3)}
    tags |= {f"B2A{i}": make_lut(2, 17, [line] * 3, to_CMYK, [line] * 4) for i in range(3)}
    tags |= {"desc": make_description("Test press"), "wtpt": make_xyz(0.8, 0.85, 0.65)}
    return make_profile(tags, version=(2, 4))


def make_link_profile() -> bytes:
    """Builds a DeviceLink profile from RGB to CMYK that turns R, G and B into C, M and Y"""
    codes = [65535 * (1 - i) for R, G, B in product((0, 1), repeat=3) for i in (R, G, B, 1)]
    return make_profile({"A2B0": make_lut(2, 2, [(0, 65535)] * 3, codes, [(0, 65535)] * 4)}, "link", "RGB", "CMYK")


def make_spot_profile() -> bytes:
    """Builds a NamedColor profile with two colors and their inks"""
    tag = make_named_colors("Test ", " C", ("Red", (32640, 188 * 256, 168 * 256), (0, 65535, 52428, 0)),
                            ("Blue", (16320, 148 * 256, 68 * 256), (65535, 52428, 0, 13107)))
    return make_profile({"ncl2": tag, "wtpt": make_xyz(0.8, 0.85, 0.65)}, "nmcl")
