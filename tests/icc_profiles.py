"""Builds small ICC profiles for the tests, byte by byte, as the ICC specification describes them

Real profiles belong to their makers, so the tests can't include them. Specification:
https://www.color.org/specification/ICC.1-2022-05.pdf
"""
import struct
from collections.abc import Sequence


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
