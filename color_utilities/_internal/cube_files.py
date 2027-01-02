"""The reader and the writer of .cube files, which hold the tables of a LUT as text

There are two descriptions of the format. Adobe's has one table, 1D or 3D, with the range of its input in \
    DOMAIN_MIN and DOMAIN_MAX. DaVinci Resolve's can also have both, where the 1D table comes first, and \
    has the ranges in LUT_1D_INPUT_RANGE and LUT_3D_INPUT_RANGE. The reader takes all of it, also mixed.

### References:
    - Adobe, Cube LUT Specification 1.0: \
        https://web.archive.org/web/2020/https://wwwimages2.adobe.com/content/dam/acom/en/products/speedgrade/cc/pdfs/cube-lut-specification-1.0.pdf
    - Resolve LUT Info, as quoted in OpenColorIO: \
        https://github.com/AcademySoftwareFoundation/OpenColorIO/blob/main/src/OpenColorIO/fileformats/FileFormatResolveCube.cpp
"""
# pylint: disable=invalid-name
import re
import warnings
from collections.abc import Sequence
from math import isfinite
from typing import Final

import numpy
from numpy import ndarray

from ..types import LUT

# The fewest and the most steps of each table
LIMITS_1D: Final[tuple[int, int]] = (2, 65536)
LIMITS_3D: Final[tuple[int, int]] = (2, 256)
# A line can have 250 bytes, and `TITLE ""` takes 8 of them
MAX_TITLE: Final[int] = 242
FULL_RANGE: Final[tuple[tuple[float, ...], tuple[float, ...]]] = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
# The keywords and how many numbers each one has
KEYWORDS: Final[dict[str, int]] = {
    "LUT_1D_SIZE": 1, "LUT_3D_SIZE": 1, "DOMAIN_MIN": 3, "DOMAIN_MAX": 3, "LUT_1D_INPUT_RANGE": 2,
    "LUT_3D_INPUT_RANGE": 2}


def parse_cube(text: str) -> LUT:
    """### Returns the LUT that the text of a .cube file describes

    ### Args:
        `text` (str): The whole text

    ### Raises:
        ValueError: If the text has no table, or a wrong number of values, size or range
    """
    title, header, numbers = _split_text(text)
    sizes = {}
    for keyword, (lowest, highest) in (("LUT_1D_SIZE", LIMITS_1D), ("LUT_3D_SIZE", LIMITS_3D)):
        if keyword in header:
            size, = header[keyword]
            if size % 1 != 0 or not lowest <= size <= highest:
                raise ValueError(f"{keyword} must be a whole number from {lowest} to {highest}, got {size:g}!")
            sizes[keyword] = int(size)
    if not sizes:
        raise ValueError("The file has no LUT_1D_SIZE and no LUT_3D_SIZE, so it isn't a .cube file!")

    count_1D, steps = sizes.get("LUT_1D_SIZE", 0), sizes.get("LUT_3D_SIZE", 0)
    count = count_1D + steps ** 3
    if len(numbers) != 3 * count:
        raise ValueError(f"The tables need {count} lines of 3 numbers, got {len(numbers)} numbers!")
    rows = numbers.reshape(-1, 3)
    table_1D = rows[:count_1D].copy() if count_1D else None
    # Red changes the fastest in the file, and the slowest in an array with the axes R, G, B
    table_3D = rows[count_1D:].reshape(steps, steps, steps, 3).transpose(2, 1, 0, 3).copy() if steps else None

    # The domain is the range of the input, so it's the one of the first table
    domain = header.get("DOMAIN_MIN", FULL_RANGE[0]), header.get("DOMAIN_MAX", FULL_RANGE[1])
    ranges = []
    for name, is_first in (("1D", count_1D > 0), ("3D", count_1D == 0)):
        keyword = f"LUT_{name}_INPUT_RANGE"
        if keyword in header and f"LUT_{name}_SIZE" in sizes:
            limits = tuple((value,) * 3 for value in header[keyword])
        else:
            limits = domain if is_first else FULL_RANGE
        if any(low >= high for low, high in zip(*limits)):
            raise ValueError(f"The range of the input must go from a lower to a higher value, got {limits}!")
        ranges.append(limits)
    return LUT(table_1D, table_3D, *ranges, title)


def format_cube(lut: LUT) -> str:
    """### Returns the text of a .cube file with the tables of a LUT

    ### Args:
        `lut` (LUT): A LUT that `check_LUT` has checked

    ### Raises:
        ValueError: If the title has characters that a file can't have, or a LUT with two tables \
            has a range that isn't the same for R, G and B
    """
    if len(lut.title) > MAX_TITLE or not re.fullmatch(r'[ !#-~]*', lut.title):
        raise ValueError(f"The title of a .cube file can have up to {MAX_TITLE} ASCII characters without quotation marks, "
                         f"got {lut.title!r}!")
    lines = [f'TITLE "{lut.title}"'] if lut.title else []
    tables = []
    for name, table, limits in (("1D", lut.table_1D, lut.range_1D), ("3D", lut.table_3D, lut.range_3D)):
        if table is None:
            continue
        lines.append(f"LUT_{name}_SIZE {len(table)}")
        tables.append(table if name == "1D" else table.transpose(2, 1, 0, 3))
        if lut.table_1D is not None and lut.table_3D is not None:
            # Only Resolve's keywords can give each table its own range
            lowest, highest = limits
            if len(set(lowest)) > 1 or len(set(highest)) > 1:
                raise ValueError("A .cube file with two tables can only have ranges that are the same for R, G and B, "
                                 f"got {limits}!")
            lines.append(f"LUT_{name}_INPUT_RANGE {_format_numbers((lowest[0], highest[0]))}")
        elif tuple(map(tuple, limits)) != FULL_RANGE:
            lines += [f"DOMAIN_{end} {_format_numbers(values)}" for end, values in zip(("MIN", "MAX"), limits)]
    rows = numpy.concatenate([table.reshape(-1, 3) for table in tables])
    lines += [_format_numbers(row) for row in rows.tolist()]
    return "\n".join(lines) + "\n"


def check_LUT(lut: LUT) -> LUT:
    """### Checks a LUT and returns it with tables of floats

    ### Args:
        `lut` (LUT): The LUT

    ### Raises:
        TypeError: If it isn't a LUT, or a table isn't a numpy array of numbers
        ValueError: If it has no table, or one has a wrong shape, a value that is NaN or infinite, or a wrong range
    """
    if not isinstance(lut, LUT):
        raise TypeError(f"lut must be a LUT, got {type(lut).__name__}!")
    if lut.table_1D is None and lut.table_3D is None:
        raise ValueError("The LUT has no table!")
    tables = []
    for name, table, axes, (fewest, most), limits in (
            ("table_1D", lut.table_1D, 1, LIMITS_1D, lut.range_1D), ("table_3D", lut.table_3D, 3, LIMITS_3D, lut.range_3D)):
        if table is None:
            tables.append(None)
            continue
        if not isinstance(table, ndarray) or table.dtype.kind not in "iuf":
            raise TypeError(f"{name} must be a numpy array of numbers!")
        steps = len(table) if table.ndim else 0
        if table.shape != (steps,) * axes + (3,) or not fewest <= steps <= most:
            shape = ", ".join(["steps"] * axes + ["3"])
            raise ValueError(f"{name} must have the shape ({shape}) with {fewest} to {most} steps, got {table.shape}!")
        if not numpy.isfinite(table).all():
            raise ValueError(f"The values of {name} can't be NaN or infinite!")
        lowest, highest = limits
        if len(lowest) != 3 or len(highest) != 3 or not all(
                isfinite(low) and isfinite(high) and low < high for low, high in zip(lowest, highest)):
            raise ValueError(f"The range of {name} must be the 3 lowest and the 3 highest values, got {limits}!")
        tables.append(table.astype(float, copy=False))
    return lut._replace(table_1D=tables[0], table_3D=tables[1])


def _split_text(text: str) -> tuple[str, dict[str, tuple[float, ...]], ndarray]:
    """Returns the title, the numbers of each keyword and the numbers of the tables. Comments and \
        empty lines are left out, and a keyword that isn't known gives a warning."""
    title, header = "", {}
    lines = [line for line in map(str.strip, re.split(r"[\r\n]+", text)) if line and not line.startswith("#")]
    first_row = len(lines)
    for index, line in enumerate(lines):
        if line[0] in "+-.0123456789":
            first_row = index
            break
        keyword, *rest = line.split(None, 1)
        keyword, rest = keyword.upper(), "".join(rest)
        if keyword == "TITLE":
            title = rest.strip('"')
        elif keyword in KEYWORDS:
            header[keyword] = tuple(_read_numbers(rest.split(), line).tolist())
            if len(header[keyword]) != KEYWORDS[keyword]:
                raise ValueError(f"{keyword} needs {KEYWORDS[keyword]} numbers, got {line!r}!")
        else:
            warnings.warn(f"The .cube file has the unknown keyword {keyword}, which is ignored. The "
                          "colors can be wrong if it changes what the numbers mean.", stacklevel=4)
    return title, header, _read_numbers(" ".join(lines[first_row:]).split(), "the tables")


def _read_numbers(words: Sequence[str], place: str) -> ndarray:
    """Returns the numbers that words stand for"""
    try:
        numbers = numpy.array(words, dtype=float)
    except ValueError as error:
        raise ValueError(f"The .cube file has something else than numbers in {place}: {error}") from None
    if not numpy.isfinite(numbers).all():
        raise ValueError(f"The .cube file has NaN or infinite values in {place}!")
    return numbers


def _format_numbers(numbers: Sequence[float]) -> str:
    """Returns numbers as text with 10 digits, which is more than the 7 of a 32-bit float"""
    return " ".join(f"{number:.10g}" for number in numbers)
