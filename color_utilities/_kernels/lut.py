"""The math of LUTs, with no checks and no formatting"""
# pylint: disable=invalid-name
from collections.abc import Sequence

import numpy
from numpy import ndarray

from ..options import LUTInterpolation
from ..types import LUT


def apply_LUT(
    RGB: Sequence[ndarray], lut: LUT, interpolation: LUTInterpolation) -> tuple[ndarray, ndarray, ndarray]:
    """### Converts colors with the tables of a LUT: first with the 1D table, and then with the 3D one

    ### Args:
        `RGB` (Sequence[ndarray]): One array of floats for each of R, G and B
        `lut` (LUT): The LUT, with at least one table
        `interpolation` (LUTInterpolation): How the colors between the points of the 3D table are mixed

    ### Returns:
        tuple[ndarray, ndarray, ndarray]: The new R, G and B, in the scale of the tables

    ### References:
        - Adobe, Cube LUT Specification 1.0, 6.1, 7.1 and 8: \
            https://web.archive.org/web/2020/https://wwwimages2.adobe.com/content/dam/acom/en/products/speedgrade/cc/pdfs/cube-lut-specification-1.0.pdf
    """
    if lut.table_1D is not None:
        positions = _get_positions(RGB, lut.range_1D, len(lut.table_1D))
        points = numpy.arange(len(lut.table_1D))
        RGB = [numpy.interp(position, points, lut.table_1D[:, i]) for i, position in enumerate(positions)]
    if lut.table_3D is not None:
        positions = _get_positions(RGB, lut.range_3D, len(lut.table_3D))
        interpolate = (_interpolate_tetrahedral if interpolation is LUTInterpolation.TETRAHEDRAL else
                       _interpolate_trilinear)
        RGB = interpolate(positions, lut.table_3D)
    R, G, B = RGB
    return R, G, B


def _get_positions(
    RGB: Sequence[ndarray], limits: tuple[Sequence[float], Sequence[float]], steps: int) -> list[ndarray]:
    """Returns where R, G and B are between the points of a table, from 0 at the first to \
        `steps` - 1 at the last one. Values outside the range of the table get its nearest end."""
    return [((values - lowest) / (highest - lowest)).clip(0, 1) * (steps - 1)
            for values, lowest, highest in zip(RGB, *limits)]


def _find_cells(positions: Sequence[ndarray], steps: int) -> tuple[ndarray, ndarray]:
    """Returns the index of the lowest corner of the cell that each color is in, and how far the color is \
        from it along R, G and B, 0 to 1. The index counts the points of the table with all axes in one."""
    values = numpy.stack(positions, axis=-1)
    corners = numpy.minimum(values.astype(int), steps - 2)     # The last point belongs to the cell before it
    return corners @ (steps ** 2, steps, 1), values - corners


def _interpolate_tetrahedral(positions: Sequence[ndarray], table: ndarray) -> ndarray:
    """### Mixes the 4 corners of a cell that are around a color: a path from the lowest corner to the highest one

    The path first goes along the axis where the color is the farthest from the lowest corner, and last along the one \
        where it's the nearest. With equal R, G and B, only the two ends of the path count, so grays are mixed from grays.
    """
    steps = len(table)
    points = table.reshape(-1, 3)
    index, parts = _find_cells(positions, steps)
    order = numpy.argsort(-parts, axis=1)
    parts = numpy.take_along_axis(parts, order, axis=1)
    distances = numpy.array((steps ** 2, steps, 1))[order]      # To the next corner along each axis
    # The color is p0 * (1 - f1) + p1 * (f1 - f2) + p2 * (f2 - f3) + p3 * f3, with the parts f1 >= f2 >= f3
    result = points.take(index, axis=0) * (1 - parts[:, :1])
    for axis in range(3):
        index = index + distances[:, axis]
        weight = parts[:, axis:axis + 1] - (parts[:, axis + 1:axis + 2] if axis < 2 else 0)
        result += points.take(index, axis=0) * weight
    return result.T


def _interpolate_trilinear(positions: Sequence[ndarray], table: ndarray) -> ndarray:
    """Mixes the 8 corners of the cell around a color, each by the product of its nearness along R, G and B"""
    steps = len(table)
    points = table.reshape(-1, 3)
    index, parts = _find_cells(positions, steps)
    result = numpy.zeros(parts.shape)
    for corner in numpy.ndindex(2, 2, 2):
        weights = numpy.where(corner, parts, 1 - parts).prod(axis=1)
        result += points.take(index + corner @ numpy.array((steps ** 2, steps, 1)), axis=0) * weights[:, None]
    return result.T
