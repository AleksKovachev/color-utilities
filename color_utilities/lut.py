"""LUTs (lookup tables): colors converted with a table of results, as photo and video programs do

A 1D LUT has one curve for each of R, G and B. A 3D LUT has the results for evenly spaced colors, and every other \
    color is mixed from the ones around it. `read_cube_file` and `write_cube_file` share them with other programs, \
    `apply_LUT` converts images with them, and `make_1D_LUT` and `make_3D_LUT` turn any function into one.
"""
# pylint: disable=invalid-name
from collections.abc import Callable
from os import PathLike

import numpy
from numpy import ndarray

from ._internal import arrays, cube_files, inputs, outputs
from ._kernels import lut as lut_kernels
from .options import LUTInterpolation, RGBOut
from .types import ColorSeq, HexOrTuple, LUT

__all__ = ["read_cube_file", "write_cube_file", "apply_LUT", "make_3D_LUT", "make_1D_LUT"]


def read_cube_file(path: str | PathLike) -> LUT:
    """### Reads a LUT from a .cube file

    It reads 1D tables, 3D tables and files with both, with any range of the input, as Adobe and DaVinci Resolve \
        describe the format.

    ### Args:
        `path` (str | PathLike): The path of the file

    ### Raises:
        OSError: If the file can't be read
        ValueError: If it isn't a .cube file or is damaged

    ### Returns:
        LUT: The tables, for `apply_LUT`
        >>> photo = apply_LUT(photo, read_cube_file("film look.cube"))

    ### References:
        - Adobe, Cube LUT Specification 1.0: \
            https://web.archive.org/web/2020/https://wwwimages2.adobe.com/content/dam/acom/en/products/speedgrade/cc/pdfs/cube-lut-specification-1.0.pdf
        - Resolve LUT Info, as quoted in OpenColorIO: \
            https://github.com/AcademySoftwareFoundation/OpenColorIO/blob/main/src/OpenColorIO/fileformats/FileFormatResolveCube.cpp
    """
    # Everything but titles and comments is ASCII, so a file in another encoding can be read too
    with open(path, encoding="utf-8-sig", errors="replace") as file:
        text = file.read()
    try:
        return cube_files.parse_cube(text)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None


def write_cube_file(path: str | PathLike, lut: LUT) -> None:
    """### Writes a LUT to a .cube file, which other programs can read. An existing file is replaced.

    A LUT with one table is written as Adobe describes the format. One with both tables is written \
        as DaVinci Resolve describes it, and fewer programs can read that.

    ### Args:
        `path` (str | PathLike): The path of the file, which should end with .cube
        `lut` (LUT): The LUT

    ### Raises:
        OSError: If the file can't be written
        TypeError: If `lut` isn't a LUT
        ValueError: If it has no table or a wrong one, a title with quotation marks or characters \
            outside ASCII, or both tables and a range that isn't the same for R, G and B

    ### References:
        - Adobe, Cube LUT Specification 1.0: \
            https://web.archive.org/web/2020/https://wwwimages2.adobe.com/content/dam/acom/en/products/speedgrade/cc/pdfs/cube-lut-specification-1.0.pdf
    """
    text = cube_files.format_cube(cube_files.check_LUT(lut))
    with open(path, "w", encoding="ascii", newline="\n") as file:
        file.write(text)


def apply_LUT(
    color: ColorSeq,
    lut: LUT,
    interpolation = LUTInterpolation.TETRAHEDRAL,
    depth: int = 8,
    output = RGBOut.ROUND) -> HexOrTuple | ndarray:
    """### Converts an image or a color with a LUT

    If the LUT has both tables, the 1D one comes first. Colors outside the range of a table get the color at its edge.

    A LUT is made for one kind of image, such as the log footage of a camera or a finished sRGB photo, and \
        gives wrong colors with any other. The file doesn't say which one, so look where it comes from.

    ### Args:
        `color` (ColorSeq): An image, as a numpy array with R, G, B on its last axis, or a single color as a hex \
            string or a tuple/list. Ints are in range 0-255, and floats in the scale of the LUT, which is usually 0-1.
        `lut` (LUT): The LUT, from `read_cube_file`, `make_3D_LUT` or `make_1D_LUT`
        `interpolation` (LUTInterpolation, optional): How the colors between the points of a 3D \
            table are mixed, see `LUTInterpolation`. Defaults to TETRAHEDRAL.
        `depth` (int): The bit depth of the input and the output, with ints in range 0-(2^depth - 1). \
            Defaults to 8-bit (range 0-255)
        `output` (RGBOut, optional): The output format, see `RGBOut`. `NORMALIZED` and `DIRECT` keep values \
            outside the range, which LUTs for HDR can give, and the others clamp them. Defaults to ROUND.

    ### Raises:
        TypeError: If `lut` isn't a LUT or `interpolation` isn't a LUTInterpolation member
        ValueError: If `lut` has no table or a wrong one

    ### Returns:
        HexOrTuple | ndarray: The new image in the shape of the input, or the new color
    """
    if isinstance(color, ndarray):
        return arrays.convert_array(
            apply_LUT, color, lut=lut, interpolation=interpolation, depth=depth, output=output)
    lut = cube_files.check_LUT(lut)
    if not isinstance(interpolation, LUTInterpolation):
        raise TypeError("interpolation must be a LUTInterpolation member!")
    RGB = inputs.check_color(color, depth=depth, normalized=True, limits=None)

    is_single = not isinstance(RGB[0], ndarray)
    new_color = lut_kernels.apply_LUT(numpy.atleast_2d(numpy.array(RGB).T).T, lut, interpolation)
    if is_single:
        new_color = tuple(value.item() for value in new_color)
    clamp = output not in (RGBOut.NORMALIZED, RGBOut.DIRECT)
    return outputs.return_RGB(new_color, output, depth=depth, clamp=clamp, normalized_input=True)


def make_3D_LUT(
    function: Callable,
    steps: int = 33,
    lowest: float = 0,
    highest: float = 1,
    title: str = "") -> LUT:
    """### Makes a 3D LUT from a function that changes colors

    The LUT holds the results of the function for evenly spaced colors. It's for using the function \
        in other programs (`write_cube_file`), and for functions that are slow with a whole image. \
        It fits functions whose results change smoothly. Where they jump, the colors in between are wrong.

    ### Args:
        `function` (Callable): Takes R, G, B as floats in one argument and returns the new ones as \
            floats, for example `lambda color: saturate(color, output=RGBOut.NORMALIZED)`. It gets \
            all colors of the table at once, as a numpy array with a color in each row. A function \
            that can't do that, or gives other results with it, gets one color after the other.
        `steps` (int, optional): How many points the table has along each of R, G and B, 2 to 256. More \
            of them are more exact and make a larger table: 33 steps are 35,937 colors. Defaults to 33.
        `lowest` (float, optional): The value of R, G and B at the first point. Defaults to 0.
        `highest` (float, optional): The value at the last point. Defaults to 1.
        `title` (str, optional): The title, which programs can show. Defaults to "".

    ### Raises:
        TypeError: If `function` isn't a function, `steps` isn't an int, or a limit isn't a number
        ValueError: If `steps` is outside 2-256, `lowest` isn't below `highest`, or the function \
            doesn't return 3 floats

    ### Returns:
        LUT: The LUT, with the table in `table_3D`
    """
    levels = _get_levels(steps, cube_files.LIMITS_3D, lowest, highest)
    colors = numpy.stack(numpy.meshgrid(levels, levels, levels, indexing="ij"), axis=-1)
    table = _get_results(function, colors.reshape(-1, 3)).reshape(colors.shape)
    return LUT(table_3D=table, range_3D=((levels[0],) * 3, (levels[-1],) * 3), title=title)


def make_1D_LUT(
    function: Callable,
    steps: int = 1024,
    lowest: float = 0,
    highest: float = 1,
    title: str = "") -> LUT:
    """### Makes a 1D LUT from a function that changes R, G and B without mixing them, such as a transfer function

    The curves are the results of the function for grays. They need far fewer values than a 3D LUT, so they \
        can have many more steps. A function that mixes R, G and B, such as `saturate`, needs `make_3D_LUT`.

    A LUT can have both, such as a curve that turns linear light into even steps for the 3D table: \
        `lut_3D._replace(table_1D=lut_1D.table_1D, range_1D=lut_1D.range_1D)`.

    ### Args:
        `function` (Callable): The function, as in `make_3D_LUT`
        `steps` (int, optional): How many points each curve has, 2 to 65536. Defaults to 1024.
        `lowest` (float, optional): The value of R, G and B at the first point. Defaults to 0.
        `highest` (float, optional): The value at the last point. Defaults to 1.
        `title` (str, optional): The title, which programs can show. Defaults to "".

    ### Raises:
        TypeError: If `function` isn't a function, `steps` isn't an int, or a limit isn't a number
        ValueError: If `steps` is outside 2-65536, `lowest` isn't below `highest`, or the function \
            doesn't return 3 floats

    ### Returns:
        LUT: The LUT, with the curves in `table_1D`
    """
    levels = _get_levels(steps, cube_files.LIMITS_1D, lowest, highest)
    table = _get_results(function, numpy.stack([levels] * 3, axis=-1))
    return LUT(table_1D=table, range_1D=((levels[0],) * 3, (levels[-1],) * 3), title=title)


def _get_levels(steps: int, limits: tuple[int, int], lowest: float, highest: float) -> ndarray:
    """Returns evenly spaced values, one for each step"""
    if not isinstance(steps, int) or isinstance(steps, bool):
        raise TypeError(f"steps must be an int, got {steps!r}!")
    if not limits[0] <= steps <= limits[1]:
        raise ValueError(f"steps must be {limits[0]} to {limits[1]}, got {steps}!")
    if not lowest < highest:
        raise ValueError(f"lowest must be below highest, got {lowest} and {highest}!")
    return numpy.linspace(lowest, highest, steps)


def _get_results(function: Callable, colors: ndarray) -> ndarray:
    """### Returns the results of a function for the colors in the rows of an array

    The whole array takes the least time. But a function for single colors can also take it without an error \
        and mix up rows and values, so some of the results are compared with the ones of single colors.
    """
    if not callable(function):
        raise TypeError(f"function must be a function, got {type(function).__name__}!")

    def get_single(rows: ndarray, form: Callable) -> ndarray:
        results = [function(form(color)) for color in rows.tolist()]
        if not all(isinstance(result, (tuple, list, ndarray)) and len(result) == 3 for result in results):
            raise ValueError("The function must return 3 values, as floats!")
        results = numpy.array(results)
        if results.dtype.kind != "f":
            raise ValueError("The function must return floats, as the functions of the library do with "
                             "output=RGBOut.NORMALIZED!")
        if not numpy.isfinite(results).all():
            raise ValueError("The function must not return NaN or infinite values!")
        return results

    samples = numpy.linspace(0, len(colors) - 1, 11).astype(int)
    form = tuple
    try:
        expected = get_single(colors[samples], form)
    except Exception as error:  # pylint: disable=broad-exception-caught
        # A function that calculates with arrays, such as `lambda color: color ** 2`, fails with a tuple
        form = numpy.array
        try:
            expected = get_single(colors[samples], form)
        except Exception:
            raise error from None
    try:
        results = numpy.asarray(function(colors.copy()))
        if results.shape == colors.shape and results.dtype.kind == "f" and numpy.allclose(
                results[samples], expected, rtol=1e-6, atol=1e-6) and numpy.isfinite(results).all():
            return results.astype(float)
    except Exception:   # pylint: disable=broad-exception-caught
        pass    # Any error can mean that the function only takes single colors, and a real one comes again with them
    return get_single(colors, form)
