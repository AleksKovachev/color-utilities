"""The helper that runs the public functions on numpy arrays of many colors, one block of colors at a time"""
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from math import prod
from typing import Final

import numpy

from ..settings import settings

# The number of colors in a block. Blocks keep the arrays of the steps in between small, which takes less memory and
# often less time than the whole array at once. Much smaller ones make several threads slower than one.
BLOCK_SIZE: Final[int] = 2 ** 16


class Channels(tuple):
    """The values of many colors: one 1-D array for each value of a color, such as all R, all G and all B

    `convert_array` gives them to a public function in the place of a color. A user's input is never of this type, so \
        a function that doesn't call `convert_array` refuses arrays of many colors."""
    __slots__ = ()


class ArrayValueError(ValueError):
    """An error about one color of a block. `convert_array` adds the position of the color to the message.

    ### Args:
        `message` (str): The message, a whole sentence
        `index` (int): The position of the color in the block
    """
    def __init__(self, message: str, index: int) -> None:
        super().__init__(message)
        self.index = index


def convert_array(function: Callable, colors: numpy.ndarray, **options) -> tuple | str | float | numpy.ndarray:
    """### Runs a public function on every color of an array

    The function gets the colors as `Channels`, in blocks of `BLOCK_SIZE` colors. With `settings.threads` above 1, \
        several blocks are converted at the same time. A 1-D array is a single color, which the function gets as a list.

    ### Args:
        `function` (Callable): The public function, which returns an array with one row or one value for each color \
            of its `Channels`, or a tuple of one array for each value of a color
        `colors` (numpy.ndarray): The colors, with the values of each one on the last axis
        `options`: The other arguments of the function

    ### Raises:
        ValueError: If a value is infinite or too large for the function, or NaN while `settings.allow_nan` is \
            False or the results have no NaN, or as the function does, with the position of the color in the array

    ### Returns:
        tuple | str | float | numpy.ndarray: What the function returns for a single color, or an array with a result \
            for each color in the shape of `colors`. Float results are float32 if `colors` is, and float64 otherwise.
    """
    if colors.ndim < 2:
        return function(colors.tolist(), **options)
    shape = colors.shape[:-1]
    rows = colors.reshape(prod(shape), colors.shape[-1])

    def convert_block(start: int) -> numpy.ndarray:
        try:
            return _convert_rows(function, rows[start:start + BLOCK_SIZE], options)
        except ArrayValueError as error:
            position = tuple(int(i) for i in numpy.unravel_index(start + error.index, shape))
            raise ValueError(f"{error} The position of the color in the array is {position}.") from None

    # The first block shows the shape and the type of the results. An empty array has one empty block.
    block = convert_block(0)
    is_float32 = colors.dtype == numpy.float32 and block.dtype == numpy.float64
    result_type = numpy.dtype(numpy.float32) if is_float32 else block.dtype
    result_shape = shape + block.shape[1:]
    if len(rows) <= BLOCK_SIZE:
        return block.astype(result_type, copy=False).reshape(result_shape)
    results = numpy.empty((len(rows), *block.shape[1:]), result_type)
    results[:BLOCK_SIZE] = block

    def fill(start: int) -> None:
        results[start:start + BLOCK_SIZE] = convert_block(start)

    starts = range(BLOCK_SIZE, len(rows), BLOCK_SIZE)
    if settings.threads == 1:
        for start in starts:
            fill(start)
        return results.reshape(result_shape)

    with ThreadPoolExecutor(settings.threads) as pool:
        # Each job gets a copy of the context, which holds the settings of the with blocks around the call
        jobs = [pool.submit(copy_context().run, fill, start) for start in starts]
        try:
            for job in jobs:
                job.result()
        finally:
            # After an error, the blocks that haven't started aren't needed
            for job in jobs:
                job.cancel()
    return results.reshape(result_shape)


def _convert_rows(function: Callable, rows: numpy.ndarray, options: dict) -> numpy.ndarray:
    """Returns the results of a function for colors in rows. A color with a NaN gets only NaN."""
    is_nan = None
    if rows.dtype.kind == "f" and not numpy.isfinite(rows).all():
        is_nan = numpy.isnan(rows).any(axis=1)
        is_infinite = numpy.isinf(rows).any(axis=1)
        if is_infinite.any():
            raise ArrayValueError("The values of a color can't be infinite!", int(is_infinite.argmax()))
        if not settings.allow_nan:
            raise ArrayValueError("The values of a color can't be NaN, unless settings.allow_nan is True!",
                                  int(is_nan.argmax()))
        # 0 is a valid value in every color space, so the function can calculate with it
        rows = numpy.where(is_nan[:, None], 0, rows)

    with numpy.errstate(over="ignore", invalid="ignore"):
        results = function(Channels(rows.T), **options)
    if isinstance(results, tuple):
        results = numpy.stack(results, axis=-1)
    # A value that's too large gives infinity or NaN, where a single color raises an OverflowError
    if results.dtype.kind == "f" and not numpy.isfinite(results).all():
        is_wrong = ~numpy.isfinite(results.reshape(len(rows), -1)).all(axis=1)
        raise ArrayValueError("The values of a color are too large to convert!", int(is_wrong.argmax()))
    if is_nan is not None:
        if results.dtype.kind != "f":
            raise ArrayValueError("A color with NaN needs an output of floats!", int(is_nan.argmax()))
        results[is_nan] = numpy.nan
    return results
