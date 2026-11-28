"""Type aliases used throughout the library"""

from collections.abc import Sequence


Color = str | int | float | Sequence[int, int, int] | Sequence[float, float, float]
Color_geo = int | float | Sequence[int, int, int] | Sequence[float, float, float]
Color_seq = str | Sequence[int, int, int] | Sequence[float, float, float]
Color_out1 = str | tuple[int, int, int] | tuple[float, float, float]
Color_out_seq = tuple[int, int, int] | tuple[float, float, float]
Color_out_hsw = tuple[int, int, int] | tuple[float, float, float] | tuple[int, float, float]
