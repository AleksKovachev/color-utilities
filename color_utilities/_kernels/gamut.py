"""The gamuts of the RGB color spaces and the gamut mapping, on linear values

Most functions also take one array for each value of a color, for many colors at once, and return the same form.
"""
# pylint: disable=invalid-name, consider-using-generator
from bisect import bisect_left
from functools import cached_property, lru_cache
from itertools import product
from math import atan2, cos, dist, inf, isfinite, pi, sin, sqrt

import numpy
from numpy import array, matmul, maximum, ndarray, where, zeros
from numpy.linalg import eigvals

from . import colorimetry as colorimetry_kernels
from . import hue_models as hue_kernels
from . import oklab as oklab_kernels
from .._internal import numeric
from ..data.color_spaces import COLOR_SPACES as CS
from ..data.oklab import OKLAB_MATRICES
from ..options import Adaptation, ColorSpace, Gamut, GamutMapping, Illuminant, MatrixSource, Observer
from ..types import Triplet, TupleTriplet


class RGBGamut:
    """### The gamut of an RGB color space, as `Gamut.CLIP` sees it, and the OkLCh conversions the \
        gamut mapping works in

    The methods also take one array for each value of a color, for many colors at once.

    Get one with `get_RGB_gamut`, which keeps them, so the matrices and the EdgeSeeker table are built once.

    ### Args:
        `color_space` (ColorSpace): The color space
        `adaptation` (Adaptation): The adaptation method from the white of `color_space` to Oklab's white
        `options` (tuple): The options of the color space's transfer function, as (name, value) pairs
        `matrix_source` (MatrixSource): Where the matrices of the color space come from

    ### References:
        - CSS Color 4, 14.1.1, clipping: https://www.w3.org/TR/css-color-4/#GM-clip
        - CSS Color 4, 14.2: https://www.w3.org/TR/css-color-4/#css-gamut-mapping
    """

    def __init__(
        self, color_space: ColorSpace, adaptation: Adaptation, options: tuple, matrix_source: MatrixSource) -> None:
        self.color_space = color_space
        self.transfer = CS[color_space].transfer_kernel
        self.options = dict(options)
        # Oklab's white is CSS_D65, so the white of the space becomes L = 1, a = b = 0. RGB values
        # define 2° colorimetry, whatever the observer of the XYZ values they came from.
        self.to_xyz = colorimetry_kernels.get_working_space_matrix(
            color_space, Illuminant.CSS_D65, Observer.DEG_2, adaptation, True, matrix_source)
        self.from_xyz = colorimetry_kernels.get_working_space_matrix(
            color_space, Illuminant.CSS_D65, Observer.DEG_2, adaptation, False, matrix_source)
        self.lowest = CS[color_space].linear_minimum
        # The gamut is a cube in linear light, from encoded 0 to encoded 1. Log curves decode 0 a
        # little below the lowest linear value, so the cube starts at the higher of the two.
        self.cube = (max(self.lowest, self.decode((0.0, 0.0, 0.0))[0]), self.decode((1.0, 1.0, 1.0))[0])
        # The white is the space's brightest gray. It's L = 1 for display spaces, and more for the
        # scene-referred ones, where CSS's L >= 1 would lose the highlights.
        self.white_lightness = self.to_Oklab(self.decode((1.0, 1.0, 1.0)))[0]

    def encode(self, linear: Triplet) -> TupleTriplet:
        """Encodes linear values with the transfer function of the color space"""
        return self.transfer(linear, **self.options)

    def decode(self, encoded: Triplet) -> TupleTriplet:
        """Decodes encoded values with the transfer function of the color space"""
        return self.transfer(encoded, decode=True, **self.options)

    def to_Oklab(self, linear: Triplet) -> TupleTriplet:
        """Converts linear values to Oklab L, a, b"""
        XYZ = numeric.apply_matrix(self.to_xyz, linear)
        return oklab_kernels.XYZ_to_Oklab(XYZ)

    def to_OkLCh(self, linear: Triplet) -> TupleTriplet:
        """Converts linear values to OkLCh L, C, h, with the hue in radians"""
        L, A, B = self.to_Oklab(linear)
        if isinstance(L, ndarray):
            return L, numpy.sqrt(A ** 2 + B ** 2), numpy.arctan2(B, A)
        return L, sqrt(A ** 2 + B ** 2), atan2(B, A)

    def to_linear(self, oklch: Triplet) -> TupleTriplet:
        """Converts OkLCh L, C, h, with the hue in radians, to linear values"""
        # a = C * cos(h) and b = C * sin(h), then the inverse of to_Oklab
        L, C, H = oklch
        if isinstance(H, ndarray):
            XYZ = oklab_kernels.Oklab_to_XYZ((L, C * numpy.cos(H), C * numpy.sin(H)))
        else:
            XYZ = oklab_kernels.Oklab_to_XYZ((L, C * cos(H), C * sin(H)))
        return numeric.apply_matrix(self.from_xyz, XYZ)

    def is_in_gamut(self, linear: Triplet) -> bool | ndarray:
        """Whether linear values are inside the gamut: one bool, or an array with one for each color"""
        # As Gamut.CLIP sees it: linear values from the lowest one up, encoded inside 0-1. The tolerance lets
        # the float noise of the matrices through: R = 1.0000000000000004 is in the gamut. Below the lowest
        # value it's checked in linear light, since a power curve turns 4e-17 below 0 into 5e-7 below 0.
        if isinstance(linear[0], ndarray):
            encoded = self.encode([maximum(i, self.lowest) for i in linear])
            return numpy.all([i >= self.lowest - 1e-12 for i in linear]
                             + [(i >= -1e-12) & (i <= 1 + 1e-12) for i in encoded], axis=0)
        if not all(i >= self.lowest - 1e-12 for i in linear):
            return False
        return all(-1e-12 <= i <= 1 + 1e-12 for i in self.encode(tuple([max(i, self.lowest) for i in linear])))

    def clip(self, linear: Triplet) -> TupleTriplet:
        """Clips linear values as `Gamut.CLIP` does and returns them encoded"""
        # Gamut.CLIP's steps: linear values raised to the lowest one, then encoded values clipped to 0-1
        if isinstance(linear[0], ndarray):
            return numeric.clip_RGB(self.encode([maximum(i, self.lowest) for i in linear]))
        return numeric.clip_RGB(self.encode(tuple([max(i, self.lowest) for i in linear])))

    def get_delta(self, encoded: Triplet, oklch: Triplet) -> float | ndarray:
        """Returns the deltaEOK between encoded values and an OkLCh color with the hue in radians"""
        # deltaEOK: the Euclidean distance in Oklab
        L, C, H = oklch
        OKLAB = self.to_Oklab(self.decode(encoded))
        if isinstance(H, ndarray):
            expected = (L, C * numpy.cos(H), C * numpy.sin(H))
            return numpy.sqrt(sum((i - j) ** 2 for i, j in zip(OKLAB, expected)))
        return dist(OKLAB, (L, C * cos(H), C * sin(H)))

    def find_edge_chroma(self, L: float | ndarray, H: float | ndarray) -> float | ndarray:
        """Finds the largest chroma inside the gamut at an OkLCh lightness and hue (in radians), exactly. \
            Near some hues, a few chromas below it are outside the gamut.

        ### References:
            - Ottosson, "sRGB gamut clipping", 2021, the gamut edges as cubic polynomials: \
                https://bottosson.github.io/posts/gamutclipping/
        """
        if isinstance(L, ndarray):
            return self._find_edge_chromas(L, H)
        # At a fixed L and h, LMS = L * column 0 + C * (cos(h) * column 1 + sin(h) * column 2) of "Lab to LMS".
        # The cubes of LMS go through a 3x3 matrix to linear RGB, so each linear value is a cubic in C. The
        # chroma leaves or enters the gamut where one of them crosses the low or the high end of the cube.
        starts = [row[0] * L for row in OKLAB_MATRICES["Lab to LMS"]]
        steps = [row[1] * cos(H) + row[2] * sin(H) for row in OKLAB_MATRICES["Lab to LMS"]]
        # (start + step * C) ** 3, as the coefficients of C^3, C^2, C and 1
        cubes = array([(step ** 3, 3 * start * step ** 2, 3 * start ** 2 * step, start ** 3)
                       for start, step in zip(starts, steps)])
        polynomials = matmul(self.from_xyz, OKLAB_MATRICES["LMS to XYZ"]) @ cubes
        # The roots of a polynomial are the eigenvalues of its companion matrix, which is how numpy.roots
        # finds them. One call solves the matrices of all 6 cubics, faster than 6 calls of numpy.roots.
        companions = zeros((6, 3, 3))
        companions[:, 1, 0] = companions[:, 2, 1] = 1
        for companion, ((a, b, c, d), end) in zip(companions, product(polynomials.tolist(), self.cube)):
            companion[0] = -b / a, -c / a, -(d - end) / a
        crossings = [float(root.real) for root in eigvals(companions).flat if abs(root.imag) < 1e-9 and root.real > 0]
        crossings = sorted({0.0, *crossings})
        # The edge is the end of the last stretch between two crossings that's inside the gamut
        for low, high in reversed(list(zip(crossings, crossings[1:]))):
            if self.is_in_gamut(self.to_linear((L, (low + high) / 2, H))):
                return high
        return 0.0

    def _find_edge_chromas(self, L: ndarray, H: ndarray) -> ndarray:
        """Returns one chroma for each lightness and hue of two arrays, for `find_edge_chroma`, \
            whose comments explain the steps"""
        matrix = array(OKLAB_MATRICES["Lab to LMS"])
        starts = numpy.outer(L, matrix[:, 0])
        steps = numpy.outer(numpy.cos(H), matrix[:, 1]) + numpy.outer(numpy.sin(H), matrix[:, 2])
        # The shapes start with the number of colors: (n, 3, 4), then (n, 6, 4) with each cubic once for each end
        cubes = numpy.stack([steps ** 3, 3 * starts * steps ** 2, 3 * starts ** 2 * steps, starts ** 3], axis=-1)
        polynomials = (matmul(self.from_xyz, OKLAB_MATRICES["LMS to XYZ"]) @ cubes).repeat(2, axis=1)
        polynomials[:, :, 3] -= self.cube * 3
        companions = zeros((len(L), 6, 3, 3))
        companions[:, :, 1, 0] = companions[:, :, 2, 1] = 1
        companions[:, :, 0] = -polynomials[:, :, 1:] / polynomials[:, :, :1]
        roots = eigvals(companions).reshape(len(L), 18)
        # Infinity takes the place of the roots that aren't crossings, so they come last
        crossings = where((abs(roots.imag) < 1e-9) & (roots.real > 0), roots.real, inf)
        crossings = numpy.column_stack([zeros(len(L)), numpy.sort(crossings, axis=1)])
        chromas = zeros(len(L))
        for column in range(18, 0, -1):
            low, high = crossings[:, column - 1], crossings[:, column]
            # The colors without an edge yet that have a stretch here
            rest = ((chromas == 0) & (low < high) & (high < inf)).nonzero()[0]
            if rest.size:
                low, high = low[rest], high[rest]
                is_edge = self.is_in_gamut(self.to_linear((L[rest], (low + high) / 2, H[rest])))
                chromas[rest[is_edge]] = high[is_edge]
        return chromas

    @cached_property
    def edge_seeker_lut(self) -> tuple[tuple, tuple]:
        """The EdgeSeeker lookup table, built on first use: the cusps (the most colorful color of each hue) as \
            (lightness, chroma, hue, curvature), sorted by hue from 0° to 360°, and a tuple of their hues alone. \
            Raises a ValueError for a color space it can't be built for.

        ### References:
            - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
        """
        # CSS Color 4, 14.2.4: the cusps are HSL (h, 100%, 50%) and the curve points
        # HSL (h, 100%, 75%), for 400 hues in each 60° region, both ends included. HSL gives encoded
        # values of the space, which are kept inside the cube, since log curves decode 0 below it.
        cusps, curve = [], []
        try:
            for region in range(6):
                region_cusps, region_curve = [], []
                for step in range(400):
                    hue = region * 60 + step * 60 / 399
                    for lightness, colors in ((0.5, region_cusps), (0.75, region_curve)):
                        encoded = hue_kernels.HSL_to_RGB((hue % 360 / 360, 1.0, lightness))
                        linear = tuple(min(max(i, self.cube[0]), self.cube[1]) for i in self.decode(encoded))
                        L, C, H = self.to_OkLCh(linear)
                        # The table's hues are in degrees
                        colors.append((L, C, (H * 180 / pi) % 360))
                # The last color of a region is the first of the next one
                cusps += remove_hue_folds(region_cusps)[:-1]
                curve += remove_hue_folds(region_curve)[:-1]
        except ValueError as error:
            raise ValueError(f"GamutMapping.EDGE_SEEKER can't map into {self.color_space.name}: its primaries are "
                             "too far outside the real colors. Use BINARY_SEARCH or RAY_TRACE.") from error
        cusps, curve = complete_hue_circle(cusps), complete_hue_circle(curve)

        curve_hues = [curve_point[2] for curve_point in curve]
        lut = []
        for cusp in cusps:
            # The curve point at the cusp's hue, between the two curve points around it
            index = bisect_left(curve_hues, cusp[2])
            curve_point = interpolate_by_hue(curve[max(index - 1, 0)], curve[index], cusp[2])
            lut.append((*cusp, find_curvature(cusp, curve_point, self.white_lightness)))

        # The edge needs every cusp between black and white, and arcs less curved than a half circle
        if not all(0 < L < self.white_lightness and abs(curvature) < 1 for L, _, _, curvature in lut):
            raise ValueError(f"GamutMapping.EDGE_SEEKER can't map into {self.color_space.name}: its primaries are "
                             "too far outside the real colors. Use BINARY_SEARCH or RAY_TRACE.")
        return tuple(lut), tuple(cusp[2] for cusp in lut)


# Cached with a limit, so a program that tries many option values doesn't fill the memory:
# an EdgeSeeker table takes about 450 KB
@lru_cache(maxsize=256)
def get_RGB_gamut(
    color_space: ColorSpace,
    adaptation: Adaptation,
    options: tuple,
    matrix_source: MatrixSource) -> RGBGamut:
    """### Returns the `RGBGamut` of a color space. Each one is built on first use, and the last 256 used are kept.

    ### Args:
        `color_space` (ColorSpace): The color space
        `adaptation` (Adaptation): The adaptation method from the white of `color_space` to Oklab's white
        `options` (tuple): The options of the color space's transfer function, as sorted (name, value) pairs
        `matrix_source` (MatrixSource): Picks the matrices the gamut is built from. It's an \
            argument, not read from the settings here, so that it's part of the cache key and the \
            cache stores one gamut for each matrix source.

    ### Returns:
        RGBGamut: The gamut
    """
    # Called with the arguments by position: named ones would make a separate cache entry
    return RGBGamut(color_space, adaptation, options, matrix_source)


def interpolate_by_hue(color1: tuple, color2: tuple, target_hue: float) -> tuple:
    """### Interpolates the lightness and chroma of two OkLCh colors at a hue between theirs

    #### The `target_hue` between the two colors' hues sets the interpolation factor used to \
        calculate the lightness and chroma that go along with it.

    ### Args:
        `color1` (tuple): The (lightness, chroma, hue) of one color
        `color2` (tuple): The (lightness, chroma, hue) of the other color
        `target_hue` (float): The hue of the result, in degrees. A hue outside the two colors' \
            hues gives the nearer color's lightness and chroma.

    ### Returns:
        tuple: (lightness, chroma, `target_hue`)

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    # The fraction of the way from color1's hue to color2's hue, kept inside 0-1. It's 0 for equal hues.
    factor = 0.0 if color2[2] == color1[2] else min(max((target_hue - color1[2]) / (color2[2] - color1[2]), 0.0), 1.0)
    return color1[0] + factor * (color2[0] - color1[0]), color1[1] + factor * (color2[1] - color1[1]), target_hue


def remove_hue_folds(colors: list[tuple]) -> list[tuple]:
    """### Removes the hue folds from OkLCh colors taken in order of growing HSL hue

    Growing HSL hues don't always give growing OkLCh hues: the edge of the gamut can fold back on itself. \
        The overshoot before a fold is removed, and the colors go on from the end of the backward run.

    ### Args:
        `colors` (list[tuple]): The colors, one (lightness, chroma, hue) tuple each, with the hues in degrees

    ### Raises:
        ValueError: If a fold has no color before it, as with primaries far outside the real colors

    ### Returns:
        list[tuple]: The colors without the folds, in the same form

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    def is_forward(start: float, end: float) -> bool:
        # A step forward is half a turn or less, counted up from start
        return (end - start) % 360 <= 180

    kept = [colors[0]]
    index = 1
    while index < len(colors):
        if is_forward(colors[index - 1][2], colors[index][2]):
            kept.append(colors[index])
            index += 1
            continue
        # The end of the backward run, where the colors go on
        end = index
        while end < len(colors) - 1 and not is_forward(colors[end][2], colors[end + 1][2]):
            end += 1
        resume = colors[end]
        # The first kept color past the hue where the colors go on. A bridge just before that hue joins
        # the kept colors to it.
        first = next((i for i, color in enumerate(kept) if not is_forward(color[2], resume[2])), 0)
        if first < 1:
            raise ValueError("A hue fold has no color before it!")
        bridge = interpolate_by_hue(kept[first - 1], kept[first], resume[2] - 0.0001)
        del kept[first:]
        # With some color counts a kept color is already within 0.0001° of resume, and the bridge isn't needed
        if is_forward(kept[-1][2], bridge[2]) and bridge[2] != kept[-1][2]:
            kept.append(bridge)
        kept.append(resume)
        index = end + 1
    return kept


def complete_hue_circle(colors: list[tuple]) -> list[tuple]:
    """### Sorts OkLCh colors by hue and adds colors at 0° and 360°

    ### Args:
        `colors` (list[tuple]): The colors, one (lightness, chroma, hue) tuple each, with the hues in degrees

    ### Returns:
        list[tuple]: The sorted colors, in the same form, from 0° to 360°

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    colors = sorted(colors, key=lambda color: color[2])
    # The color at 360° is interpolated between the last color and the first one, a turn later
    last, first = colors[-1], colors[0]
    end = interpolate_by_hue(last, (first[0], first[1], first[2] + 360), 360.0)
    return [(end[0], end[1], 0.0), *colors, end]


def find_curvature(cusp: tuple, curve_point: tuple, white_lightness: float) -> float:
    """### Finds the curvature of the edge of the gamut between white and the cusp of a hue

    ### Args:
        `cusp` (tuple): The (lightness, chroma) of the most colorful color of the hue
        `curve_point` (tuple): The (lightness, chroma) of a lighter color on the edge, at the same hue
        `white_lightness` (float): The Oklab lightness of the space's white

    ### Returns:
        float: The signed curvature. A section it can't describe gives infinity.

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    if cusp[1] <= 0 or not curve_point[0] < white_lightness or cusp[0] >= white_lightness:
        return inf
    # The section is normalized into a unit square, where (0, 0) is white and (1, 1) the cusp.
    # The curvature is that of the circle through those two points and the normalized curve point.
    # x = the curve point's normalized position, y = its normalized chroma
    x = (white_lightness - curve_point[0]) / (white_lightness - cusp[0])
    y = curve_point[1] / cusp[1]
    if x == y:
        return 0.0
    if y == 0:
        return inf
    # The slopes and the midpoints of the perpendicular bisectors from (0, 0) to (x, y) and to (1, 1).
    # The center of the circle is where they cross.
    slope1, slope2 = -1 / (y / x), -1.0
    mid1, mid2 = (x / 2, y / 2), (0.5, 0.5)
    center_x = (slope1 * mid1[0] - slope2 * mid2[0] + mid2[1] - mid1[1]) / (slope1 - slope2)
    center_y = slope1 * (center_x - mid1[0]) + mid1[1]
    curvature = 1 / sqrt(center_x ** 2 + center_y ** 2)
    return -curvature if center_x < center_y else curvature


def find_arc_chroma(position: float | ndarray, curvature: float | ndarray) -> float | ndarray:
    """### Finds the normalized chroma on the upper edge of the gamut, between white and the cusp

    ### Args:
        `position` (float): The normalized position along the lightness: 0 at white, 1 at the cusp
        `curvature` (float): The curvature of the edge, between -1 and 1

    ### Returns:
        float | ndarray: The normalized chroma: 0 at white, 1 at the cusp

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    # The edge is an arc of the circle through (0, 0) (white) and (1, 1) (the cusp) with this curvature.
    # The circle's equation, multiplied by the curvature, becomes a quadratic in the chroma:
    #     curvature * chroma^2 + linear_coefficient * chroma - constant_term = 0
    # That avoids the far center of a nearly straight arc, where the curvature is near 0.
    # CSS's names: t=center_term, b=linear_coefficient, d=constant_term, disc=discriminant.
    # center_term: sqrt(2 - curvature^2), the curvature times twice the center's offset from the
    # midpoint of the chord, on each axis
    is_array = isinstance(position, ndarray)
    center_term = numpy.sqrt(2 - curvature ** 2) if is_array else sqrt(2 - curvature ** 2)
    linear_coefficient = center_term - curvature
    constant_term = position * (center_term + curvature * (1 - position))
    discriminant = linear_coefficient ** 2 + 4 * curvature * constant_term
    root = numpy.sqrt(maximum(0.0, discriminant)) if is_array else sqrt(max(0.0, discriminant))
    # The root of the quadratic in the form that stays exact for a curvature of 0, where the usual
    # (-b + sqrt(disc)) / (2 * curvature) divides by 0
    return 2 * constant_term / (linear_coefficient + root)


def find_max_chroma(
    lut: tuple[tuple, tuple], L: float | ndarray, hue: float | ndarray, white_lightness: float) -> float | ndarray:
    """### Finds the largest chroma inside the gamut at an OkLCh lightness and hue, from an EdgeSeeker table

    ### Args:
        `lut` (tuple[tuple, tuple]): The table and its hues, from `RGBGamut.edge_seeker_lut`
        `L` (float | ndarray): The OkLCh lightness, or an array of them
        `hue` (float | ndarray): The OkLCh hue in degrees, or an array of them
        `white_lightness` (float): The Oklab lightness of the space's white

    ### Returns:
        float | ndarray: The chroma. Black, white and anything outside them give 0.

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    if isinstance(L, ndarray):
        return _find_max_chromas(lut, L, hue, white_lightness)
    if not 0 < L < white_lightness:
        return 0.0
    cusps, hues = lut
    hue %= 360
    # The two cusps around the hue, and the hue's place between them
    index = bisect_left(hues, hue)
    upper = cusps[index]
    lower = cusps[index - 1] if index and hues[index] != hue else upper
    factor = 0.0 if upper[2] == lower[2] else (hue - lower[2]) / (upper[2] - lower[2])
    cusp_lightness = lower[0] + factor * (upper[0] - lower[0])
    cusp_chroma = lower[1] + factor * (upper[1] - lower[1])
    curvature = lower[3] + factor * (upper[3] - lower[3])
    # Below the cusp, the edge is a straight line to black. Above it, an arc to white.
    if L <= cusp_lightness:
        return L / cusp_lightness * cusp_chroma
    return cusp_chroma * find_arc_chroma((white_lightness - L) / (white_lightness - cusp_lightness), curvature)


def _find_max_chromas(
    lut: tuple[tuple, tuple], L: ndarray, hue: ndarray, white_lightness: float) -> ndarray:
    """Returns one chroma for each lightness and hue of two arrays, for `find_max_chroma`"""
    cusps, hues = array(lut[0]), array(lut[1])
    hue = hue % 360
    # The two cusps around each hue, and the hue's place between them. The first cusp, at 0, is never the upper one.
    index = maximum(numpy.searchsorted(hues, hue), 1)
    upper, lower = cusps[index].T, cusps[index - 1].T
    factor = (hue - lower[2]) / (upper[2] - lower[2])
    cusp_lightness, cusp_chroma, _, curvature = lower + factor * (upper - lower)
    # Below the cusp, the edge is a straight line to black. Above it, an arc to white.
    line = L / cusp_lightness * cusp_chroma
    arc = cusp_chroma * find_arc_chroma((white_lightness - L) / (white_lightness - cusp_lightness), curvature)
    return where((L > 0) & (L < white_lightness), where(L <= cusp_lightness, line, arc), 0.0)


def intersect_ray_with_cube(start: Triplet, end: Triplet, low: float, high: float) -> TupleTriplet | None:
    """### Finds where a ray from `start` toward `end` meets the surface of a cube, with the slab method

    ### Args:
        `start` (Triplet): The start of the ray, inside the cube
        `end` (Triplet): A point the ray goes through
        `low` (float): The lowest value of the cube on each axis
        `high` (float): The highest value of the cube on each axis

    ### Returns:
        TupleTriplet | None: The intersection, or None if the ray misses the cube or is too short

    ### References:
        - CSS Color 4, 14.2.6: https://www.w3.org/TR/css-color-4/#pseudo-raytrace
    """
    near, far = -inf, inf
    direction = tuple(b - a for a, b in zip(start, end))
    # The longest step and the largest value tell a ray from rounding error
    length = max(abs(i) for i in direction)
    magnitude = max(abs(i) for i in (*start, *end))
    for origin, step in zip(start, direction):
        if step != 0:
            # Where the ray crosses the two faces of this axis
            first, second = (low - origin) / step, (high - origin) / step
            near, far = max(min(first, second), near), min(max(first, second), far)
        # Only a step of exactly 0 is parallel to the faces
        elif not low <= origin <= high:
            return None
    # 1e-12 is for 64-bit floats: closer endpoints differ by no more than their rounding
    if length <= magnitude * 1e-12 or near > far or far < 0:
        return None
    # The first intersection in the direction start -> end
    if near < 0:
        near = far
    if not isfinite(near):
        return None
    return tuple(origin + step * near for origin, step in zip(start, direction))


def intersect_rays_with_cube(
    start: Triplet, end: Triplet, low: float, high: float) -> tuple[tuple[ndarray, ...], ndarray]:
    """### Finds where many rays meet the surface of a cube, as `intersect_ray_with_cube` does for one ray

    ### Args:
        `start` (Triplet): The starts of the rays, inside the cube, as one array for each axis
        `end` (Triplet): A point that each ray goes through, in the same form
        `low` (float): The lowest value of the cube on each axis
        `high` (float): The highest value of the cube on each axis

    ### Returns:
        tuple[tuple[ndarray, ...], ndarray]: The intersections in the same form, and an array that \
            tells which rays have one. The others get their start.

    ### References:
        - CSS Color 4, 14.2.6: https://www.w3.org/TR/css-color-4/#pseudo-raytrace
    """
    near, far = numpy.full(len(start[0]), -inf), numpy.full(len(start[0]), inf)
    is_hit = numpy.ones(len(start[0]), bool)
    direction = [b - a for a, b in zip(start, end)]
    length = numpy.max(numpy.abs(direction), axis=0)
    magnitude = numpy.max(numpy.abs([*start, *end]), axis=0)
    for origin, step in zip(start, direction):
        is_parallel = step == 0
        divisor = where(is_parallel, 1.0, step)
        first, second = (low - origin) / divisor, (high - origin) / divisor
        near = where(is_parallel, near, maximum(numpy.minimum(first, second), near))
        far = where(is_parallel, far, numpy.minimum(maximum(first, second), far))
        is_hit &= ~is_parallel | ((low <= origin) & (origin <= high))
    is_hit &= (length > magnitude * 1e-12) & (near <= far) & (far >= 0)
    near = where(near < 0, far, near)
    is_hit &= numpy.isfinite(near)
    near = where(is_hit, near, 0.0)
    return tuple([origin + step * near for origin, step in zip(start, direction)]), is_hit


def map_by_binary_search(space: RGBGamut, L: float, C: float, H: float) -> TupleTriplet:
    """### Maps an OkLCh color outside the gamut with CSS Color 4's binary search, see \
        `GamutMapping.BINARY_SEARCH`

    ### Args:
        `space` (RGBGamut): The gamut to map into
        `L`, `C`, `H` (float): The OkLCh color, with the hue in radians and L between black's and white's

    ### Returns:
        TupleTriplet: The encoded R, G, B on the 0-1 scale

    ### References:
        - CSS Color 4, 14.2.2: https://www.w3.org/TR/css-color-4/#pseudo-binsearch
    """
    jnd, epsilon = 0.02, 0.0001
    current = (L, C, H)
    clipped = space.clip(space.to_linear(current))
    if space.get_delta(clipped, current) < jnd:
        return clipped

    # The binary search on the chroma, CSS Color 4, 14.2.2, steps 15-19
    low, high, low_in_gamut = 0.0, C, True
    while high - low > epsilon:
        chroma = (low + high) / 2
        current = (L, chroma, H)
        if low_in_gamut and space.is_in_gamut(space.to_linear(current)):
            low = chroma
            continue
        clipped = space.clip(space.to_linear(current))
        difference = space.get_delta(clipped, current)
        if difference < jnd:
            # Close enough to the JND: the clipped color is the answer
            if jnd - difference < epsilon:
                return clipped
            low_in_gamut = False
            low = chroma
        else:
            high = chroma
    return clipped


def map_array_by_binary_search(space: RGBGamut, L: ndarray, C: ndarray, H: ndarray) -> ndarray:
    """### Maps many OkLCh colors outside the gamut, as `map_by_binary_search` does with one

    ### Args:
        `space` (RGBGamut): The gamut to map into
        `L`, `C`, `H` (ndarray): The OkLCh colors, with the hues in radians and L between black's and white's

    ### Returns:
        ndarray: The encoded R, G, B on the 0-1 scale, one row for each of them

    ### References:
        - CSS Color 4, 14.2.2: https://www.w3.org/TR/css-color-4/#pseudo-binsearch
    """
    jnd, epsilon = 0.02, 0.0001
    results = array(space.clip(space.to_linear((L, C, H))))
    # Each color takes a different number of steps, so these arrays hold only the ones that aren't finished.
    # `index` has their places in the results.
    index = (space.get_delta(results, (L, C, H)) >= jnd).nonzero()[0]
    L, H, low, high, low_in_gamut = L[index], H[index], zeros(index.size), C[index], numpy.ones(index.size, bool)
    while True:
        is_searching = high - low > epsilon
        if not is_searching.any():
            return results
        index, L, H, low, high, low_in_gamut = [
            i[is_searching] for i in (index, L, H, low, high, low_in_gamut)]
        chroma = (low + high) / 2
        linear = space.to_linear((L, chroma, H))
        is_inside = low_in_gamut & space.is_in_gamut(linear)
        rest = (~is_inside).nonzero()[0]
        clipped = array(space.clip([i[rest] for i in linear]))
        results[:, index[rest]] = clipped
        # A color inside the gamut has the difference 0, so its search goes on with more chroma too
        difference = zeros(index.size)
        difference[rest] = space.get_delta(clipped, (L[rest], chroma[rest], H[rest]))
        is_close = difference < jnd
        low_in_gamut &= is_inside | ~is_close
        low, high = where(is_close, chroma, low), where(is_close, high, chroma)
        # Close enough to the JND: an empty range ends the search
        high = where(is_close & (jnd - difference < epsilon), low, high)


def map_by_edge_seeker(space: RGBGamut, lut: tuple[tuple, tuple], L: float, C: float, H: float) -> TupleTriplet:
    """### Maps an OkLCh color outside the gamut with CSS Color 4's EdgeSeeker, see `GamutMapping.EDGE_SEEKER`

    ### Args:
        `space` (RGBGamut): The gamut to map into
        `lut` (tuple[tuple, tuple]): The space's table, from `RGBGamut.edge_seeker_lut`
        `L`, `C`, `H` (float): The OkLCh color, with the hue in radians and L between black's and \
            white's, or one array for each of them

    ### Returns:
        TupleTriplet: The encoded R, G, B on the 0-1 scale

    ### References:
        - CSS Color 4, 14.2.4: https://www.w3.org/TR/css-color-4/#pseudo-edgeseeker
    """
    # The table's hues are in degrees
    max_chroma = find_max_chroma(lut, L, H * 180 / pi, space.white_lightness)
    chroma = numpy.minimum(C, max_chroma) if isinstance(C, ndarray) else min(C, max_chroma)
    # The table is an approximation, so the clipping removes what's left outside the gamut
    return space.clip(space.to_linear((L, chroma, H)))


def map_by_ray_trace(space: RGBGamut, L: float, C: float, H: float) -> TupleTriplet:
    """### Maps an OkLCh color outside the gamut with CSS Color 4's Ray Trace, see `GamutMapping.RAY_TRACE`

    ### Args:
        `space` (RGBGamut): The gamut to map into
        `L`, `C`, `H` (float): The OkLCh color, with the hue in radians and L between black's and white's

    ### Returns:
        TupleTriplet: The encoded R, G, B on the 0-1 scale

    ### References:
        - CSS Color 4, 14.2.6: https://www.w3.org/TR/css-color-4/#pseudo-raytrace
    """
    low, high = space.cube
    # The anchor is the gray of the same lightness and hue. Rounding can leave it a little outside the cube.
    anchor = tuple(min(max(i, low), high) for i in space.to_linear((L, 0.0, H)))
    linear = last = space.to_linear((L, C, H))
    for attempt in range(4):
        if attempt:
            # Puts the color back on the line of the original lightness and hue
            linear = space.to_linear((L, space.to_OkLCh(linear)[1], H))
        intersection = intersect_ray_with_cube(anchor, linear, low, high)
        # No intersection: the ray got too short, so the last one is kept
        if intersection is None:
            linear = last
            break
        # A corrected color inside the cube is a closer anchor. The 1e-12 (for 64-bit floats) keeps the ray
        # from getting too short.
        if attempt and all(low + 1e-12 < i < high - 1e-12 for i in linear):
            anchor = linear
        linear = last = intersection
    # The clipping removes the float noise
    return space.clip(linear)


def map_array_by_ray_trace(space: RGBGamut, L: ndarray, C: ndarray, H: ndarray) -> TupleTriplet:
    """### Maps many OkLCh colors outside the gamut, as `map_by_ray_trace` does with one

    ### Args:
        `space` (RGBGamut): The gamut to map into
        `L`, `C`, `H` (ndarray): The OkLCh colors, with the hues in radians and L between black's and white's

    ### Returns:
        TupleTriplet: The encoded R, G, B on the 0-1 scale, as one array for each of them

    ### References:
        - CSS Color 4, 14.2.6: https://www.w3.org/TR/css-color-4/#pseudo-raytrace
    """
    low, high = space.cube
    anchor = [numpy.clip(i, low, high) for i in space.to_linear((L, 0.0, H))]
    linear = space.to_linear((L, C, H))
    # A color whose ray got too short is finished. It keeps its last intersection.
    is_active = numpy.ones(len(L), bool)
    for attempt in range(4):
        end = space.to_linear((L, space.to_OkLCh(linear)[1], H)) if attempt else linear
        intersection, is_hit = intersect_rays_with_cube(anchor, end, low, high)
        is_active &= is_hit
        if attempt:
            is_inside = numpy.all([(low + 1e-12 < i) & (i < high - 1e-12) for i in end], axis=0)
            anchor = [where(is_inside, i, j) for i, j in zip(end, anchor)]
        linear = [where(is_active, i, j) for i, j in zip(intersection, linear)]
    return space.clip(linear)


def map_gamut(
    RGB: Triplet,
    color_space: ColorSpace,
    adaptation: Adaptation,
    mapping: GamutMapping,
    matrix_source: MatrixSource,
    **kwargs) -> TupleTriplet:
    """### Maps linear R, G, B into the gamut of their color space, as `Gamut.MAP` describes, and encodes them

    The chroma is lowered in OkLCh, at the same lightness and hue, with the algorithm `mapping` picks. \
        A color inside the gamut is only encoded. A color at least as light as the white of the space \
        (encoded 1, 1, 1) gives that white, and one of Oklab lightness 0 or less gives black (linear 0, 0, 0).

    ### Args:
        `RGB` (Triplet): Linear R, G, B of `color_space`, possibly outside its gamut, or one array for each of them
        `color_space` (ColorSpace): The color space of the values
        `adaptation` (Adaptation): The adaptation method from the white of `color_space` to Oklab's white
        `mapping` (GamutMapping): The algorithm, see `GamutMapping`
        `matrix_source` (MatrixSource): Where the matrices of the color space come from
        `kwargs`: The options of the color space's transfer function

    ### Raises:
        ValueError: With `EDGE_SEEKER`, for a color space its table can't be built for

    ### Returns:
        TupleTriplet: The encoded R, G, B on the 0-1 scale

    ### References:
        - CSS Color 4, 14.2: https://www.w3.org/TR/css-color-4/#css-gamut-mapping
    """
    space = get_RGB_gamut(color_space, adaptation, tuple(sorted(kwargs.items())), matrix_source)
    # EdgeSeeker's table is found or built first, so a color space it can't map into raises for every color
    lut = space.edge_seeker_lut if mapping == GamutMapping.EDGE_SEEKER else None

    if isinstance(RGB[0], ndarray):
        return _map_gamut_arrays(RGB, space, lut, mapping)
    linear = tuple([float(i) for i in RGB])
    # CSS checks the lightness first, but colors inside the gamut must not change (Color.js checks them first
    # too). Near white, Oklab L can be a little above the white's.
    if space.is_in_gamut(linear):
        return space.encode(tuple([max(i, space.lowest) for i in linear]))
    L, C, H = space.to_OkLCh(linear)
    if L >= space.white_lightness:
        return 1.0, 1.0, 1.0
    if L <= 0:
        return space.encode((0.0, 0.0, 0.0))

    if mapping == GamutMapping.EDGE_SEEKER:
        return map_by_edge_seeker(space, lut, L, C, H)
    if mapping == GamutMapping.RAY_TRACE:
        return map_by_ray_trace(space, L, C, H)
    return map_by_binary_search(space, L, C, H)


def _map_gamut_arrays(
    RGB: Triplet, space: RGBGamut, lut: tuple[tuple, tuple] | None, mapping: GamutMapping) -> tuple[ndarray, ...]:
    """Returns one array for each of the encoded R, G and B of many colors, for `map_gamut`"""
    results = array(space.encode([maximum(i, space.lowest) for i in RGB]))
    outside = (~space.is_in_gamut(RGB)).nonzero()[0]
    L, C, H = space.to_OkLCh([i[outside] for i in RGB])
    # Values near the largest float can give a NaN lightness, which none of the next steps replaces
    results[:, outside] = numpy.nan
    results[:, outside[L >= space.white_lightness]] = 1.0
    results[:, outside[L <= 0]] = array(space.encode((0.0, 0.0, 0.0)))[:, None]

    rest = (L > 0) & (L < space.white_lightness)
    L, C, H = L[rest], C[rest], H[rest]
    if mapping == GamutMapping.EDGE_SEEKER:
        mapped = map_by_edge_seeker(space, lut, L, C, H)
    elif mapping == GamutMapping.RAY_TRACE:
        mapped = map_array_by_ray_trace(space, L, C, H)
    else:
        mapped = map_array_by_binary_search(space, L, C, H)
    results[:, outside[rest]] = mapped
    return tuple(results)


def encode_linear_RGB(
    RGB: Triplet,
    color_space: ColorSpace,
    gamut: Gamut,
    mapping: GamutMapping,
    adaptation: Adaptation,
    matrix_source: MatrixSource,
    **kwargs) -> TupleTriplet:
    """### Encodes linear R, G, B with the transfer function of their color space. `Gamut.CLIP` raises \
        them to its lowest linear value first, and `Gamut.MAP` maps them into its gamut (see `map_gamut`).

    ### Args:
        `RGB` (Triplet): Linear R, G, B of `color_space`, possibly outside its gamut
        `color_space` (ColorSpace): The color space of the values
        `gamut` (Gamut): What a color outside the gamut gets. The caller applies the rest of it to \
            the encoded values, with `apply_gamut`.
        `mapping` (GamutMapping): The algorithm of `MAP`
        `adaptation` (Adaptation): The adaptation method from the white of `color_space` to Oklab's white, for `MAP`
        `matrix_source` (MatrixSource): Where the matrices of the color space come from, for `MAP`
        `kwargs`: The options of the color space's transfer function

    ### Returns:
        TupleTriplet: The encoded R, G, B on the 0-1 scale
    """
    if gamut == Gamut.MAP:
        return map_gamut(RGB, color_space, adaptation, mapping, matrix_source, **kwargs)
    # CLIP: out-of-gamut values below the color space's lowest linear value (0 for most) are raised
    # to it here, and the encoded values are clipped to 0-1 by apply_gamut, so linear values above 1
    # (the highlights of scene-referred spaces) are still encoded
    if gamut == Gamut.CLIP:
        lowest = CS[color_space].linear_minimum
        if isinstance(RGB[0], ndarray):
            RGB = [maximum(i, lowest) for i in RGB]
        else:
            RGB = [max(i, lowest) for i in RGB]
    return CS[color_space].transfer_kernel(RGB, **kwargs)


def map_encoded_RGB(
    RGB: Triplet,
    color_space: ColorSpace,
    adaptation: Adaptation,
    mapping: GamutMapping,
    matrix_source: MatrixSource,
    **kwargs) -> TupleTriplet:
    """### Maps encoded R, G, B values outside 0-1 into the gamut of their color space, as `Gamut.MAP` describes

    The values are decoded and mapped in linear light. Values inside 0-1 come back as they are, so they stay exact.

    ### Args:
        `RGB` (Triplet): Encoded R, G, B on the 0-1 scale, possibly outside it, or one array for each of them
        `color_space` (ColorSpace): The color space of the values
        `adaptation` (Adaptation): The adaptation method from the white of `color_space` to Oklab's white
        `mapping` (GamutMapping): The algorithm, see `GamutMapping`
        `matrix_source` (MatrixSource): Where the matrices of the color space come from
        `kwargs`: The options of the color space's transfer function

    ### Returns:
        TupleTriplet: R, G, B on the 0-1 scale
    """
    if isinstance(RGB[0], ndarray):
        is_outside = numpy.any([(i < 0) | (i > 1) for i in RGB], axis=0)
        linear = CS[color_space].transfer_kernel(RGB, decode=True, **kwargs)
        mapped = map_gamut([i[is_outside] for i in linear], color_space, adaptation, mapping, matrix_source, **kwargs)
        results = array(RGB, float)
        results[:, is_outside] = mapped
        return tuple(results)
    RGB = tuple(float(i) for i in RGB)
    if all(0 <= i <= 1 for i in RGB):
        return RGB
    linear = CS[color_space].transfer_kernel(RGB, decode=True, **kwargs)
    return map_gamut(linear, color_space, adaptation, mapping, matrix_source, **kwargs)
