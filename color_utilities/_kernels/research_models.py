"""The math of the research hue models, HCL and IHLS, with no checks and no formatting"""
# pylint: disable=invalid-name
from math import atan, atan2, copysign, cos, exp, inf, isfinite, pi, radians, sin, sqrt, tan
from typing import Final

from .._internal import numeric
from ..data.constants import YCBCR_WEIGHTS
from ..options import YCbCrStandard


WEIGHT_R: Final[float] = YCBCR_WEIGHTS[YCbCrStandard.BT_709][0]
WEIGHT_G: Final[float] = YCBCR_WEIGHTS[YCbCrStandard.BT_709][1]
WEIGHT_B: Final[float] = YCBCR_WEIGHTS[YCbCrStandard.BT_709][2]
MATRIX_RGB_TO_YC1C2: Final[tuple] = (
    (WEIGHT_R, WEIGHT_G, WEIGHT_B),
    (1.0, -0.5, -0.5),
    (0.0, -sqrt(3) / 2, sqrt(3) / 2))
# The inverse, solved by hand: numpy's has rounding errors, such as 1.0000000000000002 for 1
MATRIX_YC1C2_TO_RGB: Final[tuple] = (
    (1.0, 1 - WEIGHT_R, (WEIGHT_G - WEIGHT_B) / sqrt(3)),
    (1.0, -WEIGHT_R, (WEIGHT_G - WEIGHT_B - 1) / sqrt(3)),
    (1.0, -WEIGHT_R, (WEIGHT_G - WEIGHT_B + 1) / sqrt(3)))


def RGB_to_HCL(R: float, G: float, B: float, gamma: float, Y0: float) -> tuple[float, float, float]:
    """### Returns the HCL values of an RGB color, by the method of Sarifuddin and Missaoui (2005)

    ### Args:
        `R` (float): Red, 0 or more
        `G` (float): Green, on the scale of red
        `B` (float): Blue, on the scale of red
        `gamma` (float): The paper's correction factor, 0 or more
        `Y0` (float): Divides `gamma`, above 0

    ### Returns:
        tuple[float, float, float]: Hue in radians (above -pi, up to pi), Chroma and Luminance, on the scale of \
            R, G and B. A gray gets the hue 0.

    ### Raises:
        ValueError: If gamma / Y0 is so large that C or L overflows

    ### References:
        - https://en.wikipedia.org/wiki/HCL_color_space
        - https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
        - The author's code: https://www.mathworks.com/matlabcentral/fileexchange/133897-rgb2hcl
    """
    # Equation numbers are from Sarifuddin & Missaoui (2005), linked in the docstring
    min_ = min(R, G, B)
    max_ = max(R, G, B)
    # Q = e^(alpha * gamma) with alpha = Min / Max / Y0 (eq. 1). Grays use it too: the paper puts
    # white's L at 135. Only black (Max = 0) needs a value; any alpha gives it L = C = 0.
    alpha = 0 if max_ == 0 else (min_ / max_) / Y0
    try:
        Q = exp(alpha * gamma)
    except OverflowError:
        Q = inf

    # Eq. 3. For R == G the angle is atan(+-inf) = +-90 degrees. Grays have no hue and get 0.
    if R != G:
        H = atan((G - B) / (R - G))
    else:
        H = 0 if G == B else copysign(pi / 2, G - B)

    # To allow hue values to vary in a larger interval going from -180 to 180 degrees (eq. 5).
    # The paper prints 3/4 H - 180 for the last case. The author's own RGB2HCL code uses 2/3 H - pi,
    # which joins up with blue at -120 degrees.
    if R < G:
        H = 2/3 * H - pi if G < B else pi + 4/3 * H
    else:
        H = 4/3 * H if G < B else 2/3 * H

    C = Q/3 * (abs(R - G) + abs(G - B) + abs(B - R))
    # Eq. 1 prints (1 - Q), but the paper's own range for Max = 255 (L from 128 to 135) needs (Q - 1),
    # which is also what the author's RGB2HCL code uses.
    L = (Q * max_ + (Q - 1) * min_) / 2

    # if min_ == 0 and 0 < max_ < 256:
        # 0 < L <= 128
    # if max_ == 255 and 0 < min_  < 255:
        # if gamma == 1:
            # 128 < L <= 130
        # elif gamma == 10:
            # 128 < L <= 154.5
        # elif gamma == 30:
            # 128 < L <= 216.5

    # No source limits gamma, but floats do: a gray with an infinite Q gives inf * 0 = NaN for C
    if not (isfinite(C) and isfinite(L)):
        raise ValueError(f"gamma / Y0 = {gamma / Y0} is too large for this color: C or L overflows!")
    return H, C, L


def HCL_to_RGB(
    H: float,
    C: float,
    L: float,
    gamma: float,
    Y0: float,
    exact: bool) -> tuple[float, float, float]:
    """### Returns the R, G, B values of an HCL color, by the method of Sarifuddin and Missaoui (2005)

    ### Args:
        `H` (float): Hue in radians, above -pi, up to pi
        `C` (float): Chroma, 0 or more
        `L` (float): Luminance, 0 or more, on the scale of the chroma
        `gamma` (float): The paper's correction factor, 0 or more
        `Y0` (float): Divides `gamma`, above 0
        `exact` (bool): Whether to find Q exactly instead of using the author's one-step estimate

    ### Returns:
        tuple[float, float, float]: Red, Green, Blue, on the scale of C and L. Not every chroma and luminance \
            fit every hue, so the values can be outside the RGB range.

    ### Raises:
        ValueError: If gamma / Y0 is so large that Q overflows

    ### References:
        - https://en.wikipedia.org/wiki/HCL_color_space
        - https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
        - The author's code: https://www.mathworks.com/matlabcentral/fileexchange/133902-hcl2rgb
    """
    # Black: 3C / 4L would be 0 / 0
    if L == 0:
        return 0.0, 0.0, 0.0

    # The paper gives no inverse. These are the equations of the author's HCL2RGB code (linked in
    # the docstring), which colour-science's HCL_to_RGB also uses.
    # Min and Max follow exactly from eq. 1 and 2 once Q is known, but Q = e^(gamma * Min / (Max * Y0))
    # depends on them. The author estimates Min / Max as 1 - 3C / 4L, which is exact only for Q = 1
    # (off by up to 0.055 of an 8-bit code). With `exact`, iterate from that estimate to the exact Q.
    # With the paper's gamma and Y0 it takes at most 7 steps (12 for gamma = 30).
    # No source limits gamma, but floats do: near e^710, exp() overflows, or 4Q and 2Q become inf and
    # give 0 / 0 for Min / Max
    try:
        Q = exp((1 - (3*C) / (4*L)) * gamma/Y0)
        for _ in range(100 if exact else 1):
            min_ = (4*L - 3*C) / (4*Q - 2)
            max_ = min_ + (3*C) / (2*Q)
            Q_next = exp(min_ / max_ * gamma/Y0)
            if abs(Q_next - Q) <= 1e-15:
                break
            Q = Q_next
    except (OverflowError, ZeroDivisionError):
        raise ValueError(f"gamma / Y0 = {gamma / Y0} is too large for this color: Q overflows!") from None

    # Six 60 degree sectors of H
    if 0 <= H <= radians(60):
        R = max_
        G = (max_ * (tan(3/2 * H)) + min_) / (1 + tan(3/2 * H))
        B = min_
    elif radians(60) < H <= radians(120):
        R = (max_ * (1 + tan(3/4 * (H - pi))) - min_) / tan(3/4 * (H - pi))
        G = max_
        B = min_
    elif radians(120) < H <= pi: # radians(180)
        R = min_
        G = max_
        B = max_ * (1 + tan(3/4 * (H - pi))) - min_ * tan(3/4 * (H - pi))
    elif radians(-60) <= H < 0:
        R = max_
        G = min_
        B = min_ * (1 + tan(3/4 * H)) - max_ * tan(3/4 * H)
    elif radians(-120) <= H < radians(-60):
        a, b = (min_ * (1 + tan(3/4 * H)) - max_), tan(3/4 * H)
        R = 0 if b == 0 else a / b
        G = min_
        B = max_
    else:   # -pi < H < radians(-120)
        R = min_
        G = (min_ * (tan(3/2 * (H + pi))) + max_) / (1 + tan(3/2 * (H + pi)))
        B = max_
    return R, G, B


def RGB_to_IHLS(R: float, G: float, B: float) -> tuple[float, float, float]:
    """### Returns the IHLS values of an RGB color

    ### Args:
        `R` (float): Red in range 0-1
        `G` (float): Green in range 0-1
        `B` (float): Blue in range 0-1

    ### Returns:
        tuple[float, float, float]: Hue in radians (0 to 2 pi, 2 pi excluded), Luminance and Saturation, in \
            range 0-1. A gray gets the hue 0.

    ### References:
        - https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
        - https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf
    """
    Y, C1, C2 = numeric.apply_matrix(MATRIX_RGB_TO_YC1C2, (R, G, B))
    # The same angle as the paper's arccos(C1 / C), or 2 pi minus it for C2 > 0, but arccos loses precision
    # next to the hues 0 and pi. Grays (C1 = C2 = 0) have no hue and get 0.
    H = numeric.wrap_hue(atan2(-C2, C1), 2 * pi)
    S = max(R, G, B) - min(R, G, B)
    return H, Y, S


def IHLS_to_RGB(H: float, Y: float, S: float) -> tuple[float, float, float]:
    """### Returns the R, G, B values of an IHLS color

    ### Args:
        `H` (float): Hue in radians, 0 to 2 pi
        `Y` (float): Luminance in range 0-1
        `S` (float): Saturation in range 0-1

    ### Returns:
        tuple[float, float, float]: Red, Green, Blue. Not every luminance and saturation fit every hue, so the \
            values can be outside the RGB range.

    ### References:
        - https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
        - https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf
    """
    k = H // (pi/3)
    Hs = H - k * (pi/3)
    C = sqrt(3) * S / (2 * sin(2 * (pi/3) - Hs))
    C1 = C * cos(H)
    C2 = -C * sin(H)
    return numeric.apply_matrix(MATRIX_YC1C2_TO_RGB, (Y, C1, C2))
