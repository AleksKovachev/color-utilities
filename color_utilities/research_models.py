"""Conversions between RGB and two hue models made for image analysis research: HCL (Sarifuddin and Missaoui) for \
    finding images by their colors, and IHLS (Hanbury and Serra) for image processing and analysis. For choosing \
    and changing colors, use the hue models of `hue_models` or OkLCh.
"""
# pylint: disable=invalid-name, unpacking-non-sequence
from math import acos, atan, copysign, cos, degrees, exp, inf, isfinite, pi, radians, sin, sqrt, tan

from ._internal import inputs, numeric, outputs
from ._kernels import gamut as gamut_kernels
from ._kernels import hue_models as hue_kernels
from .options import RGBOut, HueOut, Gamut, GamutMapping
from .types import AnyColor, HexOrTuple, HueTriplet, NumericColor, TupleTriplet

__all__ = ["RGB_to_HCL", "HCL_to_RGB", "RGB_to_IHLS", "IHLS_to_RGB"]


def RGB_to_HCL(
    *color: AnyColor,
    gamma: int | float = 3,
    Y0: int | float = 100,
    depth: int = 8,
    output = HueOut.DIRECT) -> TupleTriplet:
    """### Takes an RGB color and returns its HCL (Hue, Chroma, Luminance) representation \
        according to Sarifuddin and Missaoui (2005) method.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "c0ffee", "#decaff", consecutive values either int in range 0-255 \
                or float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `gamma` (int | float, optional): The paper's correction factor, which scales C and L up as the share \
            of white grows, 0 or more. Defaults to 3, the paper's value.
        `Y0` (int | float, optional): Divides `gamma`, above 0: only gamma / Y0 matters. Defaults to 100, \
            the paper's value.
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format of H, see `HueOut`. C and L aren't scaled: their \
            range depends on `gamma` and `Y0`, and only `ROUND` rounds them. With the defaults and 8 bits, \
            C is up to 170 and L up to about 135.

    #### N/B: This is Sarifuddin & Missaoui's HCL, calculated directly from RGB. It isn't CIE LCh(uv) or \
        LCh(ab), the polar forms of CIELUV and CIELAB, which some libraries also call HCL.

    ### Returns:
        TupleTriplet: Hue (degrees), Chroma, Luminance

    ### Raises:
        TypeError: If `gamma` or `Y0` isn't an int or a float
        ValueError: If `gamma` is below 0, `Y0` isn't above 0, or gamma / Y0 is so large that C or L \
            overflows (from about 700 with 8 bits, a little less at higher depths)

    #### N/B : Don't compare the results with the colour science library! While the formula is the same, their return \
        value for Hue is in radians ~[-pi, pi] while this one is in degrees [0, 359]

    ### References:
        - https://en.wikipedia.org/wiki/HCL_color_space
        - https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
        - The author's code: https://www.mathworks.com/matlabcentral/fileexchange/133897-rgb2hcl
    """
    gamma, Y0 = inputs.check_numbers((gamma, Y0), 2, "gamma and Y0")
    inputs.check_limits((gamma,), ((0, inf),), ("gamma",))
    if Y0 <= 0:
        raise ValueError(f"Y0 must be above 0, got {Y0}!")

    # Check color integrity
    if output in {HueOut.NORMALIZED, HueOut.HALF_NORMALIZED}:
        R, G, B = inputs.check_color(color, depth=depth, normalized=True)
    else:
        R, G, B = inputs.check_color(color, depth=depth)

    # Equation numbers are from Sarifuddin & Missaoui (2005), linked in the docstring
    min_ = min(R, G, B)
    max_ = max(R, G, B)
    # Q = e^(alpha * gamma) with alpha = Min / Max / Y0 (eq. 1). Greys use it too: the paper puts
    # white's L at 135. Only black (Max = 0) needs a value; any alpha gives it L = C = 0.
    alpha = 0 if max_ == 0 else (min_ / max_) / Y0
    try:
        Q = exp(alpha * gamma)
    except OverflowError:
        Q = inf  # The check of C and L below rejects it

    # Eq. 3. For R == G the angle is atan(+-inf) = +-90 degrees. Greys have no hue and get 0.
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
    # 0-360 degrees like the other hue outputs: red 0, yellow 60, green 120, cyan 180, blue 240,
    # magenta 300 (the paper's figure 3-d). A tiny negative angle gives 360.0, which is 0.
    H = float(numeric.wrap_hue(degrees(H)))

    C = float(Q/3 * (abs(R - G) + abs(G - B) + abs(B - R)))
    # Eq. 1 prints (1 - Q), but the paper's own range for Max = 255 (L from 128 to 135) needs (Q - 1),
    # which is also what the author's RGB2HCL code uses.
    L = float((Q * max_ + (Q - 1) * min_) / 2)
    # No source limits gamma, but floats do: a grey with an infinite Q gives inf * 0 = NaN for C
    if not (isfinite(C) and isfinite(L)):
        raise ValueError(f"gamma / Y0 = {gamma / Y0} is too large for this color: C or L overflows!")

    # if min_ == 0 and 0 < max_ < 256:
        # 0 < L <= 128
    # if max_ == 255 and 0 < min_  < 255:
        # if gamma == 1:
            # 128 < L <= 130
        # elif gamma == 10:
            # 128 < L <= 154.5
        # elif gamma == 30:
            # 128 < L <= 216.5

    match output:
        case HueOut.ROUND:
            return numeric.round_half_up(H) % 360, numeric.round_half_up(C), numeric.round_half_up(L)
        case HueOut.NORMALIZED:
            return H/360, C, L
        case HueOut.HALF_NORMALIZED:
            return H, C, L
        case HueOut.DIRECT:
            return H, C, L
        case _:
            raise TypeError("Wrong output type!")


def HCL_to_RGB(
    *HCL: NumericColor,
    gamma: int | float = 3,
    Y0: int | float = 100,
    exact: bool = True,
    depth: int = 8,
    big_float: bool = True,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Takes an HCL color (Sarifuddin and Missaoui (2005) method) and returns its RGB representation.
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HCL` (NumericColor): Hue, Chroma, Luminance either H in int range 0-359, CL range 0-255, \
                H in int range 0-359, CL float in range 0-1 or floats range 0-1 or a tuple/list with the same values.
        `gamma` (int | float, optional): The paper's correction factor, which scales C and L up as the share \
            of white grows, 0 or more. Defaults to 3, the paper's value.
        `Y0` (int | float, optional): Divides `gamma`, above 0: only gamma / Y0 matters. Defaults to 100, \
            the paper's value.
        `exact` (bool, optional): Whether to find Q exactly (RGB -> HCL -> RGB returns the same color to \
            within 1e-12). False uses the author's one-step estimate, which takes about 40% less time but is \
            off by up to 0.055 of an 8-bit code. Defaults to True.
        `depth` (int | float): The bit depth of the output RGB values, which also sets the scale of int (and \
            big float) C and L, as `RGB_to_HCL` gives them for the same depth. Defaults to 8-bit (range 0-255)
        `big_float` (bool, optional): Whether float C and L are in range 0-255 (and a float H in degrees) \
            rather than in range 0-1 (H too, when it's a float). Defaults to True.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: This is Sarifuddin & Missaoui's HCL, calculated directly from RGB. It isn't CIE LCh(uv) or \
        LCh(ab), the polar forms of CIELUV and CIELAB, which some libraries also call HCL.

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### Raises:
        TypeError: If `gamma` or `Y0` isn't an int or a float
        ValueError: If `gamma` is below 0, `Y0` isn't above 0, or gamma / Y0 is so large that Q overflows \
            (from about 700)

    ### References:
        - https://en.wikipedia.org/wiki/HCL_color_space
        - https://web.archive.org/web/20190220074017/http://pdfs.semanticscholar.org/206c/a4c4bb4a5b6c7b614b8a8f4461c0c6b87710.pdf
        - The author's code: https://www.mathworks.com/matlabcentral/fileexchange/133902-hcl2rgb
    """
    gamma, Y0 = inputs.check_numbers((gamma, Y0), 2, "gamma and Y0")
    inputs.check_limits((gamma,), ((0, inf),), ("gamma",))
    if Y0 <= 0:
        raise ValueError(f"Y0 must be above 0, got {Y0}!")

    H, C, L = inputs.check_HCL(HCL, big_float=big_float, depth=depth)

    # Black: 3C / 4L would be 0 / 0
    if L == 0:
        return outputs.return_RGB((0.0, 0.0, 0.0), normalized_input=True, depth=depth, output=output)

    # The paper gives no inverse. These are the equations of the author's HCL2RGB code (linked in
    # the docstring), which colour-science's HCL_to_RGB also uses.
    # Min and Max follow exactly from eq. 1 and 2 once Q is known, but Q = e^(gamma * Min / (Max * Y0))
    # depends on them. The author estimates Min / Max as 1 - 3C / 4L, which is exact only for Q = 1
    # (off by up to 0.055 of an 8-bit code). With `exact`, iterate from that estimate to the exact Q.
    # With the defaults it takes at most 7 steps (12 for gamma = 30).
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

    # Six 60 degree sectors of H, in radians (-pi < H <= pi)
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

    return outputs.return_RGB((R, G, B), normalized_input=True, depth=depth, output=output)


def RGB_to_IHLS(*color: AnyColor, depth: int = 8, output = HueOut.ROUND) -> HueTriplet:
    """### Takes an RGB color and returns its IHLS (Improved HLS: Hue, Luminance, Saturation) representation
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `color` (AnyColor): String "dec0de", "#0ff1ce", consecutive values either int in range 0-255 or \
                float in range 0-1 or an RGB list/tuple(R, G, B) with the same values
        `depth` (int | float): The bit depth of the input RGB values. Defaults to 8-bit (range 0-255)
        `output` (HueOut, optional): The output format, see `HueOut`.

    #### N/B: Don't use round output if the output color is going to be used to further conversion!

    ### Returns:
        HueTriplet: Hue (degrees), Luminance, Saturation

    #### N/B: The Hue differs from the one of HSL, HSV, HSI and the get_hue function by up to about 1.1 degrees, \
        so the rounded values differ for most colors.

    ### References:
        - https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
        - https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf
    """
    # Check color integrity
    R, G, B = inputs.check_color(color, normalized=True, depth=depth)

    Y, C1, C2 = hue_kernels.MATRIX_RGB_TO_YC1C2 @ (R, G, B)
    C = sqrt(C1**2 + C2**2)
    C1C = 0 if C == 0 else C1 / C
    # Greys (C = 0) have no hue and get 0. C1 = 0 with C > 0 is a real angle: acos(0) = 90 degrees.
    acos_C1_C2 = 0 if C == 0 else acos(C1C)

    H = pi*2 - acos_C1_C2 if C2 > 0 else acos_C1_C2
    S = max(R, G, B) - min(R, G, B)

    return outputs.return_HSW((degrees(H), Y*100, S*100), output=output)


def IHLS_to_RGB(
    *HYS: NumericColor,
    depth: int = 8,
    gamut = Gamut.CLIP,
    mapping = GamutMapping.BINARY_SEARCH,
    output = RGBOut.ROUND) -> HexOrTuple:
    """### Converts IHLS (Improved HLS: Hue, Luminance, Saturation) values to RGB
    #### N/B: All examples below are given for 8-bit color depth that has range 0-255. \
        If you want to use this function with a different depth the actual range is 0-(max value for bit depth).

    ### Args:
        `HYS` (NumericColor): Hue, Luminance, Saturation in either int range H 0-360, LS range 0-100 \
                                    or float range 0-1 or a tuple/list with the same values
        `depth` (int, optional): The bit depth of the output RGB values. Defaults to 8-bit (range 0-255)
        `gamut` (Gamut, optional): What to do with a combination outside the RGB range, see `Gamut`. \
            Defaults to CLIP.
        `mapping` (GamutMapping, optional): The algorithm of `Gamut.MAP`, see `GamutMapping`. Defaults to \
            BINARY_SEARCH.
        `output` (RGBOut, optional): The output format, see `RGBOut`.

    #### N/B: Don't use round if the output color is going to be used to further conversion!

    ### Raises:
        TypeError: If `mapping` isn't a GamutMapping member
        ValueError: With `Gamut.KEEP`, for a color outside the RGB range and a `HEX`, `HEXP` or `ROUND` output

    ### Returns:
        HexOrTuple: Red, Green, Blue

    ### References:
        - https://sites.google.com/site/mcvibot2011sep/Modules/IHLSNHS
        - https://people.cmm.minesparis.psl.eu/users/serra/notes_internes_pdf/NI-230.pdf
    """
    depth = inputs.check_depth(depth)
    if not isinstance(mapping, GamutMapping):
        raise TypeError("mapping must be a GamutMapping member!")
    # Check values integrity
    H, Y, S = inputs.check_HSW(HYS, output=HueOut.HALF_NORMALIZED)
    H = radians(H)

    k = H // (pi/3)
    Hs = H - k * (pi/3)
    C = sqrt(3) * S / (2 * sin(2 * (pi/3) - Hs))
    C1 = C * cos(H)
    C2 = -C * sin(H)

    RGB = hue_kernels.MATRIX_YC1C2_TO_RGB @ (Y, C1, C2)
    # MAP takes the values as sRGB
    if gamut == Gamut.MAP:
        RGB = gamut_kernels.map_encoded_sRGB(RGB, mapping)
    RGB = outputs.apply_gamut(RGB, gamut, output, depth=depth)
    return outputs.return_RGB(RGB, normalized_input=True, depth=depth, clamp=False, output=output)
