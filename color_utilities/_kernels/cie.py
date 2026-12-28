"""The math of the CIE color spaces, with no checks and no formatting"""
# pylint: disable=invalid-name


def get_UCS_chromaticity(X: float, Y: float, Z: float) -> tuple[float, float]:
    """### Returns the CIE 1976 UCS chromaticity u', v' of X, Y, Z (CIE 015:2018, 8.1)

    Black has no chromaticity and gives (0, 0): CIELUV multiplies it by L*, which is 0 there.

    ### References:
        - CIE 015:2018, 8.1: https://law.resource.org/pub/us/cfr/ibr/inc/ansi/cie.015.2018.pdf
    """
    # u' = 4X / (X + 15Y + 3Z) and v' = 9Y / (X + 15Y + 3Z)
    denominator = X + 15 * Y + 3 * Z
    if denominator == 0:
        return 0.0, 0.0
    return 4 * X / denominator, 9 * Y / denominator
