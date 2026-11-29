"""A tester module for all functions"""
import math
import random
import unittest

from .constants import *
from color_utilities import *
from color_utilities.color_spaces import COLOR_SPACES, UNCHECKED_COLOR_SPACES


def logg(*args, level=0):
    """Logging based on level of priority"""
    if level <= LOG_LEVEL:
        print(*args)


def convert_hsl_hls(hsl: Sequence) -> tuple:
    """Converts HSL to HLS by swapping the 2 values (SL)"""
    return hsl[0], hsl[2], hsl[1]


def to_direct(color: Sequence, is_rgb: bool = False, depth: int = 8):
    """Converts normalized color to direct output type"""
    if is_rgb:
        return tuple(i * (2**depth - 1) for i in color)
    return color[0] * 360, color[1] * 100, color[2] * 100


def all_close(result: Sequence, expected: Sequence, abs_tol: float) -> bool:
    """Checks if result has the same length as expected and every value is within abs_tol of it"""
    return len(result) == len(expected) and all(
        math.isclose(i, j, abs_tol=abs_tol) for i, j in zip(result, expected))


class TestColorBrightness(unittest.TestCase):
    """Tests for the color brightness calculation methods"""

    def test_brightness_methods(self):
        """Test all brightness methods on the same color"""
        brights = [(BRIGHTNESS_VALUES[method.value - 1][0],
                    get_color_brightness(COLORS['purple']['hex'], method=method))
                    for method in BrightnessMethod]

        logg('\n'*2 + '#'*80 + '\n', level=2)
        for n, (i, k) in enumerate(brights):
            logg(f"{i}{' ' * ((len(brights[3][0]) - len(brights[n][0])) + 4)}{round(k, 3)} %", level=2)
            logg(f"{' ' * ((len(brights[3][0])) + 4)}{k/100}", level=2)
            logg("-"*80, level=2)
            with self.subTest(method=i):
                self.assertEqual(round(k, 3), BRIGHTNESS_VALUES[n][1])
                self.assertAlmostEqual(k / 100, BRIGHTNESS_VALUES[n][2], places=12)


class TestRGBConverters(unittest.TestCase):
    """A tester class for all functions

    ## N/B: HSL/HSV/HSI/HSP to RGB conversions don't always give the exact RGB color that was \
    the result of the opposite conversion. This is because RGB has more colors than all \
    of these representations. For that reason, math.isclose() is being used where needed \
    to account for expected disparity."""

    def test_rgb_to_web_safe(self):
        """Test RGB->Web Safe"""
        self.assertEqual(rgb_to_web_safe(COLORS['blue']['hex']), (102, 102, 204))
        self.assertEqual(rgb_to_web_safe(COLORS['purple']['hexp'], output=RGBOut.HEX), "6633cc")
        self.assertEqual(rgb_to_web_safe(COLORS['gray']['hex'], output=RGBOut.HEXP), "#333333")
        self.assertEqual(rgb_to_web_safe(COLORS['yellow']['rgb'], output=RGBOut.NORMALIZED), (0.6, 0.6, 0.4))
        self.assertEqual(rgb_to_web_safe(COLORS['tan']['normal'], output=RGBOut.ROUND), (255, 204, 153))
        self.assertEqual(rgb_to_web_safe(*COLORS['amber']['rgb'], output=RGBOut.DIRECT), (0, 51, 204))

    def test_hex_to_rgb_and_back(self):
        """Test RGB<->HEX conversion"""
        for color, vals in COLORS.items():
            depth = 10 if color == "red" else 8

            # HEX -> RGB
            self.assertEqual(hex_to_rgb(vals['hex'], depth=depth), tuple(vals['rgb']))
            res = hex_to_rgb(vals['hex'], depth=depth, output=RGBOut.NORMALIZED)
            self.assertTrue(all_close(res, [i / (2 ** depth - 1) for i in vals['rgb']], 1e-12), res)

            # RGB -> HEX
            self.assertEqual(rgb_to_hex(vals['rgb'], depth=depth), vals['hexp'])
            self.assertEqual(rgb_to_hex(*vals['rgb'], depth=depth, pound=True), vals['hexp'])
            self.assertEqual(rgb_to_hex(vals['hex'], depth=depth, pound=False), vals['hex'])
            self.assertEqual(rgb_to_hex(vals['normal'], depth=depth, pound=False), vals['hex'])

    def test_rgb_to_hsl_hls_and_back(self):
        """Test RGB->HSL/HLS conversion"""
        for color, vals in COLORS.items():
            depth = 10 if color == "red" else 8

            # RGB-> HSL
            self.assertEqual(rgb_to_hsl(vals['hex'], depth=depth), vals['hsl'])

            result = zip(rgb_to_hsl(vals['rgb'], depth=depth, output=HueOut.HALF_NORMALIZED), vals['hsl_h-norm'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.005) for i, j in result))

            result = zip(rgb_to_hsl(*vals['rgb'], depth=depth, output=HueOut.NORMALIZED), vals['hsl_norm'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.005) for i, j in result))

            result = zip(rgb_to_hsl(*vals['normal'], depth=depth, output=HueOut.DIRECT), to_direct(vals['hsl_norm']))
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.5) for i, j in result))

            # RGB -> HLS
            self.assertEqual(rgb_to_hls(vals['hexp'], depth=depth), convert_hsl_hls(vals['hsl']))

            expected = convert_hsl_hls(vals['hsl_h-norm'])
            result = zip(rgb_to_hls(vals['rgb'], depth=depth, output=HueOut.HALF_NORMALIZED), expected)
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.005) for i, j in result))

            expected = convert_hsl_hls(vals['hsl_norm'])
            result = zip(rgb_to_hls(*vals['rgb'], depth=depth, output=HueOut.NORMALIZED), expected)
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.005) for i, j in result))

            result = zip(rgb_to_hls(*vals['normal'], depth=depth, output=HueOut.DIRECT), 
                         convert_hsl_hls(to_direct((vals['hsl_norm']))))
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.5) for i, j in result))

            # HSL -> RGB
            expected = vals.get('rgb_expected', vals['rgb'])
            result = zip(hsl_to_rgb(vals['hsl'], depth=depth), expected)
            self.assertTrue(all(math.isclose(i, j, abs_tol=2) for i, j in result))

            self.assertEqual(hsl_to_rgb(*vals['hsl'], depth=depth, output=RGBOut.HEX), vals['hex_expected'])
            self.assertEqual(hsl_to_rgb(*vals['hsl_norm'], depth=depth, output=RGBOut.HEXP), f"#{vals['hex_expected']}")

            result = zip(hsl_to_rgb(vals['hsl_h-norm'], depth=depth, output=RGBOut.NORMALIZED), vals['normal'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.008) for i, j in result))

            result = zip(hsl_to_rgb(vals['hsl_norm'], depth=depth, output=RGBOut.DIRECT), expected)
            self.assertTrue(all(math.isclose(i, j, abs_tol=2.5) for i, j in result))

            # HLS -> RGB
            hls = convert_hsl_hls(vals['hsl'])
            result = zip(hls_to_rgb(hls, depth=depth), expected)
            self.assertTrue(all(math.isclose(i, j, abs_tol=2) for i, j in result))

            self.assertEqual(hls_to_rgb(hls, depth=depth, output=RGBOut.HEX), vals['hex_expected'])
            hls = convert_hsl_hls(vals['hsl_norm'])
            self.assertEqual(hls_to_rgb(hls, depth=depth, output=RGBOut.HEXP), f"#{vals['hex_expected']}")

            result = zip(hls_to_rgb(hls, depth=depth, output=RGBOut.DIRECT), expected)
            self.assertTrue(all(math.isclose(i, j, abs_tol=2.5) for i, j in result))

            hls = convert_hsl_hls(vals['hsl_h-norm'])
            result = zip(hls_to_rgb(hls, depth=depth, output=RGBOut.NORMALIZED), vals['normal'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.008) for i, j in result))

    def test_rgb_to_hsv_and_back(self):
        """Test RGB<->HSV/HSB conversion"""
        for color, vals in COLORS.items():
            depth = 10 if color == "red" else 8

            # RGB -> HSV
            self.assertEqual(rgb_to_hsv(vals['hex'], depth=depth), vals['hsv'])

            result = zip(rgb_to_hsv(vals['hexp'], depth=depth, output=HueOut.NORMALIZED), vals['hsv_norm'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.005) for i, j in result))

            result = zip(rgb_to_hsv(vals['rgb'], depth=depth, output=HueOut.HALF_NORMALIZED), vals['hsv_h-norm'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.005) for i, j in result))

            result = zip(rgb_to_hsv(*vals['normal'], depth=depth, output=HueOut.DIRECT), vals['hsv'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.5) for i, j in result))

            # HSV -> RGB
            expected = vals.get('rgb_expected', vals['rgb'])
            result = zip(hsv_to_rgb(*vals['hsv'], depth=depth), expected)
            self.assertTrue(all(math.isclose(i, j, abs_tol=1) for i, j in result))

            result = zip(hsv_to_rgb(vals['hsv_norm'], depth=depth, output=RGBOut.NORMALIZED), vals['normal'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.006) for i, j in result))

            result = zip(hsv_to_rgb(vals['hsv_h-norm'], depth=depth, output=RGBOut.DIRECT), expected)
            self.assertTrue(all(math.isclose(i, j, abs_tol=1.5) for i, j in result))

            result = hex_to_rgb(hsv_to_rgb(vals['hsv_norm'], depth=depth, output=RGBOut.HEX), depth=depth)
            expected = vals.get('rgb_expected', hex_to_rgb(vals['hex'], depth=depth))
            self.assertTrue(all(math.isclose(i, j, abs_tol=1) for i, j in zip(result, expected)))

    def test_hsv_to_hsl_and_back(self):
        """Test HSV<->HSL conversion"""
        for color, vals in COLORS.items():
            if color == "red":
                continue

            # HSV -> HSL
            result = zip(hsv_to_hsl(vals['hsv']), vals['hsl'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=1) for i, j in result))

            result = zip(hsv_to_hsl(*vals['hsv'], output=HueOut.HALF_NORMALIZED), vals['hsl_h-norm'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.011) for i, j in result))

            result = zip(hsv_to_hsl(vals['hsv_norm'], output=HueOut.NORMALIZED), vals['hsl_norm'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.011) for i, j in result))

            result = zip(hsv_to_hsl(vals['hsv_h-norm'], output=HueOut.DIRECT), to_direct(vals['hsl_norm']))
            self.assertTrue(all(math.isclose(i, j, abs_tol=1.1) for i, j in result))

            # HSL -> HSV
            result = zip(hsl_to_hsv(vals['hsl']), vals['hsv'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=1) for i, j in result))

            result = zip(hsl_to_hsv(vals['hsl'], output=HueOut.HALF_NORMALIZED), vals['hsv_h-norm'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.01) for i, j in result))

            result = zip(hsl_to_hsv(*vals['hsl'], output=HueOut.NORMALIZED), vals['hsv_norm'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.01 ) for i, j in result))

            result = list(zip(hsl_to_hsv(vals['hsl_h-norm'], output=HueOut.DIRECT), to_direct(vals['hsv_norm'])))
            self.assertTrue(all(math.isclose(i, j, abs_tol=1.1) for i, j in result))

    def test_rgb_to_hsi_and_back(self):
        """Test RGB<->HSI conversion"""
        for color, vals in COLORS.items():
            depth = 10 if color == "red" else 8

            # RGB -> HSI
            self.assertEqual(rgb_to_hsi(vals['hexp'], depth=depth), vals['hsi'])

            result = zip(rgb_to_hsi(vals['hexp'], depth=depth, output=HueOut.HALF_NORMALIZED), vals['hsi_h-norm'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.005) for i, j in result))

            result = zip(rgb_to_hsi(vals['hexp'], depth=depth, output=HueOut.NORMALIZED), vals['hsi_norm'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.005) for i, j in result))

            result = zip(rgb_to_hsi(vals['hexp'], depth=depth, output=HueOut.DIRECT), to_direct(vals['hsi_norm']))
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.5) for i, j in result))

            # HSI -> RGB
            tol = 2 if color != "red" else 12.1
            result = zip(hsi_to_rgb(vals['hsi'], depth=depth), vals['rgb'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=tol) for i, j in result))

            result = zip(hsi_to_rgb(vals['hsi_norm'], depth=depth, output=RGBOut.NORMALIZED), vals['normal'])
            self.assertTrue(all(math.isclose(i, j, abs_tol=0.05) for i, j in result))

            expected = to_direct(vals['normal'], True, depth)
            result = zip(hsi_to_rgb(*vals['hsi_norm'], depth=depth, output=RGBOut.DIRECT), expected)
            self.assertTrue(all(math.isclose(i, j, abs_tol=tol) for i, j in result))

            expected = hex_to_rgb(vals['hex'], depth=depth)
            result = hex_to_rgb(hsi_to_rgb(vals['hsi_h-norm'], depth=depth, output=RGBOut.HEX), depth=depth)
            self.assertTrue(all(math.isclose(i, j, abs_tol=tol) for i, j in zip(result, expected)))

    def test_rgb_to_hsp_and_back(self):
        """Test RGB<->HSP conversion"""





# TODO: Change "check_..." to "validate..." function names. Check how to use Pydantic for the checks



class TestCMYKConverters(unittest.TestCase):
    """Tests for the RGB<->CMYK conversions"""

    def test_rgb_to_cmyk(self):
        """Test RGB->CMYK conversion"""
        self.assertEqual(rgb_to_cmyk('7838d5'), (44, 74, 0, 16))

        res = rgb_to_cmyk((151/255, 162/255,  90/255), output=ScaleOut.NORMALIZED)
        expected = (0.06790123456790118, 0.0, 0.4444444444444443, 0.3647058823529412)
        self.assertTrue(all_close(res, expected, 1e-9), res)

    def test_cmyk_to_rgb(self):
        """Test CMYK->RGB conversion"""
        self.assertEqual(cmyk_to_rgb(44, 74, 0, 16), (120, 56, 214))

        res = cmyk_to_rgb(7, 0, 44, 36, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(res, (0.5952, 0.64, 0.3584), 1e-9), res)

        self.assertEqual(cmyk_to_rgb(17, 31, 68, 12, output=RGBOut.HEX), "ba9b48")
        self.assertEqual(cmyk_to_rgb(32, 5, 52, 46, output=RGBOut.HEXP), "#5e8342")

        res = cmyk_to_rgb(0, 10, 20, 30, output=RGBOut.DIRECT)
        self.assertTrue(all_close(res, (178.5, 160.65, 142.8), 1e-9), res)


class TestXYZConverters(unittest.TestCase):
    """Tests for the RGB<->XYZ and XYZ->L*ab conversions

    The expected values are calculated independently of the library: sRGB decoding/encoding and the
    4-decimal RGB<->XYZ matrices of IEC 61966-2-1, and Bradford adaptation to D50 (from xyz_data.ILLUMINANTS)
    starting from the white of the 4-decimal matrix itself (its row sums: 0.9505, 1, 1.089)"""

    def test_rgb_to_xyz(self):
        """Test RGB->XYZ conversion, with srgb_to_xyz and with rgb_to_xyz for sRGB"""
        res = srgb_to_xyz('7838d5', illuminant=Illuminant.D50)
        expected = (19.23500868928713, 11.047476515482826, 48.16743592110229)
        self.assertTrue(all_close(res, expected, 1e-9), res)
        self.assertEqual(rgb_to_xyz('7838d5', illuminant=Illuminant.D50, color_space=ColorSpace.SRGB), res)

        res = srgb_to_xyz(254/255, 220/255, 145/255, output=ScaleOut.DIRECT)
        expected = (71.57708482784744, 74.30156364676806, 37.35718135133769)
        self.assertTrue(all_close(res, expected, 1e-9), res)

    def test_xyz_to_rgb(self):
        """Test XYZ->RGB conversion, with xyz_to_srgb and with xyz_to_rgb for sRGB"""
        self.assertEqual(xyz_to_srgb(21, 12, 64), (117, 62, 213))
        self.assertEqual(xyz_to_rgb(21, 12, 64, color_space=ColorSpace.SRGB), (117, 62, 213))

        res = xyz_to_srgb(71.57919445658126, 74.30465989427253, 37.35442174882148)
        self.assertEqual(res, (254, 220, 145))

    def test_custom_white(self):
        """Test the custom white functions against the illuminant ones and their round trip"""
        d50 = ILLUMINANTS[Observer.DEG_2][Illuminant.D50]
        res = rgb_to_xyz_custom('7838d5', white=d50)
        self.assertEqual(res, rgb_to_xyz('7838d5', illuminant=Illuminant.D50))
        # Any scale of the white is the same white
        self.assertTrue(all_close(rgb_to_xyz_custom('7838d5', white=[i * 100 for i in d50]), res, 1e-12))
        self.assertEqual(xyz_to_rgb_custom(res, white=d50), (120, 56, 213))

        d65_10 = ILLUMINANTS[Observer.DEG_10][Illuminant.D65]
        res = rgb_to_xyz_custom('7838d5', white=d65_10, observer=Observer.DEG_10, color_space=ColorSpace.ADOBE_RGB)
        expected = rgb_to_xyz(
            '7838d5', illuminant=Illuminant.D65, observer=Observer.DEG_10, color_space=ColorSpace.ADOBE_RGB)
        self.assertEqual(res, expected)

        # RGB white gives exactly the custom white
        res = rgb_to_xyz_custom(255, 255, 255, white=(0.9, 1.0, 0.8), output=ScaleOut.NORMALIZED)
        self.assertTrue(all_close(res, (0.9, 1.0, 0.8), 1e-12), res)

        for white in ((0.9, 1.0), (0.9, 0, 0.8), (0.9, float("nan"), 0.8), Illuminant.D50, "D50"):
            with self.subTest(white=white), self.assertRaises((TypeError, ValueError)):
                rgb_to_xyz_custom('7838d5', white=white)

    def test_xyz_to_lab(self):
        """Test XYZ->L*ab conversion"""
        xyz_ = (71.57919445658126, 74.30465989427253, 37.35442174882148)
        res = xyz_to_lab(*xyz_, xyz_illuminant=Illuminant.D65, lab_illuminant=Illuminant.D65)
        expected = (89.06627604445214, 2.031819905858656, 41.13931492256056)
        self.assertTrue(all_close(res, expected, 1e-9), res)
        res = xyz_to_lab(*xyz_, xyz_illuminant=Illuminant.D65, lab_illuminant=Illuminant.D65, output=LabOut.ROUND)
        self.assertEqual(res, (89, 2, 41))
        with self.assertRaises(TypeError):
            xyz_to_lab(*xyz_, output=ScaleOut.ROUND)

    def test_enum_arguments(self):
        """Test that illuminants, observers and color spaces take only their enum members, and the aliases"""
        self.assertIs(Illuminant.F2, Illuminant.FL2)
        self.assertIs(ColorSpace.BT_709, ColorSpace.REC_709)
        self.assertIs(COLOR_SPACES[ColorSpace.ROMM_RGB], COLOR_SPACES[ColorSpace.PROPHOTO])
        with self.assertRaises(TypeError):
            rgb_to_xyz('7838d5', illuminant="D50")
        with self.assertRaises(TypeError):
            rgb_to_xyz('7838d5', observer=2)
        with self.assertRaises(TypeError):
            rgb_to_xyz('7838d5', color_space="SRGB")
        with self.assertRaises(TypeError):
            rgb_to_ycbcr('7838d5', standard="ITU-R BT.601")
        # BT.470-6 has the weights of BT.601, but it's a member of its own, not an alias
        self.assertIsNot(YCbCrStandard.BT_470_6, YCbCrStandard.BT_601)
        self.assertEqual(rgb_to_ycbcr('7838d5', standard=YCbCrStandard.BT_470_6),
                         rgb_to_ycbcr('7838d5', standard=YCbCrStandard.BT_601))

    def test_10_degree_whites(self):
        """Test the 10° observer: ICC D50 and CSS D50 use the 10° D50, the 2°-only whites raise"""
        res = rgb_to_xyz('7838d5', illuminant=Illuminant.D50, observer=Observer.DEG_10)
        for white in (Illuminant.ICC_D50, Illuminant.CSS_D50):
            with self.subTest(illuminant=white):
                self.assertEqual(rgb_to_xyz('7838d5', illuminant=white, observer=Observer.DEG_10), res)
        for white in (Illuminant.ACES, Illuminant.DCI_P3, Illuminant.BLACKMAGIC_WIDE_GAMUT):
            with self.subTest(illuminant=white), self.assertRaises(ValueError):
                rgb_to_xyz('7838d5', illuminant=white, observer=Observer.DEG_10)

    def test_rec_2100(self):
        """Test that Rec. 2100 has the primaries, white and matrix of Rec. 2020, with PQ"""
        rec_2020, rec_2100 = COLOR_SPACES[ColorSpace.REC_2020], COLOR_SPACES[ColorSpace.REC_2100]
        for key in ("illuminant", "primaries", "whitepoint", "override matrix"):
            self.assertEqual(rec_2100[key], rec_2020[key])
        self.assertIs(rec_2100["transfer function"], pq)


class TestTransferFunctions(unittest.TestCase):
    """Tests for the transfer functions

    The expected encoded values are calculated independently of the library, with mpmath and the formulas
    of each curve's specification: IEC 61966-2-1 (sRGB), ITU-R BT.709, BT.2020 and BT.2100 (PQ, HLG),
    ROMM / RIMM / ERIMM, eciRGB v2 (L*), SMPTE 240M, Sony S-Log3, Panasonic V-Log, ARRI LogC3 (EI 800),
    ACES S-2014-003 (ACEScc) and the ACESproxy reference CTL, RED Log3G10 and DCI (DCDM).
    Round trips alone can't catch a curve that encodes and decodes in the wrong direction, so every
    curve with a reference value is checked in both directions against it."""

    # (function, linear value, encoded value, keyword arguments)
    REFERENCES = (
        (srgb, 0.18, 0.46135612950044161, {}),
        (rec709, 0.18, 0.40900772886415042, {}),
        (rec2020, 0.18, 0.4088481088912259, {}),
        (pq, 0.01, 0.50807842151739486, {}),                # 100 cd/m^2
        (hlg, 0.5, 0.87164347087417718, {}),
        (romm, 0.18, 0.38571142475113764, {}),
        (eci, 0.18, 0.49496107610119583, {}),
        (rimm, 0.18, 0.29167373247574595, {}),
        (erimm, 0.18, 0.41005238949212911, {}),
        (smpte240m, 0.18, 0.40228579675387004, {}),
        (slog3, 0.18, 420 / 1023, {}),                      # 18% grey is code value 420
        (vlog, 0.18, 0.42331144876013616, {}),
        (arri_log_c3, 0.18, 0.39100683203408372, {}),
        (acescc, 0.18, 0.41358840249244227, {}),
        (acesproxy, 0.17924440600197842, 426 / 1023, {}),   # Code values are integers
        (log3_g10, 0.18, 0.33333291202599184, {}),          # 18% grey is about 1/3
        (dcdm, 48., 0.96704267531793354, {}),               # 48 cd/m^2 is code value 3960
        (gamma_function, 0.18, 0.18 ** (1 / 2.2), {'gamma': 2.2}),
    )

    def test_encoding(self):
        """Test encoding linear values against the reference values"""
        for func, lin, enc, kwargs in self.REFERENCES:
            with self.subTest(function=func.__name__):
                res = func((lin, lin, lin), **kwargs)
                self.assertTrue(all_close(res, (enc, enc, enc), 1e-12), res)

    def test_decoding(self):
        """Test decoding the reference values back to linear"""
        for func, lin, enc, kwargs in self.REFERENCES:
            with self.subTest(function=func.__name__):
                res = func((enc, enc, enc), decode=True, **kwargs)
                self.assertTrue(all_close(res, (lin, lin, lin), 1e-9), res)

    def test_round_trip(self):
        """Test encoding and decoding with every transfer function in the color space table, \
            including values on the linear segments near black"""
        spaces = list(COLOR_SPACES.values()) + list(UNCHECKED_COLOR_SPACES.values())
        functions = {id(i["transfer function"]): i["transfer function"] for i in spaces}
        functions[id(hlg)] = hlg
        for func in functions.values():
            if func is acesproxy:  # Quantized to integer code values
                continue
            # D-Log's decoding constants are its encoding constants inverted and rounded to 6 digits
            tol = 1e-6 if func is dji_dlog else 1e-9
            for lin in (0.001, 0.005, 0.18, 0.9):
                with self.subTest(function=repr(func), linear=lin):
                    res = func(func((lin, lin, lin)), decode=True)
                    self.assertTrue(all_close(res, (lin, lin, lin), tol), res)

    def test_encoding_output(self):
        """Test the output types when encoding"""
        self.assertEqual(srgb((0.5, 0.5, 0.5), output=RGBOut.ROUND), (188, 188, 188))
        self.assertEqual(srgb((0.5, 0.5, 0.5), output=RGBOut.HEXP), "#bcbcbc")
        self.assertEqual(pq((0.01, 0.01, 0.01), output=RGBOut.ROUND), (520, 520, 520))
        self.assertEqual(acesproxy((0.18, 0.18, 0.18), output=RGBOut.ROUND), (426, 426, 426))
        # Rec. 709 at 10 bits: linear 0.5 encodes to code value 721.74
        self.assertEqual(rec709((0.5, 0.5, 0.5), depth=10, output=RGBOut.ROUND), (722, 722, 722))
        res = rec709((722, 722, 722), decode=True, depth=10)
        self.assertEqual(res, rec709((722 / 1023,) * 3, decode=True))
        with self.assertRaises(TypeError):
            srgb((0.5, 0.5, 0.5), output="round")

        # ACEScc encodes linear 0 below code value 0: round keeps it, hex can't hold it
        self.assertEqual(acescc((0., 0., 0.), output=RGBOut.ROUND), (-367, -367, -367))
        with self.assertRaises(ValueError):
            acescc((0., 0., 0.), output=RGBOut.HEX)


class TestColorUtils(unittest.TestCase):
    """Tests for the color utility functions"""

    def test_desaturate(self):
        """Test desaturating a color with every input type"""
        for i in ("hex", "hexp", "rgb", "normal"):
            with self.subTest(input_type=i):
                self.assertEqual(cu.desaturate(COLORS['yellow'][i]), "98a262")

    def test_return_rgb_rounding(self):
        """Test that return_rgb rounds halves towards +infinity, as CSS Color 4 does"""
        self.assertEqual(return_rgb((126.5, 0.5, 2.5), output=RGBOut.ROUND), (127, 1, 3))
        self.assertEqual(return_rgb((126.5, 0.5, 2.5), output=RGBOut.HEX), "7f0103")
        self.assertEqual(return_rgb((0.5, 0.5, 0.5), normalized_input=True, output=RGBOut.ROUND), (128, 128, 128))
        self.assertEqual(return_rgb((-2.5, 126.4, 1.5), clamp=False, output=RGBOut.ROUND), (-2, 126, 2))

    def test_rounding_sites(self):
        """Test that the other functions rounding R, G, B or alpha also round halves towards +infinity"""
        # Each product below is an exact half: 126.5 / 255 * 255 == 126.5 and 0.3 * 255 == 76.5
        self.assertEqual(check_color((126.5 / 255, 0.5 / 255, 2.5 / 255)), (127, 1, 3))
        self.assertEqual(return_alpha(0.3, RGBOut.ROUND), 77)
        self.assertEqual(return_alpha(0.3, RGBOut.HEX), "4d")
        result = cu.interpolate_color((0, 0, 0), (253, 253, 253), output=RGBOut.DIRECT)
        self.assertEqual(result, (126.5, 126.5, 126.5))
        self.assertEqual(cu.interpolate_color((0, 0, 0), (253, 253, 253), output=RGBOut.ROUND), (127, 127, 127))
        # 0.1, 0.3 and 0.5 are 0.5, 1.5 and 2.5 steps of 51
        self.assertEqual(rgb_to_web_safe((0.1, 0.3, 0.5)), (51, 102, 153))


class TestMeanColor(unittest.TestCase):
    """Tests for get_mean_color"""

    black_white = ((0, 0, 0), (255, 255, 255))

    def assert_gray(self, result, expected):
        """Checks a normalized gray result"""
        self.assertTrue(all_close(result, (expected,) * 3, 1e-9), result)

    def test_srgb(self):
        """Test the mean of the encoded values, and its rounding"""
        self.assertEqual(cu.get_mean_color(*self.black_white, output=RGBOut.DIRECT), (127.5, 127.5, 127.5))
        self.assertEqual(cu.get_mean_color(*self.black_white), "808080")
        # 126.5 rounds up, as CSS Color 4 rounds halves
        self.assertEqual(cu.get_mean_color((0, 0, 0), (253, 253, 253), output=RGBOut.ROUND), (127, 127, 127))
        self.assertEqual(cu.get_mean_color("ff0000", 0, 0, 255, "#00ff00", output=RGBOut.DIRECT), (85, 85, 85))

    def test_srgb_linear(self):
        """Test the mean in linear light: black and white give linear 0.5, encoded with the sRGB curve"""
        result = cu.get_mean_color(*self.black_white, space=MixSpace.SRGB_LINEAR, output=RGBOut.NORMALIZED)
        self.assert_gray(result, 1.055 * 0.5 ** (1 / 2.4) - 0.055)
        result = cu.get_mean_color((255, 0, 0), (0, 255, 0), space=MixSpace.SRGB_LINEAR, output=RGBOut.ROUND)
        self.assertEqual(result, (188, 188, 0))

    def test_lab(self):
        """Test the mean in Lab: black and white give L* 50, which is Y = (66 / 116) ** 3"""
        result = cu.get_mean_color(*self.black_white, space=MixSpace.LAB, output=RGBOut.NORMALIZED)
        self.assert_gray(result, 1.055 * ((66 / 116) ** 3) ** (1 / 2.4) - 0.055)
        self.assertTrue(all(isinstance(i, float) for i in result), result)

    def test_lab_matches_css(self):
        """Test the Lab mean against CSS Color 4's sample code (section 19), with its matrices and D50
        white. The sRGB matrix here has the 4-digit IEC values, so the results differ a little."""
        pairs = {
            ((0, 0, 255), (255, 255, 0)): (0.7587920645165688, 0.5364920657430983, 0.672719014632844),
            ((12, 200, 77), (240, 30, 190)): (0.6847530303278647, 0.5743481752615192, 0.5439418166964194),
        }
        for pair, expected in pairs.items():
            with self.subTest(colors=pair):
                result = cu.get_mean_color(*pair, space=MixSpace.LAB, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(result, expected, 1e-4), result)

    def test_css_d50(self):
        """Test the CSS D50 white: X = x / y and Z = (1 - x - y) / y from x = 0.3457, y = 0.3585, 2° only"""
        css_d50 = ILLUMINANTS[Observer.DEG_2][Illuminant.CSS_D50]
        self.assertTrue(all_close(css_d50, (0.9642956764, 1.0, 0.8251046025), 1e-10))
        self.assertNotIn(Illuminant.CSS_D50, ILLUMINANTS[Observer.DEG_10])

    def test_single_color_and_depth(self):
        """Test that one color is its own mean in every space, and a 10-bit input"""
        purple = COLORS['purple']['rgb']
        for space in MixSpace:
            with self.subTest(space=space):
                result = cu.get_mean_color(purple, space=space, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(result, COLORS['purple']['normal'], 1e-9), result)
        # (1023 + 0) / 2 = 511.5 rounds up to 512
        result = cu.get_mean_color((1023, 0, 0), (0, 0, 1023), depth=10, output=RGBOut.ROUND)
        self.assertEqual(result, (512, 0, 512))

    def test_errors(self):
        """Test the invalid inputs"""
        with self.assertRaises(ValueError):
            cu.get_mean_color(0, 0, 0, 255, 255)
        with self.assertRaises(ValueError):
            cu.get_mean_color()
        with self.assertRaises(TypeError):
            cu.get_mean_color(*self.black_white, space="lab")

    def test_float_input(self):
        """Test that float input isn't rounded to integers before the mean: 0.25 * 255 = 63.75"""
        result = cu.get_mean_color((0.5, 0.25, 1.0), (0.0, 0.25, 0.0), output=RGBOut.DIRECT)
        self.assertTrue(all_close(result, (63.75, 63.75, 127.5), 1e-9), result)


class TestMixing(unittest.TestCase):
    """Tests for the MixSpace option of interpolate_color, get_gradient and get_gradient_alt"""

    black, white = (0, 0, 0), (255, 255, 255)
    pair = ((0, 0, 255), (255, 255, 0))

    def test_halfway_is_the_mean(self):
        """Test that the color halfway between two colors is their mean, in every space"""
        for space in MixSpace:
            with self.subTest(space=space):
                mean = cu.get_mean_color(*self.pair, space=space, output=RGBOut.NORMALIZED)
                halfway = cu.interpolate_color(*self.pair, factor=50, space=space, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(halfway, mean, 1e-12), halfway)
                gradient = cu.get_gradient(*self.pair, steps=1, space=space, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(gradient[0], mean, 1e-12), gradient)

    def test_spaces(self):
        """Test the middle of black and white: linear 0.5 encoded, and L* 50 (Y = (66 / 116) ** 3) encoded"""
        expected = {
            MixSpace.SRGB: 0.5,
            MixSpace.SRGB_LINEAR: 1.055 * 0.5 ** (1 / 2.4) - 0.055,
            MixSpace.LAB: 1.055 * ((66 / 116) ** 3) ** (1 / 2.4) - 0.055,
        }
        for space, value in expected.items():
            with self.subTest(space=space):
                result = cu.interpolate_color(self.black, self.white, space=space, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(result, (value,) * 3, 1e-9), result)

    def test_gradients(self):
        """Test that both gradients give the same colors in every space, with the inputs as they are"""
        for space in MixSpace:
            with self.subTest(space=space):
                gradient = cu.get_gradient(*self.pair, steps=4, include_inputs=True, space=space,
                                           output=RGBOut.NORMALIZED)
                gradient_alt = cu.get_gradient_alt(*self.pair, steps=4, include_inputs=True, space=space,
                                                   output=RGBOut.NORMALIZED)
                self.assertEqual(len(gradient), 6)
                self.assertEqual(gradient[0], (0.0, 0.0, 1.0))
                self.assertEqual(gradient[-1], (1.0, 1.0, 0.0))
                for color, color_alt in zip(gradient, gradient_alt):
                    self.assertTrue(all_close(color, color_alt, 1e-9), (color, color_alt))

    def test_exact_halves(self):
        """Test that the gradient keeps exact halves: 26 + (203 - 26) * 3 / 6 = 114.5 rounds up to 115"""
        gradient = cu.get_gradient((0, 26, 0), (0, 203, 0), steps=5, include_inputs=True, output=RGBOut.ROUND)
        self.assertEqual(gradient[3], (0, 115, 0))

    def test_float_input(self):
        """Test that float input isn't rounded to integers first"""
        result = cu.interpolate_color((0.5, 0.25, 1.0), (0.0, 0.25, 0.0), output=RGBOut.DIRECT)
        self.assertTrue(all_close(result, (63.75, 63.75, 127.5), 1e-9), result)
        # 102.45 / 1023 is 25.537 at 8 bits; rounded to 10 bits first (102) it would give 25.425
        result = cu.convert_bit_depth((102.45 / 1023, 0.0, 1.0), base_depth=10, target_depth=8, output=RGBOut.ROUND)
        self.assertEqual(result, (26, 0, 255))
        # C and L of HCL scale with R, G and B, so DIRECT is 255 times HALF_NORMALIZED
        direct = rgb_to_hcl((0.5, 0.25, 1.0), output=HueOut.DIRECT)
        half = rgb_to_hcl((0.5, 0.25, 1.0), output=HueOut.HALF_NORMALIZED)
        self.assertTrue(all_close(direct, (half[0], half[1] * 255, half[2] * 255), 1e-9), direct)

    def test_errors(self):
        """Test that a space that isn't a MixSpace member raises"""
        with self.assertRaises(TypeError):
            cu.interpolate_color(self.black, self.white, space="lab")
        with self.assertRaises(TypeError):
            cu.get_gradient(self.black, self.white, space="lab")


class TestMonochromeSchemeAlt(unittest.TestCase):
    """Tests for monochrome_scheme_alt"""

    # Purple (120, 56, 213): HSL lightness (213 + 56) / 510 and chroma (213 - 56) / 255
    purple = COLORS['purple']['rgb']
    purple_lightness = 269 / 510
    purple_chroma = 157 / 255

    def scheme_hsl(self, color=purple, **options):
        """The HSL values (range 0-1) of the scheme, from normalized output so nothing is rounded"""
        scheme = cu.monochrome_scheme_alt(color, output=RGBOut.NORMALIZED, **options)
        return [rgb_to_hsl(rgb, output=HueOut.NORMALIZED) for rgb in scheme]

    def assert_lightness(self, scheme_hsl, expected):
        """Checks the lightness of every color of a scheme"""
        lightness = [L for _, _, L in scheme_hsl]
        self.assertTrue(all_close(lightness, expected, 1e-9), lightness)

    def test_defaults(self):
        """Test that the default scheme is fixed, keeps the hue and spaces the lightness evenly"""
        self.assertEqual(cu.monochrome_scheme_alt(self.purple), ['aa95ca', 'd3bcf4', '322446', '52209c'])
        self.assertEqual(cu.monochrome_scheme_alt(self.purple), cu.monochrome_scheme_alt(self.purple))

        # 5 points 0.16 apart in 0.1-0.9: up from the input, then from the bottom of the range up
        L = self.purple_lightness
        scheme = self.scheme_hsl()
        self.assert_lightness(scheme, (L + 0.16, L + 0.32, L - 0.32, L - 0.16))
        H, S, _ = rgb_to_hsl(self.purple, output=HueOut.NORMALIZED)
        for hue, saturation, _ in scheme:
            self.assertAlmostEqual(hue, H, places=9)
            # The saturation varies by up to 0.35 inside 0-1
            self.assertTrue(max(S - 0.35, 0) <= saturation <= min(S + 0.35, 1), saturation)

    def test_without_saturation_variation(self):
        """Test that saturation_variation=0 keeps the input's HSL saturation"""
        _, S, _ = rgb_to_hsl(self.purple, output=HueOut.NORMALIZED)
        for _, saturation, _ in self.scheme_hsl(saturation_variation=0):
            self.assertAlmostEqual(saturation, S, places=9)

    def test_keep_chroma(self):
        """Test that keep_chroma keeps the chroma as far as each lightness allows it"""
        for _, saturation, light in self.scheme_hsl(saturation_variation=0, keep_chroma=True):
            chroma = saturation * (1 - abs(2 * light - 1))
            expected = min(self.purple_chroma, 1 - abs(2 * light - 1))
            self.assertAlmostEqual(chroma, expected, places=9)

    def test_step_and_growth(self):
        """Test the lightness gaps given by step and growth"""
        L = self.purple_lightness
        self.assert_lightness(self.scheme_hsl(step=0.05), (L + 0.05, L + 0.1, L - 0.1, L - 0.05))
        self.assert_lightness(self.scheme_hsl(step=0.05, growth=2),
                              (L + 0.05, L + 0.15, L - 0.15, L - 0.05))

    def test_shrink_to_fit(self):
        """Test that gaps too large for the range shrink, but stay at least 0.02 apart"""
        options = ({"step": 0.1, "lightness_range": (0.45, 0.6)},
                   {"step": 0.1, "step_variation": 0.3, "seed": 3},
                   {"step": 0.25, "growth": 1.5, "step_variation": 0.1, "seed": 8, "new_colors": 6})
        for option_set in options:
            with self.subTest(**option_set):
                low, high = option_set.get("lightness_range", (0.1, 0.9))
                lightness = [L for _, _, L in self.scheme_hsl(**option_set)]
                self.assertEqual(len(lightness), option_set.get("new_colors", 4))
                self.assertTrue(all(low - 1e-9 <= light <= high + 1e-9 for light in lightness), lightness)
                points = sorted(lightness + [self.purple_lightness])
                gaps = [above - below for below, above in zip(points, points[1:])]
                self.assertGreaterEqual(min(gaps), 0.02 - 1e-9, gaps)

    def test_seed(self):
        """Test that a seed gives the same scheme and doesn't change the caller's random numbers"""
        options = {"step_variation": 0.05, "saturation_variation": 0.2, "seed": 5}
        self.assertEqual(cu.monochrome_scheme_alt(self.purple, **options),
                         cu.monochrome_scheme_alt(self.purple, **options))

        random.seed(3)
        expected = random.random()
        random.seed(3)
        cu.monochrome_scheme_alt(self.purple, step_variation=0.05, seed=None)
        self.assertEqual(random.random(), expected)

    def test_grays(self):
        """Test that a gray gives grays"""
        for options in ({}, {"keep_chroma": True}, {"seed": None, "step_variation": 0.05}):
            for gray in ((0, 0, 0), COLORS['gray']['rgb'], (255, 255, 255)):
                with self.subTest(gray=gray, **options):
                    for R, G, B in cu.monochrome_scheme_alt(gray, output=RGBOut.ROUND, **options):
                        self.assertTrue(R == G == B, (R, G, B))

    def test_new_colors_and_depth(self):
        """Test the number of colors and a 10-bit input"""
        self.assertEqual(len(cu.monochrome_scheme_alt(self.purple, new_colors=1)), 1)
        self.assertEqual(len(cu.monochrome_scheme_alt(self.purple, new_colors=7)), 7)

        ten_bit = cu.monochrome_scheme_alt((1000, 500, 10), depth=10, output=RGBOut.NORMALIZED)
        floats = cu.monochrome_scheme_alt((1000 / 1023, 500 / 1023, 10 / 1023), output=RGBOut.NORMALIZED)
        for result, expected in zip(ten_bit, floats):
            self.assertTrue(all_close(result, expected, 1e-12), (result, expected))

    def test_errors(self):
        """Test the invalid options"""
        for options in ({"new_colors": 0}, {"step": -0.1}, {"growth": 0}, {"step_variation": -0.1},
                        {"saturation_variation": -0.1}, {"lightness_range": (0.9, 0.1)},
                        {"lightness_range": (0, 1.2)}):
            with self.subTest(**options), self.assertRaises(ValueError):
                cu.monochrome_scheme_alt(self.purple, **options)


class TestComboConverters(unittest.TestCase):
    """Tests for the conversions between HSV, HSL, HSI and HSP that go through RGB"""

    def test_hsv_to_hsi(self):
        """Test HSV->HSI conversion"""
        self.assertEqual(hsv_to_hsi(COLORS['blue']['hsv']), (215, 38, 50))

        res = hsv_to_hsi(*COLORS['blue']['hsv'], output=HueOut.DIRECT)
        self.assertTrue(all_close(res, (215.0, 38.49821215733016, 50.34), 1e-9), res)

        res = hsv_to_hsi(COLORS['blue']['hsv_norm'], output=HueOut.NORMALIZED)
        expected = (0.5972222222222221, 0.3849821215733016, 0.5034)
        self.assertTrue(all_close(res, expected, 1e-9), res)

        res = hsv_to_hsi(*COLORS['blue']['hsv_h-norm'], output=HueOut.HALF_NORMALIZED)
        self.assertTrue(all_close(res, (215, 0.3849821215733016, 0.5034), 1e-9), res)

    def test_hsi_to_hsv(self):
        """Test HSI->HSV conversion"""
        self.assertEqual(hsi_to_hsv(COLORS['yellow']['hsi']), (69, 44, 64))

        res = hsi_to_hsv(*COLORS['yellow']['hsi'], output=HueOut.DIRECT)
        self.assertTrue(all_close(res, (69.0, 44.40457501681992, 63.87216216216216), 1e-9), res)

        res = hsi_to_hsv(*COLORS['yellow']['hsi_norm'], output=HueOut.NORMALIZED)
        expected = (0.19166666666666668, 0.4440457501681992, 0.6387216216216216)
        self.assertTrue(all_close(res, expected, 1e-9), res)

        res = hsi_to_hsv(*COLORS['yellow']['hsi_h-norm'], output=HueOut.HALF_NORMALIZED)
        self.assertTrue(all_close(res, (69, 0.4440457501681992, 0.6387216216216216), 1e-9), res)


if __name__ == "__main__":
    unittest.main()
