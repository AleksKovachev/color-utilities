"""Tests for the `transfer_functions` package"""
# pylint: disable=invalid-name
import math
import re
import unittest
from collections import Counter
from functools import partial
from inspect import getmembers, isfunction, signature
from unittest.mock import patch

from numpy import ndarray

from color_utilities import (Color, ColorModel, colorimetry, ColorSpace, convert, Gamut, Illuminant, IndependentSpace,
                             Negatives, RGBOut, ScaleOut, transfer_functions)
from color_utilities._internal.inputs import check_XYZ
from color_utilities._kernels.transfer_functions import (aces as aces_kernels, camera as camera_kernels,
                                                         checks, display as display_kernels, hdr as hdr_kernels,
                                                         photo as photo_kernels)
from color_utilities.colorimetry import (Lab_to_XYZ, RGB_to_XYZ, XYZ_to_Lab, XYZ_to_RGB, XYZ_to_Yxy,
                                         Yxy_to_XYZ)
from color_utilities.data.color_spaces import COLOR_SPACES
from color_utilities.transfer_functions import (ACEScc, ACESproxy, ARRI_LogC3, ARRI_LogC4,
                                                BlackmagicFilmGen5, DaVinciIntermediate, DCDM,
                                                DJI_DLog, ECI, ERIMM, FilmLight_TLog, FLog, gamma_function, HLG,
                                                Log3G10, Log3G12, NLog, PQ, Protune, Rec2020, Rec709, REDlog,
                                                REDlogFilm, RIMM, ROMM, scRGB, SLog, SLog2, SLog3,
                                                SMPTE_240M, sRGB, VLog)
from color_utilities.types import Triplet

from .helpers import all_close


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
        (sRGB, 0.18, 0.46135612950044161, {}),
        (Rec709, 0.18, 0.40900772886415042, {}),
        (Rec2020, 0.18, 0.4088481088912259, {}),
        (PQ, 0.01, 0.50807842151739486, {}),                # 100 cd/m^2
        (HLG, 0.5, 0.87164347087417718, {}),
        (ROMM, 0.18, 0.38571142475113764, {}),
        (ECI, 0.18, 0.49496107610119583, {}),
        (RIMM, 0.18, 0.29167373247574595, {}),
        (ERIMM, 0.18, 0.41005238949212911, {}),
        (SMPTE_240M, 0.18, 0.40228579675387004, {}),
        (SLog3, 0.18, 420 / 1023, {}),                      # 18% grey is code value 420
        (VLog, 0.18, 0.42331144876013616, {}),
        (ARRI_LogC3, 0.18, 0.39100683203408372, {}),
        (ACEScc, 0.18, 0.41358840249244227, {}),
        (ACESproxy, 0.17924440600197842, 426 / 1023, {}),   # Code values are integers
        (Log3G10, 0.18, 0.33333291202599184, {}),          # 18% grey is about 1/3
        (Log3G12, 0.18, 0.33333266201592343, {}),          # No public specification: checks the formula alone
        (DCDM, 48., 0.96704267531793354, {}),               # 48 cd/m^2 is code value 3960
        (gamma_function, 0.18, 0.18 ** (1 / 2.2), {'gamma': 2.2}),
        (sRGB, 0.18, 0.18 ** (1 / 2.2), {'pure_gamma': True}),
        (Rec709, 0.18, 0.18 ** (1 / 2.4), {'bt1886': True}),   # BT.1886 with LB = 0 is a pure 2.4 power
        (Rec2020, 0.18, 0.18 ** (1 / 2.4), {'bt1886': True}),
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

    def test_vendor_values(self):
        """Test the values that the vendors' documents print, to their precision: the 10-bit codes of 0%, 18%
        and 90% reflectance (S-Log and S-Log2 in Sony's S-Log2 Technical Paper, F-Log in Fujifilm's data sheet
        1.2, D-Log in DJI's white paper) and the encoded values of DaVinci Intermediate, Blackmagic Film Gen 5,
        ARRI LogC4 and RED Log3G10"""
        codes = ((SLog, (90, 394, 636)), (SLog2, (90, 347, 582)), (FLog, (95, 470, 705)),
                 (DJI_DLog, (95, 408, 586)))
        for func, expected in codes:
            with self.subTest(function=func.__name__):
                result = tuple(func((i, i, i), output=RGBOut.ROUND)[0] for i in (0.0, 0.18, 0.9))
                self.assertEqual(result, expected)
        # (function, linear values, encoded values as printed)
        values = (
            (DaVinciIntermediate, (-0.01, 0.0, 0.18, 1.0, 10.0, 100.0),
             (-0.104443, 0.0, 0.336043, 0.513837, 0.756599, 1.0)),
            (BlackmagicFilmGen5, (0.0, 0.18, 1.0, 10.0, 40.0, 100.0),
             (0.0924657534246575, 0.3835616438356165, 0.5304896249573048, 0.7302219538415439,
              0.8506949973834717, 0.9303398518999735)),
            (ARRI_LogC4, (0.0, 0.18), (0.0929, 0.2784)),
            (Log3G10, (-0.01, 0.0, 0.18, 1.0), (0.0, 0.091551, 0.333333, 0.493449)),
        )
        for func, linear_, expected in values:
            for lin, enc in zip(linear_, expected):
                with self.subTest(function=func.__name__, linear=lin):
                    # Half a unit in the last printed digit
                    places = len(repr(enc).split(".")[1]) if enc % 1 else 6
                    self.assertAlmostEqual(func((lin,) * 3)[0], enc, delta=0.5 * 10 ** -places + 1e-15)
        # LogC4, Appendix B: the code of 0 decodes to -0.0181 and the hardware maximum to 469.80
        self.assertAlmostEqual(ARRI_LogC4((0.0,) * 3, decode=True)[0], -0.0181, delta=5e-5)
        self.assertAlmostEqual(ARRI_LogC4((1.0,) * 3, decode=True)[0], 469.80, delta=5e-3)

    def test_round_trip(self):
        """Test encoding and decoding with every transfer function in the color space table, \
            including values on the linear segments near black"""
        functions = {id(i.transfer_function): i.transfer_function for i in COLOR_SPACES.values()}
        functions[id(HLG)] = HLG
        functions[id(DCDM)] = DCDM
        for func in functions.values():
            if func is ACESproxy:  # Quantized to integer code values
                continue
            # D-Log's decoding constants are its encoding constants inverted and rounded to 6 digits
            tol = 1e-6 if func is DJI_DLog else 1e-9
            for lin in (0.001, 0.005, 0.18, 0.9):
                with self.subTest(function=repr(func), linear=lin):
                    res = func(func((lin, lin, lin)), decode=True)
                    self.assertTrue(all_close(res, (lin, lin, lin), tol), res)

    def test_too_large_values(self):
        """Test that encoded values with linear values above the largest float raise a ValueError, not Python's
        OverflowError, except in ACEScc, which decodes everything above its range to its highest value"""
        for curve in (ACESproxy, ARRI_LogC3, ARRI_LogC4, BlackmagicFilmGen5, DaVinciIntermediate, DJI_DLog, ERIMM,
                      FilmLight_TLog, FLog, HLG, Log3G10, Log3G12, NLog, PQ, Protune, REDlog, REDlogFilm, SLog, SLog2,
                      SLog3, transfer_functions.ACEScct, VLog):
            with self.subTest(curve=curve.__name__), self.assertRaises(ValueError):
                curve((0.5, 200.0, 0.5), decode=True)
        for method in (1, 2, 3):
            with self.subTest(method=method), self.assertRaises(ValueError):
                Log3G10((0.5, 200.0, 0.5), decode=True, method=method)
        for curve in (ECI, Rec709, Rec2020, ROMM, SMPTE_240M, sRGB, partial(gamma_function, gamma=2.2)):
            with self.subTest(curve=curve), self.assertRaises(ValueError):
                curve((0.5, 1e200, 0.5), decode=True)
        self.assertEqual(ACEScc((200.0, 1.5, 1e200), decode=True), (65504.0,) * 3)

        for call in (lambda: RGB_to_XYZ(0.5, 200.0, 0.5, color_space=ColorSpace.ARRI_WIDE_GAMUT_3),
                     lambda: convert(0.5, 200.0, 0.5, source=ColorSpace.ARRI_WIDE_GAMUT_3, target=ColorSpace.SRGB),
                     lambda: Color(0.5, 200.0, 0.5, space=ColorSpace.ARRI_WIDE_GAMUT_3)):
            with self.assertRaisesRegex(ValueError, "too large"):
                call()

    def test_bt1886(self):
        """Test the BT.1886 EOTF (Annex 1) with a black level: V = 0 gives LB, V = 1 gives LW, and a mid
        value matches the formula, computed with mpmath for LW = 100 and LB = 0.1 cd/m^2"""
        display = {"bt1886": True, "LW": 100, "LB": 0.1}
        for func in (Rec709, Rec2020):
            with self.subTest(function=func.__name__):
                res = func((0.0, 0.5, 1.0), decode=True, **display)
                self.assertTrue(all_close(res, (0.1, 21.604911167389364, 100.0), 1e-12), res)
                res = func((0.1, 21.604911167389364, 100.0), **display)
                self.assertTrue(all_close(res, (0.0, 0.5, 1.0), 1e-12), res)
                # Scaling LW and LB together keeps the curve relative to white
                res = func((0.5, 0.5, 0.5), decode=True, bt1886=True, LW=1, LB=0.001)
                self.assertTrue(all_close(res, (0.21604911167389364,) * 3, 1e-12), res)
        for options, error in (({"LW": 1, "LB": 1}, ValueError), ({"LB": -0.1}, ValueError),
                               ({"LW": "1"}, TypeError), ({"LW": float("nan")}, ValueError)):
            with self.subTest(options=options), self.assertRaises(error):
                Rec709((0.5, 0.5, 0.5), decode=True, bt1886=True, **options)
        # LW and LB work only with bt1886, and the curves take no other options
        for options in ({"LW": 100}, {"LB": 0.1}, {"bt1866": True}, {"bt1886": True, "LX": 100}):
            for func in (Rec709, Rec2020):
                with self.subTest(function=func.__name__, options=options), self.assertRaises(TypeError):
                    func((0.5, 0.5, 0.5), decode=True, **options)

    def test_display_curves_in_converters(self):
        """Test that the converters pass pure_gamma and bt1886 to the transfer function: the shadows get darker,
        and the round trips stay exact"""
        self.assertAlmostEqual(sRGB((0.02,) * 3, decode=True, pure_gamma=True)[0], 0.02 ** 2.2, delta=1e-15)
        for space, options in ((ColorSpace.SRGB, {"pure_gamma": True}), (ColorSpace.DISPLAY_P3, {"pure_gamma": True}),
                               (ColorSpace.REC_709, {"bt1886": True}), (ColorSpace.REC_601_525, {"bt1886": True}),
                               (ColorSpace.REC_2020, {"bt1886": True, "LB": 0.001})):
            depth = 10 if space == ColorSpace.REC_2020 else 8
            with self.subTest(color_space=space.name):
                plain = RGB_to_XYZ((40, 60, 80), depth=depth, color_space=space)
                display = RGB_to_XYZ((40, 60, 80), depth=depth, color_space=space, options=options)
                self.assertLess(display[1], plain[1])
                self.assertEqual(XYZ_to_RGB(display, depth=depth, color_space=space, options=options), (40, 60, 80))

    def test_argument_order(self):
        """Test that every transfer function takes the values, `decode`, `depth` and `output` in this order, and its \
            options only by name"""
        for name, function in getmembers(transfer_functions, isfunction):
            parameters = list(signature(function).parameters.values())
            with self.subTest(function=name):
                self.assertEqual([i.name for i in parameters[1:4]], ["decode", "depth", "output"])
                self.assertTrue(all(i.kind is i.POSITIONAL_OR_KEYWORD for i in parameters[:4]))
                self.assertTrue(all(i.kind in (i.KEYWORD_ONLY, i.VAR_KEYWORD) for i in parameters[4:]))

    def test_hex_input(self):
        """Test that a hex string is read as its R, G, B codes, at the function's depth"""
        self.assertEqual(sRGB("ff8040", decode=True), sRGB((255, 128, 64), decode=True))
        self.assertEqual(SLog3("#3ff200100", decode=True), SLog3((1023, 512, 256), decode=True))

    def test_encoding_output(self):
        """Test the output types when encoding"""
        self.assertEqual(sRGB((0.5, 0.5, 0.5), output=RGBOut.ROUND), (188, 188, 188))
        self.assertEqual(sRGB((0.5, 0.5, 0.5), output=RGBOut.HEXP), "#bcbcbc")
        self.assertEqual(PQ((0.01, 0.01, 0.01), output=RGBOut.ROUND), (520, 520, 520))
        self.assertEqual(ACESproxy((0.18, 0.18, 0.18), output=RGBOut.ROUND), (426, 426, 426))
        # Rec. 709 at 10 bits: linear 0.5 encodes to code value 721.74
        self.assertEqual(Rec709((0.5, 0.5, 0.5), depth=10, output=RGBOut.ROUND), (722, 722, 722))
        res = Rec709((722, 722, 722), decode=True, depth=10)
        self.assertEqual(res, Rec709((722 / 1023,) * 3, decode=True))
        with self.assertRaises(TypeError):
            sRGB((0.5, 0.5, 0.5), output="round")

        # ACEScc encodes linear 0 below code value 0: round keeps it, hex can't hold it
        self.assertEqual(ACEScc((0., 0., 0.), output=RGBOut.ROUND), (-367, -367, -367))
        with self.assertRaises(ValueError):
            ACEScc((0., 0., 0.), output=RGBOut.HEX)


class TestTransferKernels(unittest.TestCase):
    """Tests for the kernels of the transfer functions, which the conversions call"""

    def test_signatures(self):
        """Test that every transfer function has a kernel with the same arguments and defaults, except `output`"""
        functions = dict(getmembers(transfer_functions, isfunction))
        modules = (aces_kernels, camera_kernels, display_kernels, hdr_kernels, photo_kernels)
        # From Python 3.14 on, modules with type hints have a function `__annotate__`
        kernels = {name: kernel for module in modules for name, kernel in getmembers(module, isfunction)
                   if kernel.__module__ == module.__name__ and not name.startswith("_")}
        self.assertEqual(len(functions), 34)
        self.assertEqual(kernels.keys(), functions.keys())
        for name, kernel in kernels.items():
            with self.subTest(function=name):
                expected = [i for i in signature(functions[name]).parameters.values() if i.name != "output"]
                # The hints are the same too, except that only the public functions take one array of many colors
                self.assertEqual(expected[0].annotation, Triplet | ndarray)
                expected[0] = expected[0].replace(annotation=Triplet)
                self.assertEqual(list(signature(kernel).parameters.values()), expected)

    def test_color_spaces(self):
        """Test that the kernel of every color space is the one of its transfer function, with the same options"""
        for space, data in COLOR_SPACES.items():
            with self.subTest(color_space=space.name):
                function, kernel = data.transfer_function, data.transfer_kernel
                self.assertEqual(isinstance(kernel, partial), isinstance(function, partial))
                if isinstance(function, partial):
                    self.assertEqual((kernel.args, kernel.keywords), (function.args, function.keywords))
                    function, kernel = function.func, kernel.func
                self.assertEqual(kernel.__name__, function.__name__)
                self.assertIn("_kernels", kernel.__module__)

    def test_documented_options(self):
        """Test that the `ColorSpace` docstring, the only list of the options, has every option of every color space \
            in an item that names its transfer function"""
        items = re.split(r"\n\s*\* ", ColorSpace.__doc__)
        for space, data in COLOR_SPACES.items():
            function, fixed = data.transfer_function, {}
            if isinstance(function, partial):
                function, fixed = function.func, function.keywords
            parameters = signature(function).parameters.values()
            options = {i.name for i in parameters if i.kind is i.KEYWORD_ONLY} - fixed.keys()
            if any(i.kind is i.VAR_KEYWORD for i in parameters):
                options |= {"bt1886", "LW", "LB"}
            for option in options:
                with self.subTest(color_space=space.name, option=option):
                    self.assertTrue(any(f"`{function.__name__}`" in item and f"`{option}`" in item for item in items))

    def test_option_limits(self):
        """Test that both directions refuse option values the formulas can't use, and take the ones at the limits"""
        nan, inf = math.nan, math.inf
        for function, option, wrong, right in (
                (gamma_function, "gamma", (0, -1, nan, inf), (0.1, 1, 5)),
                (RIMM, "exposure", (-1, 0, 0.01, nan, inf), (0.018, 1, 16)),
                (ERIMM, "exp_min", (0, -1, 200, nan), (1e-9, 100)),
                (ERIMM, "exp_max", (0, 0.002, nan, inf), (0.003, 1e6)),
                (REDlog, "black_offset", (0, -0.1, 1, nan), (1e-9, 0.9)),
                (REDlogFilm, "black_offset", (0, -0.1, 1, nan), (1e-9, 0.9)),
                (FilmLight_TLog, "w", (0, -1, 0.03, nan, inf), (0.04, 1000)),
                (FilmLight_TLog, "g", (0, -1, 0.004, nan, inf), (0.005, 1000)),
                (FilmLight_TLog, "o", (-0.1, 1, 2, nan), (0, 0.5))):
            for decode in (False, True):
                for value in wrong:
                    with self.subTest(function=function.__name__, option=option, value=value, decode=decode):
                        with self.assertRaises(ValueError):
                            function((0.2, 0.5, 0.8), decode, **{option: value})
            for value in right:
                with self.subTest(function=function.__name__, option=option, value=value):
                    # Inside the range of linear values that every option allows
                    linear = (0.0, 0.0005, 0.0025)
                    encoded = function(linear, **{option: value})
                    self.assertEqual(sorted(encoded), list(encoded))
                    self.assertTrue(all_close(function(encoded, True, **{option: value}), linear, 1e-9))

    def test_every_option_has_a_check(self):
        """Test that every option of every curve has a check, except the ones that are only on or off"""
        for name, function in getmembers(transfer_functions, isfunction):
            options = {i.name: i.default for i in signature(function).parameters.values() if i.kind is i.KEYWORD_ONLY}
            for option, default in options.items():
                with self.subTest(function=name, option=option):
                    self.assertTrue(isinstance(default, bool) or option in checks.OPTION_CHECKS)
        for option, (_, names) in checks.OPTION_CHECKS.items():
            self.assertIn(option, names)

    def test_conversions_check_options(self):
        """Test that every conversion refuses wrong options and unsupported depths, whichever function takes them"""
        color, LCH = (0.2, 0.5, 0.8), (0.5, 0.1, 30.0)
        spaces = ("XYZ", "Lab", "LChab", "Luv", "LChuv", "Yxy", "Oklab", "OkLCh")
        calls = {f"RGB_to_{name}": partial(getattr(colorimetry, f"RGB_to_{name}"), color) for name in spaces}
        calls |= {f"{name}_to_RGB": partial(getattr(colorimetry, f"{name}_to_RGB"), LCH) for name in spaces}
        calls |= {"map_into_gamut": partial(colorimetry.map_into_gamut, color),
                  "is_in_gamut": partial(colorimetry.is_in_gamut, color, big_float=False),
                  "get_max_chroma": partial(colorimetry.get_max_chroma, 0.5, 30)}

        def call_RGB_to_RGB(color_space, options=None, reverse=False, **depths):
            source, target = (color_space, ColorSpace.SRGB) if not reverse else (ColorSpace.SRGB, color_space)
            return colorimetry.RGB_to_RGB(color, source=source, target=target, **depths,
                                          **{"target_options" if reverse else "source_options": options})

        def call_convert(color_space, options=None, reverse=False, other=IndependentSpace.LAB, **depths):
            source, target = (color_space, other) if not reverse else (other, color_space)
            return convert(color, source=source, target=target, **depths,
                           **{"target_options" if reverse else "source_options": options})

        for name, function in (("RGB_to_RGB", call_RGB_to_RGB), ("convert", call_convert)):
            calls |= {name: function, f"{name} back": partial(function, reverse=True)}
        calls["convert with MAP"] = partial(call_convert, other=ColorModel.HSI, reverse=True)
        calls |= {"Color": lambda color_space, options=None, depth=None: Color(
                      color, space=color_space, options=options, depth=depth),
                  "convert_to": lambda color_space, options=None, depth=None: Color(color).convert_to(
                      color_space, options=options, depth=depth)}
        for name, call in calls.items():
            gamut = {"gamut": Gamut.MAP} if name == "convert with MAP" else {}
            for space, options in ((ColorSpace.ARRI_WIDE_GAMUT_3, {"EI": 801}), (ColorSpace.REDCOLOR, {"black_offset": 0}),
                                   (ColorSpace.FILMLIGHT_E_GAMUT, {"o": 1}), (ColorSpace.ERIMM, {"exp_max": 0}),
                                   (ColorSpace.REC_709, {"bt1886": True, "LB": 2})):
                with self.subTest(call=name, space=space, options=options), self.assertRaises(ValueError):
                    call(color_space=space, options=options, **gamut)
            if name not in ("is_in_gamut", "get_max_chroma"):   # They take no depth
                with self.subTest(call=name), self.assertRaises(ValueError):
                    call(color_space=ColorSpace.REC_2020, depth=8, **gamut)
            with self.subTest(call=name), self.assertRaises(TypeError):
                call(color_space=ColorSpace.SRGB, options={"negatives": "mirror"}, **gamut)

    def test_options_are_checked_once(self):
        """Test that a conversion checks the options once, also when the gamut mapping runs the curve many times"""
        counts: Counter = Counter()
        check = checks.check_options

        def count_check(*args):
            counts["check"] += 1
            return check(*args)

        with patch.object(checks, "check_options", count_check):
            XYZ_to_RGB((10, 90, 10), color_space=ColorSpace.REC_709, gamut=Gamut.MAP, options={"bt1886": True, "LW": 1})
            self.assertEqual(counts["check"], 1)
            XYZ_to_RGB((10, 90, 10), color_space=ColorSpace.REC_709, gamut=Gamut.MAP)
            self.assertEqual(counts["check"], 1)

    def test_negative_dcdm(self):
        """Test that DCDM, which has no codes for values below 0, refuses them in both directions"""
        for decode in (False, True):
            for XYZ in ((-0.1, 0.2, 0.3), (0.1, 0.2, -1e-9)):
                with self.subTest(XYZ=XYZ, decode=decode), self.assertRaises(ValueError):
                    DCDM(XYZ, decode)
            self.assertEqual(DCDM((0.0, 0.0, 0.0), decode), (0.0, 0.0, 0.0))

    def test_options_in_conversions(self):
        """Test that the conversions reject the options, depths and values that a transfer function doesn't take"""
        for color, space, depth, options, error in (
                ((0.5, 0.5, 0.5), ColorSpace.SRGB, None, {"EI": 800}, TypeError),
                ((0.5, 0.5, 0.5), ColorSpace.SRGB, None, {"negatives": "mirror"}, TypeError),
                ((0.5, 0.5, 0.5), ColorSpace.REC_709, None, {"LW": 100}, TypeError),
                ((0.5, 0.5, 0.5), ColorSpace.REC_709, None, {"bt1886": True, "LB": 2}, ValueError),
                ((0.5, 0.5, 0.5), ColorSpace.ARRI_WIDE_GAMUT_3, None, {"EI": 801}, ValueError),
                ((0.5, 0.5, 0.5), ColorSpace.REC_2020, 8, None, ValueError),
                ((1.2, 0.5, 0.5), ColorSpace.RIMM, None, None, ValueError),
                ((2.0, 0.5, 0.5), ColorSpace.REC_2100, None, None, ValueError),
                ((0.5, 0.5, 0.5), ColorSpace.REDCOLOR, None, {"black_offset": 0}, ValueError)):
            with self.subTest(color=color, space=space, depth=depth, options=options), self.assertRaises(error):
                RGB_to_XYZ(color, color_space=space, depth=depth, options=options)


class TestScRGB(unittest.TestCase):
    """Tests for scRGB: the 16-bit codes of IEC 61966-2-2 (code = 8192 x + 4096, clause 4) and the float form
    (SRGB_LINEAR with Gamut.KEEP)"""

    # Rec. 2020 green, which is (-0.5876, 1.1329, -0.1006) in linear sRGB
    green_2020 = RGB_to_XYZ((0.0, 1.0, 0.0), color_space=ColorSpace.REC_2020, output=ScaleOut.NORMALIZED)

    def test_codes(self):
        """Test the codes of 1, 0, -0.5 and the largest value, 65535 / 8192 - 0.5"""
        self.assertEqual(scRGB((1.0, 0.0, -0.5), output=RGBOut.ROUND), (12288, 4096, 0))
        self.assertEqual(scRGB((65535 / 8192 - 0.5,) * 3, output=RGBOut.ROUND), (65535,) * 3)
        self.assertEqual(scRGB((0, 4096, 65535), decode=True), (-0.5, 0.0, 65535 / 8192 - 0.5))
        # 6144, 16384 and 61440
        self.assertEqual(scRGB((0.25, 1.5, 7.0), output=RGBOut.HEX), "18004000f000")
        with self.assertRaises(ValueError):
            scRGB((0.5, 0.5, 0.5), depth=8)

    def test_white(self):
        """Test that the white of the matrix (its row sums) is code 12288, and code 12288 is that white"""
        white = (0.9504559270516717, 1.0, 1.0890577507598784)
        result = XYZ_to_RGB(white, big_float=False, color_space=ColorSpace.SCRGB, depth=16)
        self.assertEqual(result, (12288,) * 3)
        result = RGB_to_XYZ((12288,) * 3, color_space=ColorSpace.SCRGB, depth=16, output=ScaleOut.NORMALIZED)
        self.assertTrue(all_close(result, white, 1e-12), result)

    def test_clip_to_the_range(self):
        """Test that CLIP clips scRGB to -0.5 to 7.4999 and linear sRGB to 0-1, and KEEP keeps both"""
        expected = (-0.5876411, 1.1328999, -0.1005789)
        for space, gamut, linear_ in ((ColorSpace.SCRGB, Gamut.CLIP, (-0.5, 1.1328999, -0.1005789)),
                                      (ColorSpace.SCRGB, Gamut.KEEP, expected),
                                      (ColorSpace.SRGB_LINEAR, Gamut.CLIP, (0.0, 1.0, 0.0)),
                                      (ColorSpace.SRGB_LINEAR, Gamut.KEEP, expected)):
            with self.subTest(space=space, gamut=gamut):
                result = XYZ_to_RGB(self.green_2020, big_float=False, color_space=space, gamut=gamut, depth=16,
                                    output=RGBOut.NORMALIZED)
                if space == ColorSpace.SCRGB:
                    result = scRGB(result, decode=True)
                self.assertTrue(all_close(result, linear_, 1e-7), result)
        # Code 0 is -0.5, so the clipped red is the lowest code
        result = XYZ_to_RGB(self.green_2020, big_float=False, color_space=ColorSpace.SCRGB, depth=16)
        self.assertEqual(result[0], 0)

    def test_round_trip(self):
        """Test that values outside 0-1 come back from XYZ, as codes and as linear floats, also brighter than
        the white"""
        # Linear -0.378, 3.162 and 6.824: Y = 2.674
        codes = (1000, 30000, 60000)
        XYZ = RGB_to_XYZ(codes, color_space=ColorSpace.SCRGB, depth=16, output=ScaleOut.NORMALIZED)
        self.assertGreater(XYZ[1], 1)
        for gamut in Gamut:
            with self.subTest(gamut=gamut):
                result = XYZ_to_RGB(XYZ, big_float=False, color_space=ColorSpace.SCRGB, gamut=gamut, depth=16)
                self.assertEqual(result, codes)
        linear_ = (-0.3, 0.5, 1.2)
        XYZ = RGB_to_XYZ(linear_, color_space=ColorSpace.SRGB_LINEAR, output=ScaleOut.NORMALIZED)
        result = XYZ_to_RGB(XYZ, big_float=False, color_space=ColorSpace.SRGB_LINEAR, gamut=Gamut.KEEP,
                            output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, linear_, 1e-12), result)

    def test_above_the_white(self):
        """Test that XYZ, L*a*b* and Yxy take colors brighter than the white: twice the D65 white is
        linear sRGB (2, 2, 2), its L* is above 100, and Lab and Yxy give the same XYZ back"""
        XYZ = (95.047 * 2, 200.0, 108.883 * 2)
        result = XYZ_to_RGB(XYZ, color_space=ColorSpace.SRGB_LINEAR, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, (2.0, 2.0, 2.0), 5e-4), result)
        # CLIP keeps the white of an encoded space
        self.assertEqual(XYZ_to_RGB(XYZ, color_space=ColorSpace.SRGB), (255, 255, 255))
        lab = XYZ_to_Lab(XYZ, xyz_white=Illuminant.D65, lab_white=Illuminant.D65)
        self.assertGreater(lab[0], 100)
        result = Lab_to_XYZ(lab, lab_white=Illuminant.D65, xyz_white=Illuminant.D65)
        self.assertTrue(all_close(result, XYZ, 1e-9), result)
        result = Yxy_to_XYZ(XYZ_to_Yxy(XYZ))
        self.assertTrue(all_close(result, XYZ, 1e-9), result)

    def test_negative_xyz(self):
        """Test XYZ values below 0, which RGB spaces with imaginary primaries give: ACEScg red has Z < 0, and
        ACES2065-1 blue Y < 0. They go back to the same RGB, and X + Y + Z = 0 has no chromaticity."""
        normalized = {"big_float": False, "gamut": Gamut.KEEP, "output": RGBOut.NORMALIZED}
        for space, color in ((ColorSpace.ACESCG, (1.0, 0.0, 0.0)), (ColorSpace.ACES2065_1, (0.0, 0.0, 1.0))):
            with self.subTest(space=space):
                XYZ = RGB_to_XYZ(color, color_space=space, output=ScaleOut.NORMALIZED)
                self.assertLess(min(XYZ), 0)
                result = XYZ_to_RGB(XYZ, color_space=space, **normalized)
                self.assertTrue(all_close(result, color, 1e-12), result)
        self.assertEqual(check_XYZ((50, -1, 50)), (50.0, -1.0, 50.0))
        # x = X / (X + Y + Z) = -1 / 99 and y = 50 / 99
        result = XYZ_to_Yxy(-1.0, 50.0, 50.0)
        self.assertTrue(all_close(result, (50.0, -1 / 99, 50 / 99), 1e-12), result)
        with self.assertRaises(ValueError):
            XYZ_to_Yxy(1.0, -1.0, 0.0)


class TestNegatives(unittest.TestCase):
    """Tests for the Negatives options of the transfer functions with a power curve"""

    CURVES = {"sRGB": sRGB, "Rec709": Rec709, "Rec2020": Rec2020, "PQ": PQ, "HLG": HLG, "ROMM": ROMM, "ECI": ECI,
              "SMPTE_240M": SMPTE_240M, "gamma 2.2": lambda *args, **kwargs: gamma_function(*args, gamma=2.2, **kwargs)}

    def test_styles(self):
        """Test the three styles with sRGB, whose linear segment is 12.92 x"""
        linear_ = (-0.1, 0.5, 1.5)
        mirror = -(1.055 * 0.1 ** (1 / 2.4) - 0.055)
        self.assertAlmostEqual(sRGB(linear_)[0], mirror, delta=1e-15)
        self.assertAlmostEqual(sRGB(linear_, negatives=Negatives.LINEAR)[0], -1.292, delta=1e-15)
        self.assertEqual(sRGB(linear_, negatives=Negatives.CLAMP)[0], 0.0)
        # Above 1 the curve goes on, the same for all three
        above = 1.055 * 1.5 ** (1 / 2.4) - 0.055
        for negatives in Negatives:
            with self.subTest(negatives=negatives):
                self.assertAlmostEqual(sRGB(linear_, negatives=negatives)[2], above, delta=1e-15)

    def test_round_trips(self):
        """Test that each curve decodes what it encoded, with MIRROR and LINEAR"""
        linear_ = (-0.25, 0.5, 1.5)
        for name, curve in self.CURVES.items():
            for negatives in (Negatives.MIRROR, Negatives.LINEAR):
                with self.subTest(curve=name, negatives=negatives):
                    encoded = curve(linear_, negatives=negatives)
                    result = curve(encoded, decode=True, negatives=negatives)
                    self.assertTrue(all_close(result, linear_, 1e-12), result)

    def test_in_range(self):
        """Test that the styles only change values below 0"""
        values = (0.0, 0.25, 1.0)
        for name, curve in self.CURVES.items():
            for decode in (False, True):
                with self.subTest(curve=name, decode=decode):
                    results = {curve(values, decode=decode, negatives=negatives) for negatives in Negatives}
                    self.assertEqual(len(results), 1)

    def test_no_linear_segment(self):
        """Test that LINEAR mirrors on the curves without a linear segment"""
        values = (-0.25, 0.5, 1.5)
        for name in ("PQ", "HLG", "gamma 2.2"):
            curve = self.CURVES[name]
            with self.subTest(curve=name):
                self.assertEqual(curve(values, negatives=Negatives.LINEAR), curve(values, negatives=Negatives.MIRROR))

    def test_errors(self):
        """Test a wrong negatives argument, an option on a curve without it, and PQ's highest code"""
        with self.assertRaises(TypeError):
            sRGB((-0.1, 0.5, 0.5), negatives="mirror")
        with self.assertRaises(TypeError):
            XYZ_to_RGB(50.0, 50.0, 50.0, color_space=ColorSpace.ARRI_WIDE_GAMUT_3,
                       options={"negatives": Negatives.LINEAR})
        with self.assertRaises(ValueError):
            PQ((2.5, 0.5, 0.5), decode=True)

    def test_xyz_functions(self):
        """Test that the XYZ functions pass negatives on, and that it matters only with KEEP"""
        green = RGB_to_XYZ(0.0, 1.0, 0.0, color_space=ColorSpace.REC_2020, output=ScaleOut.NORMALIZED)
        normalized = {"big_float": False, "output": RGBOut.NORMALIZED}
        options = {"negatives": Negatives.LINEAR}
        mirror = XYZ_to_RGB(green, gamut=Gamut.KEEP, **normalized)
        linear_ = XYZ_to_RGB(green, gamut=Gamut.KEEP, options=options, **normalized)
        self.assertLess(linear_[0], mirror[0])
        self.assertEqual(linear_[1], mirror[1])
        self.assertEqual(XYZ_to_RGB(green, options=options, **normalized), XYZ_to_RGB(green, **normalized))


class TestLogCurvesBelowZero(unittest.TestCase):
    """Tests for the log curves whose published formulas end just below 0, and D-Log's inverse"""

    def test_round_trips(self):
        """Test that the curves decode what they encoded, far below 0 too"""
        values = (-0.5, -0.02, 0.18)
        for curve in (NLog, Protune, REDlog, REDlogFilm, DJI_DLog):
            with self.subTest(curve=curve.__name__):
                result = curve(curve(values), decode=True)
                self.assertTrue(all_close(result, values, 1e-12), result)

    def test_straight_line(self):
        """Test that Protune and REDLogFilm go on below 0 with their slope at 0, and keep the formula above"""
        self.assertAlmostEqual(Protune((-0.01,) * 3)[0], -0.01 * 112 / math.log(113), delta=1e-15)
        self.assertAlmostEqual(Protune((0.18,) * 3)[0], math.log1p(0.18 * 112) / math.log(113), delta=1e-15)
        offset = 0.01079775
        black = (685 + 300 * math.log10(offset)) / 1023
        slope = 300 * (1 - offset) / (1023 * math.log(10) * offset)
        result = REDlogFilm((-0.02,) * 3, black_offset=offset)[0]
        self.assertAlmostEqual(result, black - 0.02 * slope, delta=1e-15)

    def test_dji_dlog(self):
        """Test that D-Log decodes its own encoding exactly, around the breakpoint 0.0078 too"""
        values = (0.0077, 0.0078, 0.00781)
        result = DJI_DLog(DJI_DLog(values), decode=True)
        self.assertTrue(all_close(result, values, 1e-15), result)
        self.assertTrue(all_close(DJI_DLog(DJI_DLog((0.5, 1.0, 3.0)), decode=True), (0.5, 1.0, 3.0), 1e-14))

    def test_keep(self):
        """Test KEEP into the color spaces of these curves, with Rec. 2020 green, which has R below 0 in them"""
        green = RGB_to_XYZ(0.0, 1.0, 0.0, color_space=ColorSpace.REC_2020, output=ScaleOut.NORMALIZED)
        for space in (ColorSpace.PROTUNE_NATIVE, ColorSpace.DRAGONCOLOR2, ColorSpace.DJI_D_GAMUT):
            with self.subTest(space=space):
                RGB = XYZ_to_RGB(green, big_float=False, color_space=space, gamut=Gamut.KEEP,
                                 output=RGBOut.NORMALIZED)
                result = RGB_to_XYZ(RGB, color_space=space, output=ScaleOut.NORMALIZED)
                self.assertTrue(all_close(result, green, 1e-12), result)
