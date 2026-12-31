"""Tests for the whites given as X, Y, Z values, in every function that takes a white"""
# pylint: disable=invalid-name
import unittest
from inspect import signature

import numpy

from color_utilities import (Adaptation, Color, ColorSpace, Illuminant, IndependentSpace, Observer, RGBOut, ScaleOut,
                             colorimetry, convert)
from color_utilities.colorimetry import (apply_chromatic_adaptation, get_working_space_matrix, Lab_to_XYZ, RGB_to_Lab,
                                         RGB_to_XYZ, XYZ_to_Lab, XYZ_to_RGB, XYZ_to_Yxy)
from color_utilities.data.illuminants import ILLUMINANTS

from .helpers import all_close
from .icc_profiles import make_press_profile


class TestWhites(unittest.TestCase):
    """Tests for the whites given as X, Y, Z values

    A white given as the values of an illuminant has to give what the illuminant's member gives. Illuminant A is
    the own illuminant of no color space, so its matrices are always adapted."""

    # The values each function gets, by the name of the color form it converts from
    VALUES = {"RGB": (0.2, 0.5, 0.8), "XYZ": (30, 40, 20), "Yxy": (40.0, 0.3, 0.35), "Lab": (50, 20, -30),
              "LChab": (50, 40, 250), "Luv": (50, 20, -30), "LChuv": (50, 40, 250), "Oklab": (0.6, 0.1, -0.1),
              "is": (30, 40, 20)}
    # Whites that aren't 3 finite numbers above 0, and not Illuminant members either
    WRONG_WHITES = ((0.9, 1.0), (0.9, 0, 0.8), (0.9, float("nan"), 0.8), (0.9, True, 0.8), ("0.9", 1.0, 0.8), "D50", 6500)

    def test_functions(self):
        """Test every function of colorimetry with a white, for both observers and in any scale and sequence"""
        tested = set()
        for name in colorimetry.__all__:
            function = getattr(colorimetry, name)
            parameters = signature(function).parameters if callable(function) else {}
            whites = [i for i in parameters if i.endswith("white") and isinstance(parameters[i].default, Illuminant)]
            for white in whites:
                tested.add(name)
                values, arguments = self.VALUES[name.partition("_")[0]], {}
                if name.endswith("_to_RGB"):
                    arguments["output"] = RGBOut.NORMALIZED
                for observer in Observer if "observer" in parameters else (None,):
                    if observer is not None:
                        arguments["observer"] = observer
                    X, Y, Z = ILLUMINANTS[observer or Observer.DEG_2][Illuminant.A]
                    expected = function(values, **arguments, **{white: Illuminant.A})
                    for given in ((X, Y, Z), [X * 100, Y * 100, Z * 100], numpy.array((X, Y, Z))):
                        with self.subTest(function=name, white=white, observer=observer, given=type(given)):
                            result = function(values, **arguments, **{white: given})
                            if name == "is_in_gamut":
                                self.assertEqual(result, expected)
                            else:
                                self.assertTrue(all_close(result, expected, 1e-12), (result, expected))
        self.assertEqual(len(tested), 20)

    def test_matrices(self):
        """Test the matrices of the color spaces and the chromatic adaptation"""
        for observer in Observer:
            A, D65 = ILLUMINANTS[observer][Illuminant.A], ILLUMINANTS[observer][Illuminant.D65]
            with self.subTest(observer=observer):
                for to_xyz in (True, False):
                    self.assertEqual(
                        get_working_space_matrix(ColorSpace.SRGB, white=A, observer=observer, to_xyz=to_xyz),
                        get_working_space_matrix(ColorSpace.SRGB, white=Illuminant.A, observer=observer, to_xyz=to_xyz))
                expected = tuple(apply_chromatic_adaptation((0.3, 0.4, 0.2), Illuminant.D65, Illuminant.A, observer))
                for whites in ((D65, A), (Illuminant.D65, A), (D65, Illuminant.A)):
                    self.assertEqual(tuple(apply_chromatic_adaptation((0.3, 0.4, 0.2), *whites, observer)), expected)

    def test_white_is_exact(self):
        """Test that RGB white gives exactly the X, Y, Z of the white and the other way around, even for the color
        space's own white, where the member keeps the color space's xy white"""
        D65 = ILLUMINANTS[Observer.DEG_2][Illuminant.D65]
        for white in (D65, (0.9, 1.0, 0.8)):
            for adaptation in (Adaptation.BRADFORD, Adaptation.CAT02):
                with self.subTest(white=white, adaptation=adaptation):
                    arguments = {"white": white, "adaptation": adaptation}
                    result = RGB_to_XYZ(255, 255, 255, output=ScaleOut.NORMALIZED, **arguments)
                    self.assertTrue(all_close(result, white, 1e-12), result)
                    result = XYZ_to_RGB(white, big_float=False, output=RGBOut.NORMALIZED, **arguments)
                    self.assertTrue(all_close(result, (1.0, 1.0, 1.0), 1e-12), result)
                    self.assertTrue(all_close(RGB_to_Lab(255, 255, 255, **arguments), (100, 0, 0), 1e-9))
        result = RGB_to_XYZ(255, 255, 255, white=Illuminant.D65, output=ScaleOut.NORMALIZED)
        self.assertFalse(all_close(result, D65, 1e-6), result)

    def test_same_white(self):
        """Test that nothing is adapted between two equal whites, and that black gets the chromaticity of the white"""
        white, XYZ = (0.9, 1.0, 0.8), (0.3, 0.4, 0.2)
        self.assertEqual(tuple(apply_chromatic_adaptation(XYZ, white, white)), XYZ)
        lab = XYZ_to_Lab(XYZ, big_float=False, xyz_white=white, lab_white=white)
        expected = XYZ_to_Lab(XYZ, big_float=False, xyz_white=white, lab_white=white, adaptation=Adaptation.CAT02)
        self.assertEqual(lab, expected)
        result = Lab_to_XYZ(lab, lab_white=white, xyz_white=white, output=ScaleOut.NORMALIZED)
        self.assertTrue(all_close(result, XYZ, 1e-12), result)
        result = XYZ_to_Yxy(0, 0, 0, white=white)
        self.assertTrue(all_close(result, (0.0, 0.9 / 2.7, 1 / 2.7), 1e-12), result)

    def test_convert(self):
        """Test the whites of convert: the source's, the target's, and one that two forms of the same values share"""
        S, A = IndependentSpace, ILLUMINANTS[Observer.DEG_2][Illuminant.A]
        for source, target, color in ((S.LAB, S.LUV, (50, 20, -30)), (S.LCHUV, S.LAB, (50, 40, 250)),
                                      (ColorSpace.SRGB, S.XYZ, (0.2, 0.5, 0.8)), (S.YXY, ColorSpace.SRGB, (0.4, 0.3, 0.35)),
                                      (S.XYZ, S.OKLAB, (0.3, 0.4, 0.2)), (S.LAB, S.LCHAB, (50, 20, -30))):
            for side, form in (("source_white", source), ("target_white", target)):
                if form in (ColorSpace.SRGB, S.OKLAB):
                    continue
                with self.subTest(source=source, target=target, side=side):
                    result = convert(color, source=source, target=target, big_float=False, **{side: A})
                    expected = convert(color, source=source, target=target, big_float=False, **{side: Illuminant.A})
                    self.assertTrue(all_close(result, expected, 1e-12), (result, expected))
        with self.assertRaises(ValueError):
            convert("ff8040", source=ColorSpace.SRGB, target=S.OKLAB, target_white=A)

    def test_color(self):
        """Test a Color with a white given as X, Y, Z values: its property, its conversions and its equality"""
        S, A = IndependentSpace, ILLUMINANTS[Observer.DEG_2][Illuminant.A]
        color, member = Color(50, 20, -30, space=S.LAB, white=A), Color(50, 20, -30, space=S.LAB, white=Illuminant.A)
        self.assertEqual(color.white, A)
        self.assertIn(f"white={A}", repr(color))
        same = Color(50, 20, -30, space=S.LAB, white=numpy.array(A) * 100)
        self.assertTrue(all_close(same.white, A, 1e-15), same.white)
        self.assertEqual(len({color, Color(50, 20, -30, space=S.LAB, white=list(A)), member}), 2)
        for space in (S.XYZ, S.LCHAB, S.OKLCH, ColorSpace.DISPLAY_P3):
            with self.subTest(space=space):
                self.assertTrue(all_close(color.convert_to(space).values, member.convert_to(space).values, 1e-12))
        # The new color keeps the white, and another one is adapted to
        self.assertEqual(color.convert_to(S.LCHAB).white, A)
        self.assertIs(color.convert_to(S.LAB, white=A), color)
        result = Color("ff8040").convert_to(S.LAB, white=A)
        self.assertTrue(all_close(result.values, RGB_to_Lab("ff8040", white=Illuminant.A), 1e-12), result)
        self.assertTrue(color.is_in_gamut())
        self.assertAlmostEqual(color.get_DeltaE2000(member), 0, places=9)
        with self.assertRaises(ValueError):
            Color(0.6, 0.1, -0.1, space=S.OKLAB, white=numpy.array(A))

    def test_none(self):
        """Test that None for a white, an observer, a color space or an adaptation raises a TypeError"""
        for name in colorimetry.__all__:
            function, values = getattr(colorimetry, name), self.VALUES.get(name.partition("_")[0])
            if values is None or not callable(function):
                continue
            parameters = signature(function).parameters
            # RGB_to_RGB needs both of its color spaces
            arguments = {i: ColorSpace.SRGB for i in ("source", "target") if i in parameters}
            if "profile" in parameters:
                arguments["profile"] = make_press_profile()
            function(values, **arguments)
            options = [i for i, parameter in parameters.items()
                       if isinstance(parameter.default, (Adaptation, ColorSpace, Illuminant, Observer))]
            for option in (*options, *arguments):
                with self.subTest(function=name, option=option), self.assertRaises(TypeError):
                    function(values, **{**arguments, option: None})
        for option in ("observer", "adaptation"):
            with self.subTest(function="convert", option=option), self.assertRaises(TypeError):
                convert(30, 40, 20, source=IndependentSpace.XYZ, target=IndependentSpace.LAB, **{option: None})

    def test_errors(self):
        """Test the whites that are neither Illuminant members nor 3 finite numbers above 0"""
        for white in self.WRONG_WHITES:
            for call in (lambda white=white: RGB_to_XYZ("7838d5", white=white),
                         lambda white=white: XYZ_to_Lab(30, 40, 20, lab_white=white),
                         lambda white=white: get_working_space_matrix(ColorSpace.SRGB, white=white),
                         lambda white=white: apply_chromatic_adaptation((0.3, 0.4, 0.2), white, Illuminant.D50),
                         lambda white=white: Color(50, 20, -30, space=IndependentSpace.LAB, white=white)):
                with self.subTest(white=white), self.assertRaises((TypeError, ValueError)):
                    call()
