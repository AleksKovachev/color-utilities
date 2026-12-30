"""Tests for the `colorimetry.adaptation` module"""
# pylint: disable=invalid-name
import unittest

import numpy

from color_utilities import Adaptation, Illuminant, Observer
from color_utilities.colorimetry import apply_chromatic_adaptation, get_adaptation_matrix
from color_utilities.data.illuminants import ILLUMINANTS

from .helpers import all_close


class TestChromaticAdaptation(unittest.TestCase):
    """Tests for get_adaptation_matrix and apply_chromatic_adaptation

    The expected matrices adapt the 2° D65 white of ILLUMINANTS to its D50 white. They are
    colour-science 0.4.7's results (matrix_chromatic_adaptation_VonKries) for the same two whites."""

    d65 = ILLUMINANTS[Observer.DEG_2][Illuminant.D65]
    d50 = ILLUMINANTS[Observer.DEG_2][Illuminant.D50]
    D65_TO_D50 = {
        Adaptation.BRADFORD: (( 1.0478112437,  0.0228866025, -0.0501269760),
                              ( 0.0295423983,  0.9904844035, -0.0170490956),
                              (-0.0092344897,  0.0150436168,  0.7521316355)),
        Adaptation.VON_KRIES: (( 1.0160803316,  0.0552296614, -0.0521325957),
                               ( 0.0060665866,  0.9955661181, -0.0012235396),
                               ( 0.0,           0.0,           0.7578869061)),
        Adaptation.CAT02: (( 1.0424826937,  0.0308011846, -0.0527444233),
                           ( 0.0221295995,  1.0018821940, -0.0210461821),
                           (-0.0011629502, -0.0034171226,  0.7620404213)),
        Adaptation.CAT16: (( 1.0108226168,  0.0405990541, -0.0341059915),
                           ( 0.0054138769,  0.9935956309,  0.0011559578),
                           ( 0.0002508483, -0.0114801597,  0.7682115077)),
    }

    def test_d65_to_d50(self):
        """Test the D65 to D50 matrices of four methods to 1e-9"""
        for adaptation, expected in self.D65_TO_D50.items():
            with self.subTest(adaptation=adaptation):
                result = get_adaptation_matrix(self.d65, self.d50, adaptation)
                self.assertLess(numpy.abs(numpy.array(result) - expected).max(), 1e-9)

    def test_every_method(self):
        """Test that every method takes the source white to the target white, gives no change for the
        same white, and that the way back is the inverse"""
        for adaptation in Adaptation:
            with self.subTest(adaptation=adaptation):
                forward = numpy.array(get_adaptation_matrix(self.d65, self.d50, adaptation))
                back = numpy.array(get_adaptation_matrix(self.d50, self.d65, adaptation))
                same = get_adaptation_matrix(self.d65, self.d65, adaptation)
                self.assertLess(numpy.abs(forward @ self.d65 - self.d50).max(), 1e-12)
                self.assertLess(numpy.abs(back @ forward - numpy.eye(3)).max(), 1e-12)
                self.assertLess(numpy.abs(same - numpy.eye(3)).max(), 1e-12)

    def test_apply(self):
        """Test that apply_chromatic_adaptation uses the matrix of the two illuminants' whites"""
        XYZ = (0.4, 0.3, 0.2)
        expected = numpy.array(self.D65_TO_D50[Adaptation.BRADFORD]) @ XYZ
        result = apply_chromatic_adaptation(XYZ, Illuminant.D65, Illuminant.D50)
        self.assertLess(numpy.abs(numpy.array(result) - expected).max(), 1e-9)
        # The same illuminant changes nothing, not even the last digit
        for adaptation in Adaptation:
            with self.subTest(adaptation=adaptation):
                same = apply_chromatic_adaptation(XYZ, Illuminant.D65, Illuminant.D65, adaptation=adaptation)
                self.assertEqual(same, XYZ)
        # The result is a tuple of floats, also for ints
        for whites in ((Illuminant.D65, Illuminant.D50), (Illuminant.D65, Illuminant.D65)):
            result = apply_chromatic_adaptation((40, 30, 20), *whites)
            self.assertEqual((type(result), {type(i) for i in result}), (tuple, {float}))
        # The whites of the observer are used
        for observer in Observer:
            with self.subTest(observer=observer):
                src, dst = ILLUMINANTS[observer][Illuminant.D65], ILLUMINANTS[observer][Illuminant.A]
                result = apply_chromatic_adaptation(src, Illuminant.D65, Illuminant.A, observer=observer,
                                                    adaptation=Adaptation.CAT02)
                self.assertLess(numpy.abs(numpy.array(result) - dst).max(), 1e-12)
        # ICC D50 has no 10° values, so the 10° D50 is used
        d65_10, d50_10 = ILLUMINANTS[Observer.DEG_10][Illuminant.D65], ILLUMINANTS[Observer.DEG_10][Illuminant.D50]
        result = apply_chromatic_adaptation(d65_10, Illuminant.D65, Illuminant.ICC_D50, observer=Observer.DEG_10)
        self.assertLess(numpy.abs(numpy.array(result) - d50_10).max(), 1e-12)

    def test_errors(self):
        """Test the arguments that aren't members of their enums, an illuminant without 10° values, and the
        whites and X, Y, Z values that aren't 3 finite numbers of the right range"""
        for call in (lambda: apply_chromatic_adaptation((0.4, 0.3, 0.2), "D65", Illuminant.D50),
                     lambda: apply_chromatic_adaptation((0.4, 0.3, 0.2), Illuminant.D65, Illuminant.D50, "bradford"),
                     lambda: get_adaptation_matrix(self.d65, self.d50, "bradford")):
            with self.subTest(), self.assertRaises(TypeError):
                call()
        with self.assertRaises(ValueError):
            apply_chromatic_adaptation((0.4, 0.3, 0.2), Illuminant.D65, Illuminant.ACES, observer=Observer.DEG_10)
        for white in ((0.95, 1.0), (0.95, 0.0, 1.09), (0.95, float("nan"), 1.09), (0.95, True, 1.09), "white"):
            with self.subTest(white=white), self.assertRaises((TypeError, ValueError)):
                get_adaptation_matrix(white, self.d50)
        for XYZ in ((0.4, 0.3), (0.4, float("inf"), 0.2), ("0.4", 0.3, 0.2)):
            with self.subTest(XYZ=XYZ), self.assertRaises((TypeError, ValueError)):
                apply_chromatic_adaptation(XYZ, Illuminant.D65, Illuminant.D50)
        # Negative values are colors outside the spectral locus, and adapt like any other
        result = apply_chromatic_adaptation((0.4, -0.1, 0.2), Illuminant.D65, Illuminant.D50)
        back = apply_chromatic_adaptation(result, Illuminant.D50, Illuminant.D65)
        self.assertTrue(all_close(back, (0.4, -0.1, 0.2), 1e-12))

    def test_white_scale(self):
        """Test that the whites can be tuples, lists or arrays in any scale, and that the matrix takes
        the source white to the target white as given"""
        d65, d50 = numpy.array(self.d65), numpy.array(self.d50)
        result = get_adaptation_matrix(tuple(d65 * 100), list(d50 * 100))
        self.assertLess(numpy.abs(numpy.array(result) - self.D65_TO_D50[Adaptation.BRADFORD]).max(), 1e-9)
        result = get_adaptation_matrix(d65 * 2, d50)
        self.assertLess(numpy.abs(numpy.array(result) @ (d65 * 2) - d50).max(), 1e-12)
        # The matrix is a tuple of tuples of floats, as the ones of get_working_space_matrix
        self.assertEqual((type(result), {type(row) for row in result}), (tuple, {tuple}))
        self.assertEqual({type(i) for row in result for i in row}, {float})
        # Any scale of X, Y, Z
        result = apply_chromatic_adaptation((40, 30, 20), Illuminant.D65, Illuminant.D50)
        expected = apply_chromatic_adaptation((0.4, 0.3, 0.2), Illuminant.D65, Illuminant.D50)
        self.assertTrue(all_close(result, tuple(i * 100 for i in expected), 1e-12))
