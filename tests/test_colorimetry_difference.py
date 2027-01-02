"""Tests for the `colorimetry.difference` module"""
import math
import unittest

from color_utilities import CMCWeights, get_DeltaE2000, get_DeltaE_OK, settings
from color_utilities.colorimetry import get_DeltaE1976, get_DeltaE1994, get_DeltaE_CMC


class TestColorDifference(unittest.TestCase):
    """Tests for the color differences"""

    # Sharma, Wu and Dalal 2005, the test data: L*a*b* 1, L*a*b* 2 and the difference to 4 decimals:
    # https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt
    SHARMA_DATA = (
        (50.0000, 2.6772, -79.7751, 50.0000, 0.0000, -82.7485, 2.0425),
        (50.0000, 3.1571, -77.2803, 50.0000, 0.0000, -82.7485, 2.8615),
        (50.0000, 2.8361, -74.0200, 50.0000, 0.0000, -82.7485, 3.4412),
        (50.0000, -1.3802, -84.2814, 50.0000, 0.0000, -82.7485, 1.0000),
        (50.0000, -1.1848, -84.8006, 50.0000, 0.0000, -82.7485, 1.0000),
        (50.0000, -0.9009, -85.5211, 50.0000, 0.0000, -82.7485, 1.0000),
        (50.0000, 0.0000, 0.0000, 50.0000, -1.0000, 2.0000, 2.3669),
        (50.0000, -1.0000, 2.0000, 50.0000, 0.0000, 0.0000, 2.3669),
        (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0009, 7.1792),
        (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0010, 7.1792),
        (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0011, 7.2195),
        (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0012, 7.2195),
        (50.0000, -0.0010, 2.4900, 50.0000, 0.0009, -2.4900, 4.8045),
        (50.0000, -0.0010, 2.4900, 50.0000, 0.0010, -2.4900, 4.8045),
        (50.0000, -0.0010, 2.4900, 50.0000, 0.0011, -2.4900, 4.7461),
        (50.0000, 2.5000, 0.0000, 50.0000, 0.0000, -2.5000, 4.3065),
        (50.0000, 2.5000, 0.0000, 73.0000, 25.0000, -18.0000, 27.1492),
        (50.0000, 2.5000, 0.0000, 61.0000, -5.0000, 29.0000, 22.8977),
        (50.0000, 2.5000, 0.0000, 56.0000, -27.0000, -3.0000, 31.9030),
        (50.0000, 2.5000, 0.0000, 58.0000, 24.0000, 15.0000, 19.4535),
        (50.0000, 2.5000, 0.0000, 50.0000, 3.1736, 0.5854, 1.0000),
        (50.0000, 2.5000, 0.0000, 50.0000, 3.2972, 0.0000, 1.0000),
        (50.0000, 2.5000, 0.0000, 50.0000, 1.8634, 0.5757, 1.0000),
        (50.0000, 2.5000, 0.0000, 50.0000, 3.2592, 0.3350, 1.0000),
        (60.2574, -34.0099, 36.2677, 60.4626, -34.1751, 39.4387, 1.2644),
        (63.0109, -31.0961, -5.8663, 62.8187, -29.7946, -4.0864, 1.2630),
        (61.2901, 3.7196, -5.3901, 61.4292, 2.2480, -4.9620, 1.8731),
        (35.0831, -44.1164, 3.7933, 35.0232, -40.0716, 1.5901, 1.8645),
        (22.7233, 20.0904, -46.6940, 23.0331, 14.9730, -42.5619, 2.0373),
        (36.4612, 47.8580, 18.3852, 36.2715, 50.5065, 21.2231, 1.4146),
        (90.8027, -2.0831, 1.4410, 91.1528, -1.6435, 0.0447, 1.4441),
        (90.9257, -0.5406, -0.9208, 88.6381, -0.8985, -0.7239, 1.5381),
        (6.7747, -0.2908, -2.4247, 5.8714, -0.0985, -2.2286, 0.6377),
        (2.0776, 0.0795, -1.1350, 0.9033, -0.0636, -0.5514, 0.9082))

    def test_sharma_data(self):
        """Test CIEDE2000 against the 34 pairs of Sharma's test data, in both orders"""
        for row in self.SHARMA_DATA:
            with self.subTest(row=row):
                self.assertEqual(round(get_DeltaE2000(row[0:3], row[3:6]), 4), row[6])
                self.assertEqual(round(get_DeltaE2000(row[3:6], row[0:3]), 4), row[6])

    def test_color_js(self):
        """Test CIEDE2000 against Color.js 0.7.1's deltaE2000, for colors far apart and near gray"""
        for lab1, lab2, expected in (
                ((9.661652850760918, 80.15871057294248, 107.4485994444455),
                 (3.5878594981449936, -117.22899522503326, -107.72274713391566), 72.93686475946642),
                ((47.968300128340864, -112.27138314036252, -65.13644007273784),
                 (4.938207289640888, 111.4798007865808, -38.98817993653388), 115.89751729034694),
                ((72.63943090692136, 0.05491515763798471, -1.0409455783855845),
                 (63.79440122460686, 2.5500829180470124, 1.24360361613501), 8.09298190285677),
                ((50, 0, 0), (60, 10, -10), 15.92276474758564)):
            with self.subTest(lab1=lab1):
                self.assertTrue(math.isclose(get_DeltaE2000(lab1, lab2), expected, abs_tol=1e-12))

    def test_weights_and_same_color(self):
        """Test that the same color gives 0, and kL, kC, kH divide their difference"""
        self.assertEqual(get_DeltaE2000((50, 20, -30), (50, 20, -30)), 0.0)
        self.assertEqual(get_DeltaE2000((40, 0, 0), (60, 0, 0), kL=2),
                         get_DeltaE2000((40, 0, 0), (60, 0, 0)) / 2)
        self.assertLess(get_DeltaE2000((50, 20, 0), (50, 40, 0), kC=2), get_DeltaE2000((50, 20, 0), (50, 40, 0)))

    def test_older_formulas(self):
        """Test CIE 1994, CMC(l:c) and CIE 1976 against the formulas of CIE 015:2018 calculated with 50 digits, for \
            references on both sides of the limits of CMC (an L* of 16, the hues 164 and 345) and for a gray"""
        for reference, sample, cie_1994, acceptability, perceptibility, squared_distance in (
                ((50, 20, 30), (55, 25, 20), 8.552709717211654, 13.155076946425835, 13.743598554436185, 150),
                ((10, -20, -30), (12, -15, -35), 4.891924343534418, 4.883121800169668, 5.94422451669526, 54),
                ((16, 5, -2), (15, 4, -1), 1.5429263463895326, 1.8176953762359034, 2.4846883382012757, 3),
                ((70, -40, 20), (65, -42, 30), 7.104312589005773, 5.333601329279264, 6.311665130572141, 129),
                ((40, 50, -10), (45, 40, 10), 12.795532227488854, 11.640644742680262, 12.482743660518823, 525),
                ((60, 0, 0), (60, 3, 4), 5.0, 7.836990595611285, 7.836990595611285, 25),
                ((60, 3, 4), (60, 0, 0), 4.081632653061225, 5.33395942486351, 5.33395942486351, 25)):
            with self.subTest(reference=reference, sample=sample):
                self.assertAlmostEqual(get_DeltaE1994(reference, sample), cie_1994, places=12)
                self.assertAlmostEqual(get_DeltaE_CMC(reference, sample), acceptability, places=12)
                self.assertAlmostEqual(
                    get_DeltaE_CMC(reference, sample, weights=CMCWeights.PERCEPTIBILITY), perceptibility, places=12)
                self.assertAlmostEqual(get_DeltaE1976(reference, sample), math.sqrt(squared_distance), places=12)
                self.assertEqual(get_DeltaE1976(reference, sample), get_DeltaE1976(sample, reference))
                for function in (get_DeltaE1994, get_DeltaE_CMC, get_DeltaE1976):
                    self.assertEqual(function(reference, reference), 0.0)

    def test_colour_science(self):
        """Test CIE 1994 and CMC(l:c) against the tests of colour-science, for very saturated colors: \
            https://github.com/colour-science/colour/blob/develop/colour/difference/tests/test_delta_e.py"""
        reference = (100.0, 21.57210357, 272.2281935)
        for function, sample, expected in (
                (get_DeltaE1994, (100.0, 426.67945353, 72.39590835), 83.779225500887094),
                (get_DeltaE1994, (100.0, 74.05216981, 276.45318193), 10.053931954553839),
                (get_DeltaE_CMC, (100.0, 426.67945353, 72.39590835), 172.70477129),
                (get_DeltaE_CMC, (100.0, 74.05216981, 276.45318193), 20.59732717),
                (get_DeltaE_CMC, (100.0, 8.32281957, -73.58297716), 121.71841479)):
            with self.subTest(function=function.__name__, sample=sample):
                self.assertAlmostEqual(function(reference, sample), expected, places=8)

    def test_weights_of_older_formulas(self):
        """Test that the weights divide the differences in lightness, chroma and hue"""
        gray = (50, 0, 0)
        self.assertAlmostEqual(get_DeltaE1994(gray, (60, 0, 0), kL=2), 5, places=12)
        self.assertAlmostEqual(get_DeltaE1994(gray, (50, 6, 8), kC=2), 5, places=12)
        # The same chroma, so the hue is the only difference
        self.assertAlmostEqual(get_DeltaE1994((50, 30, 40), (50, 40, 30), kH=2),
                               get_DeltaE1994((50, 30, 40), (50, 40, 30)) / 2, places=12)
        self.assertAlmostEqual(get_DeltaE_CMC(gray, (60, 0, 0), weights=CMCWeights.PERCEPTIBILITY),
                               2 * get_DeltaE_CMC(gray, (60, 0, 0), weights=CMCWeights.ACCEPTABILITY), places=12)

    def test_delta_e_ok(self):
        """Test deltaEOK, the Euclidean distance in Oklab"""
        self.assertEqual(get_DeltaE_OK((1, 0, 0), (0, 0, 0)), 1.0)
        self.assertTrue(math.isclose(get_DeltaE_OK((0.5, 0.03, 0.04), (0.5, 0, 0)), 0.05, abs_tol=1e-15))
        self.assertEqual(get_DeltaE_OK((0.5, 0.1, -0.1), (0.5, 0.1, -0.1)), 0.0)

    def test_errors(self):
        """Test the checks of the color difference functions"""
        for call, error in ((lambda: get_DeltaE2000((50, 0), (50, 0, 0)), ValueError),
                            (lambda: get_DeltaE2000((50, 0, 0), (50, 0, 0), kL=0), ValueError),
                            (lambda: get_DeltaE2000((50, 0, 0), (50, 0, 0), kH="1"), TypeError),
                            (lambda: get_DeltaE1994((50, 0), (50, 0, 0)), ValueError),
                            (lambda: get_DeltaE1994((50, 0, 0), (50, 0, 0), kC=-1), ValueError),
                            (lambda: get_DeltaE1994((50, 0, 0), (50, 0, 0), kL="1"), TypeError),
                            (lambda: get_DeltaE_CMC((50, 0, 0), (50, "0", 0)), TypeError),
                            (lambda: get_DeltaE_CMC((50, 0, 0), (50, 0, 0), weights=(2, 1)), TypeError),
                            (lambda: get_DeltaE1976((50, 0, 0), (50, 0)), ValueError),
                            (lambda: get_DeltaE_OK((0.5, 0, "0"), (0.5, 0, 0)), TypeError)):
            with self.subTest(call=call), self.assertRaises(error):
                call()
        # Lightness below 0 is an imaginary color, refused only with allow_imaginary_colors off
        self.assertTrue(math.isclose(get_DeltaE_OK((0.5, 0, 0), (-0.1, 0, 0)), 0.6, abs_tol=1e-15))
        with settings(allow_imaginary_colors=False):
            for call in (lambda: get_DeltaE2000((-1, 0, 0), (50, 0, 0)),
                         lambda: get_DeltaE1994((50, 0, 0), (-1, 0, 0)),
                         lambda: get_DeltaE_CMC((-1, 0, 0), (50, 0, 0)),
                         lambda: get_DeltaE1976((50, 0, 0), (-1, 0, 0)),
                         lambda: get_DeltaE_OK((0.5, 0, 0), (-0.1, 0, 0))):
                with self.subTest(call=call), self.assertRaises(ValueError):
                    call()
