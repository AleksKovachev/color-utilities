"""Tests for the `mixing` module"""
# pylint: disable=invalid-name
import itertools
import math
import unittest
from unittest import mock

import numpy

import color_utilities as cu
from color_utilities import (Gamut, GamutMapping, HueInterpolation, HueOut, Illuminant, MatrixSource, MixSpace, Observer,
                             RGBOut, mixing)
from color_utilities._internal import numeric
from color_utilities._internal.inputs import check_RGBA
from color_utilities.colorimetry import Lab_to_LChab, LChab_to_Lab
from color_utilities.data.illuminants import ILLUMINANTS
from color_utilities.research_models import RGB_to_HCL

from .constants import COLORS
from .helpers import all_close


class TestBlending(unittest.TestCase):
    """Tests for composite_colors (W3C Compositing 1, 5.1) and interpolate_color_with_alpha (CSS Color 4, 13.5)"""

    R, N = RGBOut.ROUND, RGBOut.NORMALIZED
    red, blue = (255, 0, 0), (0, 0, 255)

    def test_alpha_blend(self):
        """Test source-over: the alpha is a_s + a_b (1 - a_s), and each color counts as much as it covers"""
        self.assertEqual(cu.composite_colors((255, 128, 0, 51), (255, 255, 255, 204), output=self.R), (255, 225, 194, 214))
        self.assertEqual(cu.composite_colors("ff800033", "#ffffffcc"), "ffe1c2d6")
        self.assertEqual(cu.composite_colors(self.red, (0, 0, 255, 128), output=self.R), (*self.red, 255))
        self.assertEqual(cu.composite_colors((255, 0, 0, 0), (0, 0, 255, 128), output=self.R), (*self.blue, 128))
        self.assertEqual(cu.composite_colors((255, 0, 0, 0), (0, 0, 255, 0), output=self.R), (0, 0, 0, 0))
        # 0.5 of red, then 0.5 of blue under the other half: alpha 0.75, red 0.5 / 0.75, blue 0.25 / 0.75
        result = cu.composite_colors((1.0, 0.0, 0.0, 0.5), (0.0, 0.0, 1.0, 0.5), output=self.N)
        self.assertTrue(all_close(result, (2 / 3, 0.0, 1 / 3, 0.75), 1e-12), result)

    def test_blend(self):
        """Test the premultiplied mix: a fully transparent color doesn't pull the mix toward its color"""
        self.assertEqual(cu.interpolate_color_with_alpha((0.5, 0.0, 0.2), (1.0, 1.0, 0.6), output=self.N), (0.75, 0.5, 0.4, 1.0))
        self.assertEqual(cu.interpolate_color_with_alpha((0.5, 0.0, 0.2), (1.0, 1.0, 0.6)), "bf8066ff")
        self.assertEqual(cu.interpolate_color_with_alpha((255, 0, 0, 0), self.blue, output=self.R), (*self.blue, 128))
        self.assertEqual(cu.interpolate_color_with_alpha((255, 0, 0, 0), (0, 0, 255, 0), output=self.R), (0, 0, 0, 0))
        self.assertEqual(cu.interpolate_color_with_alpha(self.red, self.blue, factor=0, output=self.R), (*self.red, 255))
        self.assertEqual(cu.interpolate_color_with_alpha(self.red, self.blue, factor=1, output=RGBOut.HEXP), "#0000ffff")
        # Alpha 0.5 + 0.25 (1 - 0.5) = 0.625. Red 0.5 - 0.25 * 0.5 = 0.375 and blue 0.25, divided by it.
        result = cu.interpolate_color_with_alpha((1.0, 0.0, 0.0, 0.5), (0.0, 0.0, 1.0), factor=0.25, output=self.N)
        self.assertTrue(all_close(result, (0.6, 0.0, 0.4, 0.625), 1e-12), result)
        # 10 bits: 3 hex digits and codes 0-1023 for the alpha too
        self.assertEqual(cu.interpolate_color_with_alpha("3ff0000003ff", "0000003ff3ff", depth=10, output=self.R), (512, 0, 512, 1023))
        self.assertEqual(cu.interpolate_color_with_alpha("3ff0000003ff", "0000003ff000", depth=10), "3ff000000200")

    def test_rgba_input(self):
        """Test that the alpha is the 4th component, in the form of R, G and B, and that RGB is opaque"""
        self.assertEqual(check_RGBA("ff000080"), (1.0, 0.0, 0.0, 128 / 255))
        self.assertEqual(check_RGBA("#ff0000"), (1.0, 0.0, 0.0, 1.0))
        self.assertEqual(check_RGBA(numpy.array((0.0, 0.5, 1.0, 0.25))), (0.0, 0.5, 1.0, 0.25))
        self.assertEqual(check_RGBA((0, 0, 0)), (0.0, 0.0, 0.0, 1.0))

    def test_errors(self):
        """Test the factors and alphas outside their ranges, and alphas of another form than R, G, B"""
        for function in (cu.interpolate_color, cu.interpolate_color_with_alpha):
            for factor, error in ((-0.1, ValueError), (1.5, ValueError), (50, ValueError), (float("nan"), ValueError),
                                  (True, TypeError), ("0.5", TypeError)):
                with self.subTest(function=function.__name__, factor=factor), self.assertRaises(error):
                    function(self.red, self.blue, factor=factor)
        for color in ((255, 0, 0, 256), (1.0, 0.0, 0.0, 1.5), (255, 0, 0, -1), "ff0000g0"):
            with self.subTest(color=color), self.assertRaises(ValueError):
                cu.composite_colors(color, self.blue)
        for color in ((255, 0, 0, 0.5), (1.0, 0.0, 0.0, 1), (255, 0, 0, True)):
            with self.subTest(color=color), self.assertRaises(TypeError):
                cu.interpolate_color_with_alpha(color, self.blue)
        with self.assertRaises(ValueError):
            cu.interpolate_color_with_alpha((255, 0, 0, 255, 255), self.blue)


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
        # The forms of the colors can be mixed
        self.assertEqual(cu.get_mean_color("ff0000", (0, 0, 255), "#00ff00", output=RGBOut.DIRECT), (85, 85, 85))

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
        """Test that no colors, loose R, G, B values instead of colors, and a wrong space raise"""
        for colors, error in (((), ValueError), ((255, 0, 0), TypeError), (("ff0000", 0, 0, 255), TypeError)):
            with self.subTest(colors=colors), self.assertRaises(error):
                cu.get_mean_color(*colors)
        with self.assertRaises(TypeError):
            cu.get_mean_color(*self.black_white, space="lab")

    def test_float_input(self):
        """Test that float input isn't rounded to integers before the mean: 0.25 * 255 = 63.75"""
        result = cu.get_mean_color((0.5, 0.25, 1.0), (0.0, 0.25, 0.0), output=RGBOut.DIRECT)
        self.assertTrue(all_close(result, (63.75, 63.75, 127.5), 1e-9), result)


class TestMixing(unittest.TestCase):
    """Tests for the MixSpace option of interpolate_color and get_gradient"""

    black, white = (0, 0, 0), (255, 255, 255)
    pair = ((0, 0, 255), (255, 255, 0))

    def test_halfway_is_the_mean(self):
        """Test that the color halfway between two colors is their mean, in every space"""
        for space in MixSpace:
            with self.subTest(space=space):
                mean = cu.get_mean_color(*self.pair, space=space, output=RGBOut.NORMALIZED)
                halfway = cu.interpolate_color(*self.pair, factor=0.5, space=space, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(halfway, mean, 1e-12), halfway)
                gradient = cu.get_gradient(*self.pair, steps=1, space=space, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(gradient[1], mean, 1e-12), gradient)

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

    def test_matches_conversions(self):
        """Test LAB and OKLAB against the public conversions, with every matrix source and with imaginary
        colors off: L*a*b* with the CSS D50 white, and the color halfway clipped to the sRGB gamut"""
        conversions = {
            MixSpace.LAB: (lambda color: cu.RGB_to_Lab(color, white=Illuminant.CSS_D50),
                           lambda color: cu.Lab_to_RGB(color, white=Illuminant.CSS_D50, output=RGBOut.NORMALIZED)),
            MixSpace.OKLAB: (cu.RGB_to_Oklab, lambda color: cu.Oklab_to_RGB(color, output=RGBOut.NORMALIZED)),
        }
        for source in MatrixSource:
            block = cu.settings(matrix_source=source, allow_imaginary_colors=False)
            for space, (convert, convert_back) in conversions.items():
                with self.subTest(source=source, space=space), block:
                    expected = convert_back(tuple((i + j) / 2 for i, j in zip(*map(convert, self.pair))))
                    result = cu.interpolate_color(*self.pair, space=space, output=RGBOut.NORMALIZED)
                    self.assertTrue(all_close(result, expected, 1e-12), (result, expected))

    def test_argument_order(self):
        """Test that the factor comes right after the colors in both interpolations, and then the depth"""
        for function in (cu.interpolate_color, cu.interpolate_color_with_alpha):
            with self.subTest(function=function.__name__):
                self.assertEqual(function((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 1)[:6], "000000")
                self.assertEqual(function((1023, 0, 0), (0, 0, 1023), 0.25, 10, output=RGBOut.ROUND)[:3], (767, 0, 256))

    def test_gradients(self):
        """Test that the gradient gives the colors of interpolate_color at equal steps in every space, with the
        inputs as they are"""
        for space in MixSpace:
            with self.subTest(space=space):
                gradient = cu.get_gradient(*self.pair, steps=4, space=space, output=RGBOut.NORMALIZED)
                expected = [cu.interpolate_color(*self.pair, factor=step / 5, space=space, output=RGBOut.NORMALIZED)
                            for step in range(6)]
                self.assertEqual(len(gradient), 6)
                self.assertEqual(gradient[0], (0.0, 0.0, 1.0))
                self.assertEqual(gradient[-1], (1.0, 1.0, 0.0))
                for color, color_expected in zip(gradient, expected):
                    self.assertTrue(all_close(color, color_expected, 1e-9), (color, color_expected))

    def test_gradients_through_colors(self):
        """Test that the gradient goes through every input color, with `steps` colors between each pair that
        are the gradient of that pair alone"""
        colors = ("0000ff", (255, 255, 0), (0.0, 0.5, 0.25), "#ff0000")
        for space in MixSpace:
            with self.subTest(space=space):
                gradient = cu.get_gradient(*colors, steps=3, space=space, output=RGBOut.NORMALIZED)
                self.assertEqual(len(gradient), 3 * 4 + 1)
                for pair in range(3):
                    expected = cu.get_gradient(*colors[pair:pair + 2], steps=3, space=space, output=RGBOut.NORMALIZED)
                    self.assertEqual(gradient[pair * 4:pair * 4 + 5], expected)

    def test_gradients_with_many_steps(self):
        """Test that many steps, which are calculated as arrays, give the same colors and types as a loop, and that
        only many steps in a depth that arrays can hold are"""
        colors = ("0000ff", (1.0, 0.8, 0.0), (0.0, 0.0, 0.0), "#ffffff")
        for space, output, depth in itertools.product(MixSpace, RGBOut, (8, 10, 54)):
            options = {"space": space, "output": output, "depth": depth}
            # Hex strings have 8 bits
            stops = colors if depth == 8 else colors[1:3]
            with self.subTest(**options):
                with mock.patch.object(mixing, "_MIN_ARRAY_STEPS", math.inf):
                    expected = cu.get_gradient(*stops, steps=40, **options)
                result = cu.get_gradient(*stops, steps=40, **options)
                self.assertEqual(list(map(type, result)), list(map(type, expected)))
                if output in (RGBOut.NORMALIZED, RGBOut.DIRECT):
                    # On some processors, the powers of numpy differ from the ones of Python in the last digits
                    self.assertEqual({type(i) for color in result for i in color}, {float})
                    numpy.testing.assert_allclose(result, expected, rtol=1e-11, atol=1e-11)
                else:
                    # repr also shows the types of the values
                    self.assertEqual(repr(result), repr(expected))
        for steps, depth, count in ((23, 8, 23), (24, 8, 1), (24, 53, 1), (24, 54, 24)):
            with (self.subTest(steps=steps, depth=depth),
                  mock.patch.object(mixing, "space_to_sRGB", wraps=mixing.space_to_sRGB) as convert_back):
                self.assertEqual(len(cu.get_gradient(*colors[1:3], steps=steps, depth=depth)), steps + 2)
                self.assertEqual(convert_back.call_count, count)

    def test_exact_halves(self):
        """Test that the gradient keeps exact halves: 26 + (203 - 26) * 3 / 6 = 114.5 rounds up to 115"""
        gradient = cu.get_gradient((0, 26, 0), (0, 203, 0), steps=5, output=RGBOut.ROUND)
        self.assertEqual(gradient[3], (0, 115, 0))

    def test_float_input(self):
        """Test that float input isn't rounded to integers first"""
        result = cu.interpolate_color((0.5, 0.25, 1.0), (0.0, 0.25, 0.0), output=RGBOut.DIRECT)
        self.assertTrue(all_close(result, (63.75, 63.75, 127.5), 1e-9), result)
        # 102.45 / 1023 is 25.537 at 8 bits; rounded to 10 bits first (102) it would give 25.425
        result = cu.convert_bit_depth((102.45 / 1023, 0.0, 1.0), base_depth=10, target_depth=8, output=RGBOut.ROUND)
        self.assertEqual(result, (26, 0, 255))
        # C and L of HCL scale with R, G and B, so DIRECT is 255 times HALF_NORMALIZED
        direct = RGB_to_HCL((0.5, 0.25, 1.0), output=HueOut.DIRECT)
        half = RGB_to_HCL((0.5, 0.25, 1.0), output=HueOut.HALF_NORMALIZED)
        self.assertTrue(all_close(direct, (half[0], half[1] * 255, half[2] * 255), 1e-9), direct)

    def test_errors(self):
        """Test that a space that isn't a MixSpace member raises, and that the gradients need 2 or more colors"""
        with self.assertRaises(TypeError):
            cu.interpolate_color(self.black, self.white, space="lab")
        with self.assertRaises(TypeError):
            cu.get_gradient(self.black, self.white, space="lab")
        # Fewer than 2 colors, and loose R, G, B values instead of colors
        for colors, error in (((), ValueError), ((self.black,), ValueError), ((0, 0, 0, 255, 255, 255), TypeError)):
            with self.subTest(colors=colors), self.assertRaises(error):
                cu.get_gradient(*colors)

    def test_oklab_mixing(self):
        """Test MixSpace.OKLAB: a color is its own mean, and grays mix to grays"""
        self.assertEqual(cu.get_mean_color('7838d5', '7838d5', space=MixSpace.OKLAB), '7838d5')
        for gray in cu.get_gradient('000000', 'ffffff', steps=5, space=MixSpace.OKLAB, output=RGBOut.ROUND):
            with self.subTest(gray=gray):
                self.assertEqual(len(set(gray)), 1)


class TestPolarMixing(unittest.TestCase):
    """Tests for mixing in the polar spaces, LCh(ab) and OkLCh, and for the gamut of the mixes"""

    red, green, blue, gray = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.5, 0.5)
    polar_spaces = (MixSpace.LCHAB, MixSpace.OKLCH)

    @staticmethod
    def to_polar(color, space):
        """Returns the lightness, chroma and hue of a color in a polar space"""
        if space is MixSpace.OKLCH:
            return cu.RGB_to_OkLCh(color)
        return Lab_to_LChab(cu.RGB_to_Lab(color, white=Illuminant.CSS_D50))

    @staticmethod
    def to_rgb(values, space, **options):
        """Returns the normalized RGB color of a lightness, chroma and hue in a polar space"""
        if space is MixSpace.OKLCH:
            return cu.OkLCh_to_RGB(values, **options, output=RGBOut.NORMALIZED)
        return cu.Lab_to_RGB(LChab_to_Lab(values), **options, white=Illuminant.CSS_D50, output=RGBOut.NORMALIZED)

    def test_css_examples(self):
        """Test the mixes that CSS Color 5, 3.3 and 3.4 calculate: teal and olive, peru and palegoldenrod, and white \
            and blue. The sRGB matrix here has the 4-digit IEC values, so the results differ a little."""
        for space, color1, color2, factor, expected in (
                (MixSpace.LCHAB, "008080", "808000", 0.35, (49.4429, 40.4830, 162.5452)),
                (MixSpace.LCHAB, "cd853f", "eee8aa", 0.6, (79.7256, 40.448, 84.771)),
                (MixSpace.LCHAB, "ffffff", "0000ff", 0.5, (64.7841, 65.6008, 301.364)),
                (MixSpace.OKLCH, "ffffff", "0000ff", 0.5, (0.72601, 0.15661, 264.052))):
            with self.subTest(space=space, colors=(color1, color2)):
                result = cu.interpolate_color(
                    color1, color2, factor=factor, space=space, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(self.to_polar(result, space), expected, 0.02), self.to_polar(result, space))
        result = cu.interpolate_color("008080", "808000", factor=0.35, space=MixSpace.LCHAB, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, (0.077377, 0.525730, 0.373213), 1e-3), result)

    def test_fix_hues(self):
        """Test the middles of two hues that CSS Color 4, 13.6 gives for each way, and two equal hues"""
        for method, H1, H2, expected in (
                (HueInterpolation.SHORTER, 30, 90, 60), (HueInterpolation.LONGER, 30, 90, 240),
                (HueInterpolation.INCREASING, 30, 190, 110), (HueInterpolation.INCREASING, 30, 230, 130),
                (HueInterpolation.DECREASING, 30, 190, 290), (HueInterpolation.DECREASING, 30, 230, 310),
                (HueInterpolation.SHORTER, 350, 20, 5), (HueInterpolation.LONGER, 350, 20, 185),
                (HueInterpolation.SHORTER, 20, 350, 5), (HueInterpolation.LONGER, 20, 350, 185),
                (HueInterpolation.INCREASING, 350, 20, 5), (HueInterpolation.DECREASING, 20, 350, 5),
                (HueInterpolation.SHORTER, 40, 40, 40), (HueInterpolation.LONGER, 40, 40, 220),
                (HueInterpolation.INCREASING, 40, 40, 40), (HueInterpolation.DECREASING, 40, 40, 40)):
            with self.subTest(method=method, hues=(H1, H2)):
                self.assertEqual(sum(numeric.fix_hues(H1, H2, method)) / 2 % 360, expected)
                turns = numeric.fix_hues(H1 / 360, H2 / 360, method, full_turn=1)
                self.assertAlmostEqual(sum(turns) / 2 % 1 * 360, expected, places=9)
                result = numeric.fix_hues(numpy.array((H1, 0.0)), numpy.array((H2, 0.0)), method)
                self.assertEqual(float(sum(result)[0]) / 2 % 360, expected)

    def test_shades(self):
        """Test that the float noise in the hues of two shades of one color doesn't send the mix around the color wheel, \
            and that `LONGER` goes around it in the same direction for both orders"""
        ways = (HueInterpolation.SHORTER, HueInterpolation.INCREASING, HueInterpolation.DECREASING)
        for color in itertools.product((0.0, 0.3, 1.0), repeat=3):
            if len(set(color)) == 1:
                continue
            # Less of the same light
            shade = [i * 0.2 for i in cu.transfer_functions.sRGB(color, decode=True)]
            shade = cu.transfer_functions.sRGB(shade)
            for pair in ((color, shade), (shade, color)):
                with self.subTest(pair=pair):
                    mixes = [cu.interpolate_color(*pair, space=MixSpace.OKLCH, hue_method=method, output=RGBOut.NORMALIZED)
                             for method in ways]
                    self.assertTrue(all(all_close(mix, mixes[0], 1e-9) for mix in mixes), mixes)
        for H1, H2 in ((40, 40 + 1e-12), (40 + 1e-12, 40), (1e-13, 360 - 1e-13), (360 - 1e-13, 1e-13)):
            for method, turn in ((HueInterpolation.LONGER, 360), *((method, 0) for method in ways)):
                for hues in ((H1, H2), (numpy.array((H1,)), numpy.array((H2,)))):
                    start, end = numeric.fix_hues(*hues, method)
                    self.assertAlmostEqual(numpy.ravel(end - start)[0], turn, places=9)

    def test_matches_conversions(self):
        """Test the mixes against the public conversions, for every way of the hue and every gamut option"""
        gamuts = ({"gamut": Gamut.CLIP}, {"gamut": Gamut.KEEP},
                  *({"gamut": Gamut.MAP, "mapping": mapping} for mapping in GamutMapping))
        colors = ((17, 170, 17), (34, 51, 255))
        for space, method, options in itertools.product(self.polar_spaces, HueInterpolation, gamuts):
            with self.subTest(space=space, method=method, **options):
                (L1, C1, H1), (L2, C2, H2) = (self.to_polar(color, space) for color in colors)
                H1, H2 = numeric.fix_hues(H1, H2, method)
                mix = L1 * 0.75 + L2 * 0.25, C1 * 0.75 + C2 * 0.25, (H1 * 0.75 + H2 * 0.25) % 360
                result = cu.interpolate_color(
                    *colors, factor=0.25, space=space, hue_method=method, **options, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(result, self.to_rgb(mix, space, **options), 1e-9), result)
                for steps in (3, 31):
                    gradient = cu.get_gradient(
                        *colors, steps=steps, space=space, hue_method=method, **options, output=RGBOut.NORMALIZED)
                    self.assertTrue(all_close(gradient[(steps + 1) // 4], result, 1e-9), gradient)

    def test_grays(self):
        """Test that a gray takes the hue of the other color, and that grays mix to grays"""
        for space in self.polar_spaces:
            for other in (self.red, self.green, self.blue):
                hue = self.to_polar(other, space)[2]
                for pair in ((self.gray, other), (other, self.gray)):
                    with self.subTest(space=space, pair=pair):
                        mix = cu.interpolate_color(*pair, space=space, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
                        self.assertAlmostEqual(self.to_polar(mix, space)[2], hue, places=6)
                        mean = cu.get_mean_color(*pair, space=space, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
                        self.assertTrue(all_close(mean, mix, 1e-9), mean)
            for color in cu.get_gradient("000000", "ffffff", steps=5, space=space, output=RGBOut.ROUND):
                self.assertEqual(len(set(color)), 1)
            self.assertEqual(cu.get_mean_color("000000", "808080", "ffffff", space=space, output=RGBOut.ROUND),
                             cu.get_mean_color("000000", "808080", "ffffff", space=MixSpace.LAB if space is MixSpace.LCHAB
                                               else MixSpace.OKLAB, output=RGBOut.ROUND))

    def test_mean_hue(self):
        """Test that the mean has the average lightness and chroma and the circular mean of the hues, in any order, \
            across the hue 0 and with a gray, whose hue doesn't count"""
        for space in self.polar_spaces:
            scale = 1 if space is MixSpace.OKLCH else 100
            values = [(L * scale, C * scale, H) for L, C, H in ((0.5, 0.05, 340), (0.6, 0.03, 10), (0.7, 0.04, 40))]
            colors = [self.to_rgb(color, space) for color in values]
            for order in itertools.permutations(colors):
                with self.subTest(space=space, order=order):
                    result = self.to_polar(cu.get_mean_color(*order, space=space, output=RGBOut.NORMALIZED), space)
                    self.assertTrue(all_close(result, (0.6 * scale, 0.04 * scale, 10), 1e-6), result)
            result = self.to_polar(cu.get_mean_color(*colors, self.gray, space=space, output=RGBOut.NORMALIZED), space)
            self.assertTrue(all_close(result[1:], (0.03 * scale, 10), 1e-6), result)

    def test_gamut(self):
        """Test what a mix outside the sRGB gamut gets: clipped values, the exact ones, or an error in a code"""
        for space in (*self.polar_spaces, MixSpace.OKLAB):
            pair = {"color1": (17, 170, 17), "color2": (34, 51, 255), "space": space}
            exact = cu.interpolate_color(**pair, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
            with self.subTest(space=space):
                self.assertLess(min(exact), 0)
                clipped = cu.interpolate_color(**pair, output=RGBOut.NORMALIZED)
                self.assertTrue(all_close(clipped, [min(max(i, 0), 1) for i in exact], 1e-9), clipped)
                for output in (RGBOut.HEX, RGBOut.HEXP, RGBOut.ROUND):
                    with self.assertRaises(ValueError):
                        cu.interpolate_color(**pair, gamut=Gamut.KEEP, output=output)
                    with self.assertRaises(ValueError):
                        cu.get_gradient(pair["color1"], pair["color2"], space=space, gamut=Gamut.KEEP, output=output)
                    with self.assertRaises(ValueError):
                        cu.get_mean_color(pair["color1"], pair["color2"], space=space, gamut=Gamut.KEEP, output=output)

    def test_errors(self):
        """Test that the options have to be members of their enums, also in the spaces that don't need them"""
        for space, (name, value) in itertools.product(
                (MixSpace.SRGB, MixSpace.OKLCH), (("hue_method", "longer"), ("gamut", "map"), ("mapping", "ray trace"))):
            functions = (cu.interpolate_color, cu.get_gradient, *((cu.get_mean_color,) if name != "hue_method" else ()))
            for function in functions:
                with self.subTest(function=function.__name__, space=space, option=name), \
                        self.assertRaisesRegex(TypeError, name):
                    function(self.red, self.blue, space=space, **{name: value})
