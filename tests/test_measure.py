"""Tests for the `measure` module"""
import unittest

from color_utilities import BrightnessMethod, get_color_brightness

from .constants import BRIGHTNESS_VALUES, COLORS, LOG_LEVEL


def logg(*args, level=0):
    """Logging based on level of priority"""
    if level <= LOG_LEVEL:
        print(*args)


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
