"""Tests for the `settings` module"""
# pylint: disable=invalid-name
import math
import threading
import unittest

import numpy

import color_utilities as cu
from color_utilities import (Adaptation, ColorSpace, Gamut, HSI_to_RGB, Illuminant, MatrixSource, Observer,
                             Oklab_to_RGB, RGBOut, ScaleOut, settings)
from color_utilities._kernels.gamut import get_RGB_gamut
from color_utilities.colorimetry import (get_max_chroma, get_working_space_matrix, is_in_gamut, Lab_to_XYZ,
                                         Luv_to_XYZ, map_into_gamut, Oklab_to_XYZ, RGB_to_RGB, RGB_to_XYZ,
                                         XYZ_to_Lab, XYZ_to_Luv, XYZ_to_Oklab, XYZ_to_RGB, XYZ_to_Yxy,
                                         Yxy_to_XYZ)
from color_utilities.data.color_spaces import COLOR_SPACES
from color_utilities.data.illuminants import ILLUMINANTS
from color_utilities.research_models import IHLS_to_RGB
from color_utilities.settings import Settings, SettingsBlock

from .helpers import all_close


class TestSettings(unittest.TestCase):
    """Tests for the library-wide settings: the with blocks, the matrix sources and imaginary colors"""

    def test_defaults(self):
        """Test the default values and that the object is the one the package exports"""
        self.assertIs(settings.matrix_source, MatrixSource.CALCULATED_XY_WHITE)
        self.assertIs(settings.allow_imaginary_colors, True)
        self.assertIs(settings.allow_nan, False)
        self.assertEqual(settings.threads, 1)
        self.assertIs(cu.settings, settings)
        self.assertIn("settings", cu.__all__)
        self.assertIn("MatrixSource", cu.__all__)

    def test_blocks(self):
        """Test that a with block sets values only inside it, nests, and restores them after an error"""
        with settings(matrix_source=MatrixSource.PUBLISHED):
            self.assertIs(settings.matrix_source, MatrixSource.PUBLISHED)
            with settings(allow_imaginary_colors=False):
                self.assertIs(settings.matrix_source, MatrixSource.PUBLISHED)
                self.assertIs(settings.allow_imaginary_colors, False)
            self.assertIs(settings.allow_imaginary_colors, True)
        self.assertIs(settings.matrix_source, MatrixSource.CALCULATED_XY_WHITE)
        with self.assertRaises(ZeroDivisionError), settings(allow_imaginary_colors=False):
            _ = 1 / 0
        self.assertIs(settings.allow_imaginary_colors, True)

    def test_same_block_twice(self):
        """Test a block kept in a variable: inside itself, in a row, after an error and in two threads at once"""
        block = settings(allow_imaginary_colors=False)
        for _ in range(2):
            with block, settings(matrix_source=MatrixSource.PUBLISHED):
                with block:
                    self.assertIs(settings.allow_imaginary_colors, False)
                self.assertIs(settings.allow_imaginary_colors, False)
                self.assertIs(settings.matrix_source, MatrixSource.PUBLISHED)
            self.assertIs(settings.allow_imaginary_colors, True)
        with self.assertRaises(ZeroDivisionError), block, block:
            _ = 1 / 0
        self.assertIs(settings.allow_imaginary_colors, True)

        # Both threads are inside the block before one of them leaves it
        seen, inside = [], threading.Barrier(2, timeout=10)

        def use_block():
            with block:
                inside.wait()
                seen.append(settings.allow_imaginary_colors)
                inside.wait()
            seen.append(settings.allow_imaginary_colors)

        threads = [threading.Thread(target=use_block) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(seen), [False, False, True, True])

    def test_program_value(self):
        """Test that a value set with = holds in every thread, while a block's value stays in its thread"""
        seen = {}

        def read_in_thread(name):
            thread = threading.Thread(target=lambda: seen.update({name: settings.matrix_source}))
            thread.start()
            thread.join()

        try:
            settings.matrix_source = MatrixSource.CALCULATED_TABLE_WHITE
            read_in_thread("program")
        finally:
            settings.matrix_source = MatrixSource.CALCULATED_XY_WHITE
        with settings(matrix_source=MatrixSource.PUBLISHED):
            read_in_thread("block")
        self.assertIs(seen["program"], MatrixSource.CALCULATED_TABLE_WHITE)
        self.assertIs(seen["block"], MatrixSource.CALCULATED_XY_WHITE)

    def test_errors(self):
        """Test that unknown settings, values of the wrong type and a second Settings object raise a TypeError,
        also for a block created directly"""
        for call in (lambda: settings(matrix_sorce=MatrixSource.PUBLISHED),
                     lambda: settings(matrix_source="PUBLISHED"),
                     lambda: settings(allow_imaginary_colors=1),
                     lambda: settings(allow_nan=1),
                     lambda: settings(threads=2.0),
                     lambda: settings(threads=True),
                     lambda: setattr(settings, "matrix_source", 0),
                     lambda: setattr(settings, "allow_imaginary", False),
                     lambda: SettingsBlock({"matrix_source": "nonsense"}),
                     lambda: SettingsBlock({"typo": True}),
                     Settings):
            with self.subTest(call=call), self.assertRaises(TypeError):
                call()
        with self.assertRaises(ValueError):
            settings(threads=0)
        self.assertIs(settings.matrix_source, MatrixSource.CALCULATED_XY_WHITE)
        with SettingsBlock({"matrix_source": MatrixSource.PUBLISHED}):
            self.assertIs(settings.matrix_source, MatrixSource.PUBLISHED)
        self.assertIs(settings.matrix_source, MatrixSource.CALCULATED_XY_WHITE)

    def test_table_white(self):
        """Test that with the table white, RGB white is exactly the table's D65 and L*a*b* (100, 0, 0), while
        the xy white gives b* -0.014"""
        d65 = ILLUMINANTS[Observer.DEG_2][Illuminant.D65]
        with settings(matrix_source=MatrixSource.CALCULATED_TABLE_WHITE):
            self.assertTrue(all_close(RGB_to_XYZ(1.0, 1.0, 1.0, output=ScaleOut.NORMALIZED), d65, 1e-15))
            self.assertTrue(all_close(XYZ_to_Lab(RGB_to_XYZ(1.0, 1.0, 1.0)), (100, 0, 0), 1e-12))
            self.assertEqual(XYZ_to_RGB(RGB_to_XYZ("7838d5")), (120, 56, 213))
        self.assertTrue(math.isclose(XYZ_to_Lab(RGB_to_XYZ(1.0, 1.0, 1.0))[2], -0.014135, abs_tol=1e-6))

    def test_published(self):
        """Test that PUBLISHED uses both printed matrices, undoes the adaptation with the printed `to_RGB`, and
        falls back to the xy white for the color spaces without one"""
        printed = COLOR_SPACES[ColorSpace.SRGB].published_matrices
        with settings(matrix_source=MatrixSource.PUBLISHED):
            self.assertEqual(get_working_space_matrix(ColorSpace.SRGB), printed.to_XYZ)
            self.assertEqual(get_working_space_matrix(ColorSpace.SRGB, to_xyz=False), printed.to_RGB)
            to_xyz = numpy.array(get_working_space_matrix(ColorSpace.SRGB, white=Illuminant.D50))
            to_rgb = numpy.array(get_working_space_matrix(ColorSpace.SRGB, white=Illuminant.D50, to_xyz=False))
            expected = numpy.array(printed.to_RGB) @ numpy.array(printed.to_XYZ)
            self.assertLess(numpy.abs(to_rgb @ to_xyz - expected).max(), 1e-12)
            bruce = get_working_space_matrix(ColorSpace.BRUCE_RGB)
        self.assertEqual(bruce, get_working_space_matrix(ColorSpace.BRUCE_RGB))
        # The printed matrices are rounded, so they differ from the calculated ones
        self.assertNotEqual(get_working_space_matrix(ColorSpace.SRGB), printed.to_XYZ)

    def test_gamut_follows_the_matrix(self):
        """Test that the gamut mapping builds its gamut from the matrices of the setting in effect"""
        gamuts = [get_RGB_gamut(ColorSpace.SRGB, Adaptation.BRADFORD, (), source) for source in MatrixSource]
        for source, gamut in zip(MatrixSource, gamuts):
            with self.subTest(source=source), settings(matrix_source=source):
                self.assertEqual(gamut.to_xyz, get_working_space_matrix(
                    ColorSpace.SRGB, Illuminant.CSS_D65, Observer.DEG_2, Adaptation.BRADFORD))
                # Built once for each source
                self.assertIs(get_RGB_gamut(ColorSpace.SRGB, Adaptation.BRADFORD, (), source), gamut)
        # The public functions pass the setting on
        calls = (lambda: get_max_chroma(0.5, 30), lambda: map_into_gamut(1.2, 0.5, -0.1, output=RGBOut.NORMALIZED),
                 lambda: XYZ_to_RGB(60, 40, 5, gamut=Gamut.MAP, output=RGBOut.NORMALIZED),
                 lambda: Oklab_to_RGB(0.6, 0.3, 0.1, gamut=Gamut.MAP, output=RGBOut.NORMALIZED),
                 lambda: RGB_to_RGB(0.0, 1.0, 0.0, source=ColorSpace.DISPLAY_P3, target=ColorSpace.SRGB,
                                    gamut=Gamut.MAP, output=RGBOut.NORMALIZED),
                 lambda: HSI_to_RGB(0.6, 0.8, 0.6, gamut=Gamut.MAP, output=RGBOut.NORMALIZED),
                 lambda: IHLS_to_RGB(0.3, 0.4, 0.9, gamut=Gamut.MAP, output=RGBOut.NORMALIZED))
        for index, call in enumerate(calls):
            with self.subTest(call=index):
                default = call()
                with settings(matrix_source=MatrixSource.CALCULATED_TABLE_WHITE):
                    self.assertNotEqual(call(), default)
                self.assertEqual(call(), default)

    def test_imaginary_colors(self):
        """Test that ACES2065-1 blue, an imaginary color, goes to L*a*b*, L*u*v*, Oklab and Yxy and back, and
        that turning imaginary colors off refuses those values"""
        XYZ = RGB_to_XYZ((0.0, 0.0, 1.0), color_space=ColorSpace.ACES2065_1)
        self.assertLess(XYZ[1], 0)
        for forward, back in ((XYZ_to_Lab, Lab_to_XYZ), (XYZ_to_Luv, Luv_to_XYZ), (XYZ_to_Oklab, Oklab_to_XYZ),
                              (XYZ_to_Yxy, Yxy_to_XYZ)):
            with self.subTest(space=forward.__name__):
                values = forward(XYZ)
                self.assertLess(values[0], 0)
                self.assertTrue(all_close(back(values), XYZ, 1e-9), back(values))
        with settings(allow_imaginary_colors=False):
            for call in (lambda: XYZ_to_Lab(XYZ), lambda: XYZ_to_Oklab(XYZ), lambda: Yxy_to_XYZ(-1, 0.3, 0.3),
                         lambda: Yxy_to_XYZ(10, -0.1, 0.3), lambda: Yxy_to_XYZ(10, 0.6, 0.6),
                         lambda: is_in_gamut(XYZ)):
                with self.subTest(call=call), self.assertRaises(ValueError):
                    call()
            # Results aren't checked: the RGB color still gives its XYZ
            self.assertEqual(RGB_to_XYZ((0.0, 0.0, 1.0), color_space=ColorSpace.ACES2065_1), XYZ)
