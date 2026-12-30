"""Tests for the `colorimetry.gamut` module and the `Gamut` options of the conversions"""
# pylint: disable=invalid-name
import unittest
from functools import partial

from color_utilities import (Adaptation, Color, ColorModel, ColorSpace, convert, Gamut, GamutMapping, get_DeltaE_OK,
                             HSI_to_RGB, HSP_to_RGB, Illuminant, Lab_to_RGB, MatrixSource, Oklab_to_RGB, OkLCh_to_RGB,
                             RGB_to_Oklab, RGB_to_OkLCh, RGBOut, ScaleOut)
from color_utilities._kernels.gamut import map_gamut
from color_utilities.colorimetry import (get_max_chroma, is_in_gamut, map_into_gamut, Oklab_to_XYZ,
                                         OkLCh_to_Oklab, RGB_to_RGB, RGB_to_XYZ, XYZ_to_RGB,
                                         Yxy_to_RGB)
from color_utilities.research_models import HCL_to_RGB, IHLS_to_RGB
from color_utilities.video import YCbCr_to_RGB

from .helpers import all_close


class TestGamut(unittest.TestCase):
    """Tests for the Gamut options of HSI_to_RGB, IHLS_to_RGB and the XYZ to RGB functions"""

    def test_hue_models_and_ycbcr(self):
        """Test that every color model that can leave the RGB range has the three gamut options, that they give the \
            values of `convert`, and that clipping stays the default"""
        models = ((HSI_to_RGB, Color.from_HSI, ColorModel.HSI, (0.6, 1.0, 0.9)),
                  (HSP_to_RGB, Color.from_HSP, ColorModel.HSP, (0.6, 1.0, 0.9)),
                  (IHLS_to_RGB, Color.from_IHLS, ColorModel.IHLS, (0.6, 0.9, 1.0)),
                  (partial(HCL_to_RGB, big_float=False), Color.from_HCL, ColorModel.HCL, (0.6, 0.6, 0.6)),
                  (YCbCr_to_RGB, Color.from_YCbCr, ColorModel.YCBCR, (0.9, 0.5, 0.2)))
        for function, make_color, model, values in models:
            results = {gamut: function(values, gamut=gamut, output=RGBOut.NORMALIZED) for gamut in Gamut}
            with self.subTest(model=model.name):
                self.assertFalse(all(0 <= i <= 1 for i in results[Gamut.KEEP]), results)
                self.assertEqual(results[Gamut.CLIP], tuple(min(max(i, 0.0), 1.0) for i in results[Gamut.KEEP]))
                self.assertEqual(function(values, output=RGBOut.NORMALIZED), results[Gamut.CLIP])
                self.assertTrue(all(0 <= i <= 1 for i in results[Gamut.MAP]))
                self.assertNotEqual(results[Gamut.MAP], results[Gamut.CLIP])
                for gamut, expected in results.items():
                    result = convert(values, source=model, target=ColorSpace.SRGB, big_float=False, gamut=gamut,
                                     output=RGBOut.NORMALIZED)
                    self.assertTrue(all_close(result, expected, 1e-12), (gamut, result, expected))
                    if model is not ColorModel.HCL:     # from_HCL reads floats on the 0-255 scale
                        self.assertEqual(make_color(values, gamut=gamut).values, expected)
                with self.assertRaises(ValueError):
                    function(values, gamut=Gamut.KEEP)
                for wrong in ({"gamut": "clip"}, {"mapping": "binary"}):
                    with self.assertRaises(TypeError):
                        function(values, **wrong)
        # A blue brighter than (0, 0, 255): clipping loses the brightness, and the mapping keeps it in a pale blue
        clipped, mapped = HSP_to_RGB(240, 100, 90), HSP_to_RGB(240, 100, 90, gamut=Gamut.MAP)
        self.assertEqual(clipped, (0, 0, 255))
        self.assertGreater(min(mapped), 0)

    def test_hsi(self):
        """Test HSI (0, 1.0, 0.9), which needs R = 2.7"""
        self.assertEqual(HSI_to_RGB(0.0, 1.0, 0.9), (255, 0, 0))
        result = HSI_to_RGB(0.0, 1.0, 0.9, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, (2.7, 0.0, 0.0), 1e-12), result)
        for output in (RGBOut.ROUND, RGBOut.HEX, RGBOut.HEXP):
            with self.subTest(output=output), self.assertRaises(ValueError):
                HSI_to_RGB(0.0, 1.0, 0.9, gamut=Gamut.KEEP, output=output)
        # Colors inside the RGB range are the same with both
        self.assertEqual(HSI_to_RGB(0.5, 0.5, 0.5, gamut=Gamut.KEEP), HSI_to_RGB(0.5, 0.5, 0.5))
        with self.assertRaises(TypeError):
            HSI_to_RGB(0.0, 1.0, 0.9, gamut="keep")

    def test_ihls(self):
        """Test an IHLS color outside the RGB range"""
        result = IHLS_to_RGB(0.0, 0.9, 1.0, gamut=Gamut.KEEP, output=RGBOut.NORMALIZED)
        self.assertGreater(max(result), 1.0)
        self.assertEqual(IHLS_to_RGB(0.0, 0.9, 1.0, output=RGBOut.NORMALIZED),
                         tuple(min(max(i, 0.0), 1.0) for i in result))

    def test_xyz(self):
        """Test Rec. 2020 green, which is outside sRGB, in the XYZ to RGB functions"""
        normalized = {"big_float": False, "output": RGBOut.NORMALIZED}
        green = RGB_to_XYZ(0.0, 1.0, 0.0, color_space=ColorSpace.REC_2020, output=ScaleOut.NORMALIZED)
        self.assertEqual(XYZ_to_RGB(green, **normalized), (0.0, 1.0, 0.0))
        kept = XYZ_to_RGB(green, gamut=Gamut.KEEP, **normalized)
        self.assertTrue(kept[0] < 0 and kept[1] > 1 and kept[2] < 0, kept)
        # The kept values go back to the same Rec. 2020 green
        back = XYZ_to_RGB(RGB_to_XYZ(kept, output=ScaleOut.NORMALIZED), color_space=ColorSpace.REC_2020,
                          gamut=Gamut.KEEP, **normalized)
        self.assertTrue(all_close(back, (0.0, 1.0, 0.0), 1e-12), back)
        for output in (RGBOut.ROUND, RGBOut.HEX, RGBOut.HEXP):
            with self.subTest(output=output), self.assertRaises(ValueError):
                XYZ_to_RGB(green, big_float=False, gamut=Gamut.KEEP, output=output)
        with self.assertRaises(TypeError):
            XYZ_to_RGB(green, big_float=False, gamut="keep")

    def test_rounding_keep(self):
        """Test that KEEP raises for a rounded output only if a value rounds to a code outside the range"""
        # The D65 white is G = 1.0000097 in sRGB: 255.0025 at 8 bits, 65535.63 at 16 bits
        white = (95.047, 100.0, 108.883)
        self.assertEqual(XYZ_to_RGB(white, gamut=Gamut.KEEP), (255, 255, 255))
        self.assertEqual(XYZ_to_RGB(white, gamut=Gamut.KEEP, output=RGBOut.HEX), "ffffff")
        with self.assertRaises(ValueError):
            XYZ_to_RGB(white, depth=16, gamut=Gamut.KEEP)

    def test_scene_referred(self):
        """Test that CLIP keeps the linear values above 1 of a log space, which encode inside 0-1"""
        arguments = {"color_space": ColorSpace.ARRI_WIDE_GAMUT_3, "options": {"EI": 1600}}
        XYZ = RGB_to_XYZ(0.4, 0.5, 0.6, output=ScaleOut.NORMALIZED, **arguments)
        result = XYZ_to_RGB(XYZ, big_float=False, output=RGBOut.NORMALIZED, **arguments)
        self.assertTrue(all_close(result, (0.4, 0.5, 0.6), 1e-12), result)

    def test_adobe_rgb(self):
        """Test that KEEP makes Adobe RGB -> sRGB -> Adobe RGB exact, while CLIP loses Adobe RGB green's
        negative R and B in sRGB (-0.398 and -0.043 linear)"""
        to_srgb = {"source": ColorSpace.ADOBE_RGB, "target": ColorSpace.SRGB, "output": RGBOut.NORMALIZED}
        to_adobe = {"source": ColorSpace.SRGB, "target": ColorSpace.ADOBE_RGB, "output": RGBOut.NORMALIZED}
        in_srgb = RGB_to_RGB(0.0, 1.0, 0.0, gamut=Gamut.KEEP, **to_srgb)
        self.assertLess(max(in_srgb[0], in_srgb[2]), 0)
        result = RGB_to_RGB(in_srgb, gamut=Gamut.KEEP, **to_adobe)
        # Adobe RGB's pure power curve encodes a float error of 1e-16 at 0 as about 1e-7
        self.assertTrue(all_close(result, (0.0, 1.0, 0.0), 1e-6), result)
        clipped = RGB_to_RGB(RGB_to_RGB(0.0, 1.0, 0.0, **to_srgb), **to_adobe)
        self.assertFalse(all_close(clipped, (0.0, 1.0, 0.0), 1e-4), clipped)

    def test_lab_and_yxy(self):
        """Test the gamut argument of Lab_to_RGB and Yxy_to_RGB"""
        normalized = RGBOut.NORMALIZED
        kept = Lab_to_RGB(50, 90, 0, gamut=Gamut.KEEP, output=normalized)
        self.assertLess(min(kept), 0)
        self.assertEqual(Lab_to_RGB(50, 90, 0, output=normalized), tuple(max(i, 0.0) for i in kept))
        kept = Yxy_to_RGB(0.2, 0.17, 0.7, big_float=False, gamut=Gamut.KEEP, output=normalized)
        self.assertLess(min(kept), 0)

    def test_map_color_js(self):
        """Test MAP against Color.js 0.7.1's toGamut with the "css" method (CSS Color 4, 14.2.2), to sRGB and
        Display P3. The colors are Display P3 and Rec. 2020 primaries and OkLCh colors."""
        css_d65 = Illuminant.CSS_D65
        options = {"big_float": False, "white": css_d65, "gamut": Gamut.MAP, "output": RGBOut.NORMALIZED}
        for space, color, in_srgb, in_p3 in (
                (ColorSpace.DISPLAY_P3, (0.0, 1.0, 0.0), (0.0, 0.9857637107710325, 0.1597424439734371), None),
                (ColorSpace.DISPLAY_P3, (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), None),
                (ColorSpace.REC_2020, (0.0, 1.0, 0.0), (0.0, 0.9473440908897225, 0.44628054350229934),
                 (0.0, 0.9740718107126568, 0.3744480224385998)),
                (ColorSpace.REC_2020, (1.0, 0.0, 1.0), (1.0, 0.33719950539850413, 0.9070299145450834),
                 (1.0, 0.1971251195806204, 0.9435567218434088)),
                ("oklch", (0.9, 0.3, 260), (0.7665252943794596, 0.8767424821461589, 1.0),
                 (0.7816394082408229, 0.8732903485614475, 1.0)),
                ("oklch", (0.2, 0.25, 300), (0.1319889959654002, 0.0, 0.27332753469520815),
                 (0.11600138189484419, 0.0, 0.266860567205872)),
                ("oklch", (0.97, 0.2, 100), (1.0, 0.97002650262781, 0.44777975184150526),
                 (1.0, 0.9728906808129062, 0.4944115538739097)),
                ("oklch", (0.8, 0.15, 180), (0.0, 0.864120378540414, 0.758197679044292),
                 (0.3722703573672423, 0.8509916579939606, 0.7606098186189265))):
            if space == "oklch":
                XYZ = Oklab_to_XYZ(OkLCh_to_Oklab(color), xyz_white=css_d65, output=ScaleOut.NORMALIZED)
            else:
                XYZ = RGB_to_XYZ(color, color_space=space, white=css_d65, output=ScaleOut.NORMALIZED)
            with self.subTest(space=space, color=color):
                result = XYZ_to_RGB(XYZ, color_space=ColorSpace.SRGB, **options)
                self.assertTrue(all_close(result, in_srgb, 1e-12), result)
                if in_p3 is not None:
                    result = XYZ_to_RGB(XYZ, color_space=ColorSpace.DISPLAY_P3, **options)
                    self.assertTrue(all_close(result, in_p3, 1e-12), result)

    def test_map_outside_the_locus(self):
        """Test MAP for colors whose XYZ is negative, against Color.js: Display P3 red (Z = -3e-17) and
        OkLCh (0.7, 0.4, 30) (Z = -0.058)"""
        normalized = RGBOut.NORMALIZED
        XYZ = RGB_to_XYZ(1.0, 0.0, 0.0, color_space=ColorSpace.DISPLAY_P3, white=Illuminant.CSS_D65,
                         output=ScaleOut.NORMALIZED)
        result = XYZ_to_RGB(XYZ, big_float=False, white=Illuminant.CSS_D65, gamut=Gamut.MAP, output=normalized)
        self.assertTrue(all_close(result, (1.0, 0.04456951620418833, 0.04593161114017428), 1e-12), result)
        result = Oklab_to_RGB(OkLCh_to_Oklab(0.7, 0.4, 30), gamut=Gamut.MAP, output=normalized)
        self.assertTrue(all_close(result, (1.0, 0.345135078748321, 0.26457511225176483), 1e-12), result)

    def test_map_inside_white_and_black(self):
        """Test that MAP doesn't change colors inside the gamut, and gives white above the white's lightness
        and black at Oklab lightness 0 or less"""
        options = {"big_float": False, "output": RGBOut.NORMALIZED}
        for color in ((0.2, 0.5, 0.7), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)):
            with self.subTest(color=color):
                XYZ = RGB_to_XYZ(color, output=ScaleOut.NORMALIZED)
                # KEEP leaves the float noise below 0, which differs between processors, and MAP clips it
                mapped, kept = (XYZ_to_RGB(XYZ, gamut=gamut, **options) for gamut in (Gamut.MAP, Gamut.KEEP))
                self.assertTrue(all_close(mapped, kept, 1e-12), (mapped, kept))
        # sRGB white comes back from XYZ with float noise, up to 4e-16 above 1: it counts as inside, as with
        # CLIP. DCI-P3-P yellow is lighter in Oklab than its white, and stays yellow.
        white = RGB_to_XYZ(1.0, 1.0, 1.0, output=ScaleOut.NORMALIZED)
        self.assertEqual(XYZ_to_RGB(white, gamut=Gamut.MAP, **options), XYZ_to_RGB(white, **options))
        p3_p = {"color_space": ColorSpace.DCI_P3_P, "white": Illuminant.CSS_D65}
        yellow = RGB_to_XYZ(1.0, 1.0, 0.0, output=ScaleOut.NORMALIZED, **p3_p)
        self.assertEqual(XYZ_to_RGB(yellow, gamut=Gamut.MAP, output=RGBOut.ROUND, big_float=False, **p3_p),
                         (255, 255, 0))
        # The D65 white of the table is G = 1.0000097 in sRGB, outside: it gives the white
        self.assertEqual(XYZ_to_RGB(95.047, 100.0, 108.883, gamut=Gamut.MAP, output=RGBOut.NORMALIZED),
                         (1.0, 1.0, 1.0))
        for mapping in GamutMapping:
            with self.subTest(mapping=mapping):
                arguments = (ColorSpace.SRGB, Adaptation.BRADFORD, mapping, MatrixSource.CALCULATED_XY_WHITE)
                self.assertEqual(map_gamut((2.0, 1.5, 1.5), *arguments), (1.0, 1.0, 1.0))
                self.assertEqual(map_gamut((-0.1, -0.1, -0.1), *arguments), (0.0, 0.0, 0.0))

    def test_map_hsi_and_ihls(self):
        """Test MAP in HSI_to_RGB and IHLS_to_RGB, which take their R, G, B as sRGB, against Color.js. Colors
        inside the RGB range are the same as with CLIP."""
        normalized = RGBOut.NORMALIZED
        for hsi, expected in (((0.0, 1.0, 0.5), (1.0, 0.7171440955906974, 0.664665925394912)),
                              ((0.6, 0.8, 0.6), (0.24154138058745056, 0.5524102224840541, 1.0))):
            with self.subTest(hsi=hsi):
                result = HSI_to_RGB(hsi, gamut=Gamut.MAP, output=normalized)
                self.assertTrue(all_close(result, expected, 1e-12), result)
        result = IHLS_to_RGB(0.3, 0.4, 0.9, gamut=Gamut.MAP, output=normalized)
        self.assertTrue(all_close(result, (0.21593258834933615, 0.5935046772239663, 0.0), 1e-12), result)
        self.assertEqual(HSI_to_RGB(0.5, 0.5, 0.5, gamut=Gamut.MAP, output=normalized),
                         HSI_to_RGB(0.5, 0.5, 0.5, output=normalized))
        # Lighter than white, the brightest HSI red gives white
        self.assertEqual(HSI_to_RGB(0.0, 1.0, 0.9, gamut=Gamut.MAP), (255, 255, 255))
        self.assertEqual(IHLS_to_RGB(0.3, 0.4, 0.9, gamut=Gamut.MAP, output=RGBOut.HEX), "379700")

    def test_map_scene_referred(self):
        """Test MAP in a log space: linear values above 1 that encode inside 0-1 are inside its gamut"""
        arguments = {"color_space": ColorSpace.ARRI_WIDE_GAMUT_3, "options": {"EI": 800}}
        XYZ = RGB_to_XYZ(0.4, 0.5, 0.6, output=ScaleOut.NORMALIZED, **arguments)
        result = XYZ_to_RGB(XYZ, big_float=False, gamut=Gamut.MAP, output=RGBOut.NORMALIZED, **arguments)
        self.assertTrue(all_close(result, (0.4, 0.5, 0.6), 1e-12), result)
        # A bright color outside the gamut keeps its lightness instead of becoming white
        for mapping in (GamutMapping.BINARY_SEARCH, GamutMapping.RAY_TRACE):
            with self.subTest(mapping=mapping):
                result = map_gamut((4.0, -0.3, 4.0), ColorSpace.ARRI_WIDE_GAMUT_3, Adaptation.BRADFORD, mapping,
                                   MatrixSource.CALCULATED_XY_WHITE, EI=800)
                self.assertTrue(all(0 <= i <= 1 for i in result) and result != (1.0, 1.0, 1.0), result)

    def test_map_ray_trace_color_js(self):
        """Test GamutMapping.RAY_TRACE against Color.js 0.7.1's toGamut with the "raytrace" method (CSS Color 4,
        14.2.6), for OkLCh colors to sRGB and Display P3"""
        options = {"gamut": Gamut.MAP, "mapping": GamutMapping.RAY_TRACE, "output": RGBOut.NORMALIZED}
        for oklch, in_srgb, in_p3 in (
                ((0.7, 0.4, 30), (0.9999999999999997, 0.3962424693560374, 0.31821473116208315),
                 (0.9999999999999994, 0.34975571215655454, 0.258413047061154)),
                ((0.5, 0.3, 264), (0.01085516665679075, 0.24693882007911389, 0.9999999999999999),
                 (0.06983979694992934, 0.20764433989274284, 0.9999999999999997)),
                ((0.3, 0.25, 150), (-4.258399188827866e-16, 0.2221823944687869, 0.08339846534133413),
                 (-6.219504078419646e-16, 0.23047798199755254, 0.0567782990769456)),
                ((0.45, 0.35, 280), (0.29561558569431917, 3.0032920594891265e-15, 0.8955852637936332),
                 (0.2683336014683445, 1.3447576385772208e-16, 0.8672287892917223)),
                ((0.2, 0.2, 20), (0.19509346397892885, -1.7684963736497307e-17, 0.023319168174449553),
                 (0.18519564274277303, 6.7412980579717454e-18, 0.021102541151283502)),
                ((0.65, 0.3, 140), (0.20311680612030797, 0.6715601453131461, 2.4205637494389974e-15),
                 (0.2982329456862383, 0.6758579132532673, 1.5240586570541835e-15))):
            with self.subTest(oklch=oklch):
                result = OkLCh_to_RGB(oklch, color_space=ColorSpace.SRGB, **options)
                self.assertTrue(all_close(result, in_srgb, 1e-12), result)
                result = OkLCh_to_RGB(oklch, color_space=ColorSpace.DISPLAY_P3, **options)
                self.assertTrue(all_close(result, in_p3, 1e-12), result)

    def test_map_edge_seeker(self):
        """Test GamutMapping.EDGE_SEEKER: the table's cusps are the primaries and secondaries, so a color of their
        lightness and hue with more chroma gives them back. Other colors come close to RAY_TRACE's results."""
        options = {"gamut": Gamut.MAP, "mapping": GamutMapping.EDGE_SEEKER, "output": RGBOut.NORMALIZED}
        for space in (ColorSpace.SRGB, ColorSpace.DISPLAY_P3, ColorSpace.REC_2020):
            for color in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
                          (1.0, 1.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 1.0)):
                with self.subTest(space=space, color=color):
                    L, C, H = RGB_to_OkLCh(color, color_space=space)
                    result = OkLCh_to_RGB(L, 1.5 * C, H, color_space=space, **options)
                    # sRGB blue is at a hue fold of the table: it comes back to about 1e-9, and how
                    # close depends on the numpy build, whose pinv results differ in the last digit
                    self.assertTrue(all_close(result, color, 1e-8), result)
        ray_trace = options | {"mapping": GamutMapping.RAY_TRACE}
        for oklch in ((0.7, 0.4, 30), (0.9, 0.3, 100), (0.6, 0.37, 330), (0.8, 0.2, 200), (0.45, 0.35, 280)):
            with self.subTest(oklch=oklch):
                result = RGB_to_Oklab(OkLCh_to_RGB(oklch, **options))
                self.assertLess(get_DeltaE_OK(result, RGB_to_Oklab(OkLCh_to_RGB(oklch, **ray_trace))), 0.001)

    def test_map_errors(self):
        """Test that EDGE_SEEKER raises for the color spaces its table can't be built for, even for a color
        inside the gamut, and that `mapping` must be a GamutMapping member"""
        for space in (ColorSpace.PROPHOTO, ColorSpace.ACES2065_1, ColorSpace.ARRI_WIDE_GAMUT_3):
            with self.subTest(space=space), self.assertRaises(ValueError):
                XYZ_to_RGB(50, 50, 50, color_space=space, gamut=Gamut.MAP, mapping=GamutMapping.EDGE_SEEKER)
        with self.assertRaises(TypeError):
            XYZ_to_RGB(50, 50, 50, gamut=Gamut.MAP, mapping="ray trace")
        with self.assertRaises(TypeError):
            HSI_to_RGB(0.0, 1.0, 0.9, gamut=Gamut.MAP, mapping=2)

    def test_is_in_gamut(self):
        """Test is_in_gamut: float noise at the white counts as inside, and wider primaries are outside"""
        normalized = {"big_float": False}
        self.assertTrue(is_in_gamut(RGB_to_XYZ(1.0, 1.0, 1.0, output=ScaleOut.NORMALIZED), **normalized))
        green = RGB_to_XYZ(0.0, 1.0, 0.0, color_space=ColorSpace.DISPLAY_P3, output=ScaleOut.NORMALIZED)
        self.assertFalse(is_in_gamut(green, **normalized))
        self.assertTrue(is_in_gamut(green, color_space=ColorSpace.DISPLAY_P3, **normalized))
        self.assertTrue(is_in_gamut(green, color_space=ColorSpace.ARRI_WIDE_GAMUT_3, options={"EI": 800}, **normalized))

    def test_map_into_gamut(self):
        """Test map_into_gamut: values kept outside 0-1 map as Gamut.MAP maps the XYZ color, and colors inside
        the gamut come back unchanged"""
        XYZ = Oklab_to_XYZ(OkLCh_to_Oklab(0.7, 0.4, 30), output=ScaleOut.NORMALIZED)
        options = {"big_float": False, "output": RGBOut.NORMALIZED}
        kept = XYZ_to_RGB(XYZ, gamut=Gamut.KEEP, **options)
        for mapping in GamutMapping:
            with self.subTest(mapping=mapping):
                # The two routes agree to float rounding: numpy builds differ in the last digit of pinv
                result = map_into_gamut(kept, mapping=mapping, output=RGBOut.NORMALIZED)
                expected = XYZ_to_RGB(XYZ, gamut=Gamut.MAP, mapping=mapping, **options)
                self.assertTrue(all_close(result, expected, 1e-12), (result, expected))
        result = map_into_gamut(0.2, 0.5, 0.7, output=RGBOut.NORMALIZED)
        self.assertTrue(all_close(result, (0.2, 0.5, 0.7), 1e-15), result)
        self.assertEqual(map_into_gamut(kept, output=RGBOut.HEX), XYZ_to_RGB(XYZ, big_float=False, gamut=Gamut.MAP,
                                                                              output=RGBOut.HEX))
        with self.assertRaises(TypeError):
            map_into_gamut(1, 0, 0)
        with self.assertRaises(TypeError):
            map_into_gamut(kept, mapping="ray trace")
        with self.assertRaises(ValueError):
            map_into_gamut(kept, color_space=ColorSpace.PROPHOTO, mapping=GamutMapping.EDGE_SEEKER)

    def test_get_max_chroma(self):
        """Test get_max_chroma: the primaries are the largest chromas at their lightness and hue, the result is
        the edge (inside, and a little more chroma is outside), also past a hue fold, and black and white give 0"""
        for color in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            with self.subTest(color=color):
                L, C, H = RGB_to_OkLCh(color)
                self.assertAlmostEqual(get_max_chroma(L, H), C, delta=1e-12)
        # Just past sRGB blue, the chromas 0.2404 to 0.2806 are outside, and 0.2806 to 0.2820 inside again
        for L, H, space, expected in ((0.407, 264.0708, ColorSpace.SRGB, 0.2819702692258381),
                                      (0.5, 150, ColorSpace.DISPLAY_P3, None), (0.04, 195, ColorSpace.PROPHOTO, None)):
            with self.subTest(L=L, H=H, space=space):
                chroma = get_max_chroma(L, H, color_space=space)
                if expected is not None:
                    self.assertAlmostEqual(chroma, expected, delta=1e-12)
                for factor, inside in ((1.0, True), (1.000001, False)):
                    XYZ = Oklab_to_XYZ(OkLCh_to_Oklab(L, chroma * factor, H), xyz_white=Illuminant.CSS_D65,
                                       output=ScaleOut.NORMALIZED)
                    self.assertEqual(is_in_gamut(XYZ, big_float=False, white=Illuminant.CSS_D65,
                                                 color_space=space), inside)
        for L in (0.0, 1.0, -0.1, 1.5):
            with self.subTest(L=L):
                # On some processors, the calculated lightness of the white is a little above 1
                self.assertAlmostEqual(get_max_chroma(L, 30), 0.0, delta=1e-12)
