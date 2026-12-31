"""Tests for the reader of ICC profiles, with profiles built by `tests.icc_profiles`"""
# pylint: disable=invalid-name
import random
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from color_utilities._internal.icc_profiles import (CHANNELS, CLUT, FormulaSegment, Matrix, NamedColor, ParametricCurve,
                                                    SampledCurve, SampledSegment, SegmentedCurve, check_ICC_profile,
                                                    get_ICC_profile, read_ICC_profile)

from .icc_profiles import (make_colorant_table, make_curve, make_description, make_element, make_floats,
                           make_formula_segment, make_localized_text, make_lut, make_lut_with_offsets,
                           make_multi_process_elements, make_named_colors, make_parametric_curve, make_profile,
                           make_sampled_segment, make_segmented_curve, make_text, make_xyz)

LINE_8 = tuple(range(256))
LINE_16 = (0, 30000, 65535)
FORMULA = make_formula_segment(0, 1, 1, 0, 0)


def make_cmyk_lut(precision: int = 2) -> bytes:
    """Builds a CMYK to L*a*b* transform with 2 grid points for each ink"""
    codes = [i * 5 for i in range(48)]
    if precision == 1:
        return make_lut(1, 2, [LINE_8] * 4, codes, [LINE_8] * 3)
    return make_lut(2, 2, [LINE_16] * 4, codes, [(0, 65535)] * 3)


def make_elements(*elements: bytes) -> bytes:
    """Builds a CMYK to L*a*b* transform of float elements"""
    return make_multi_process_elements((4, 3), *elements)


class TestICCProfiles(unittest.TestCase):
    """Tests for reading profiles of every class and transforms of every type"""

    def assert_refused(self, data: bytes, message: str) -> None:
        """Checks that a profile gives a ValueError with a text in its message"""
        with self.assertRaises(ValueError) as context:
            read_ICC_profile(data)
        self.assertIn(message, str(context.exception))

    def test_header(self):
        """Test the fields of the header, and the class and color spaces of every kind of profile"""
        tags = {"A2B0": make_cmyk_lut(), "wtpt": make_xyz(0.85, 0.875, 0.75)}
        profile = read_ICC_profile(make_profile(tags, version=(2, 4), intent=1))
        self.assertEqual(profile[:5], ((2, 4), "Output", "CMYK", "Lab", 1))
        self.assertAlmostEqual(profile.media_white[0], 0.85, delta=1 / 65536)
        self.assertEqual(profile.media_white[1:], (0.875, 0.75))
        # The upper half of the field is reserved, and an undefined intent counts as the perceptual one
        self.assertEqual(read_ICC_profile(make_profile(tags, intent=0x10002)).rendering_intent, 2)
        self.assertEqual(read_ICC_profile(make_profile(tags, intent=9)).rendering_intent, 0)
        for color_space, channels in CHANNELS.items():
            with self.subTest(color_space=color_space):
                # A DeviceLink profile goes from any space to any other one
                both = (channels, channels)
                tag = make_multi_process_elements(both, make_element("bACS", both, bytes(4)))
                if channels < 9:    # A table would be very large for more
                    tag = make_lut(2, 2, [LINE_16] * channels, [0] * (2 ** channels * channels), [LINE_16] * channels)
                data = make_profile({"A2B0": tag}, "link", color_space, color_space)
                profile = read_ICC_profile(data)
                self.assertEqual((profile.profile_class, profile.color_space, profile.connection_space),
                                 ("DeviceLink", color_space, color_space))
                self.assertEqual(profile.transforms["A2B0"][1:3], (channels, channels))

    def test_texts(self):
        """Test the description and the copyright of both versions, and that unreadable ones don't matter"""
        tags = {"A2B0": make_cmyk_lut()}
        texts = {"desc": make_description("Coated"), "cprt": make_text("Free")}
        self.assertEqual(read_ICC_profile(make_profile(tags | texts, version=(2, 1)))[5:7], ("Coated", "Free"))
        german, british, american = ("de", "DE", "Gl\u00e4nzend"), ("en", "GB", "Colour"), ("en", "US", "Color")
        for records, expected in (((german,), "Gl\u00e4nzend"), ((german, british), "Colour"),
                                  ((german, british, american), "Color"), ((), "")):
            with self.subTest(records=records):
                data = make_profile(tags | {"desc": make_localized_text(*records)})
                self.assertEqual(read_ICC_profile(data).description, expected)
        for text in (b"", b"mluc", b"mluc" + bytes(4) + b"\xff" * 8, b"abcd" + bytes(20)):
            with self.subTest(text=text):
                self.assertEqual(read_ICC_profile(make_profile(tags | {"desc": text})).description, "")

    def test_matrix_profile(self):
        """Test a monitor profile: three curves and the colorants, which are the columns of the matrix"""
        tags = {"rTRC": make_curve(), "gTRC": make_curve(563), "bTRC": make_curve(0, 1000, 65535),
                "rXYZ": make_xyz(0.5, 0.25, 0.125), "gXYZ": make_xyz(0.375, 0.75, 0.0625),
                "bXYZ": make_xyz(0.25, 0, 0.75)}
        profile = read_ICC_profile(make_profile(tags, "mntr", "RGB", "XYZ"))
        self.assertEqual(profile.curves[:2], (ParametricCurve(0, (1.0,)), ParametricCurve(0, (563 / 256,))))
        self.assertEqual((list(profile.curves[2].values), profile.curves[2].maximum), ([0, 1000, 65535], 65535))
        rows = ((0.5, 0.375, 0.25), (0.25, 0.75, 0), (0.125, 0.0625, 0.75))
        self.assertEqual(profile.colorants, Matrix(rows, (0, 0, 0)))
        self.assertEqual((dict(profile.transforms), profile.media_white), ({}, None))
        # The model needs all six tags and the XYZ connection space
        without_blue = {name: tag for name, tag in tags.items() if name != "bXYZ"}
        self.assert_refused(make_profile(without_blue, "mntr", "RGB", "XYZ"), "no data to convert")
        self.assert_refused(make_profile(tags, "mntr", "RGB", "Lab"), "no data to convert")

    def test_gray_profile(self):
        """Test a gray profile, and the parametric curves of every function type"""
        for function_type, count in enumerate((1, 3, 4, 5, 7)):
            with self.subTest(function_type=function_type):
                parameters = tuple(2.5 - i * 0.25 for i in range(count))
                tag = make_parametric_curve(function_type, *parameters)
                profile = read_ICC_profile(make_profile({"kTRC": tag}, "mntr", "GRAY", "XYZ"))
                self.assertEqual(profile.curves, (ParametricCurve(function_type, parameters),))
                self.assertIsNone(profile.colorants)
        for function_type, message in ((5, "unknown type 5"), (1, "cut off")):
            tag = make_parametric_curve(function_type, 1)
            self.assert_refused(make_profile({"kTRC": tag}, "mntr", "GRAY", "XYZ"), message)

    def test_luts(self):
        """Test the elements of lut8Type and lut16Type tags"""
        for precision, name, maximum in ((1, "lut8Type", 255), (2, "lut16Type", 65535)):
            with self.subTest(precision=precision):
                profile = read_ICC_profile(make_profile({"A2B1": make_cmyk_lut(precision)}))
                transform = profile.transforms["A2B1"]
                self.assertEqual(transform[:3], (name, 4, 3))
                input_curves, table, output_curves = transform.elements
                self.assertEqual((len(input_curves), len(output_curves)), (4, 3))
                self.assertEqual(list(input_curves[3].values), list(LINE_8 if precision == 1 else LINE_16))
                self.assertEqual((table.grid_points, table.outputs, table.maximum), ((2, 2, 2, 2), 3, maximum))
                self.assertEqual(list(table.values), [i * 5 for i in range(48)])
                self.assertEqual(list(output_curves[2].values), list(LINE_8) if precision == 1 else [0, 65535])
                self.assertTrue(all(curve.maximum == maximum for curve in input_curves + output_curves))
        # A matrix that isn't the identity comes first
        matrix = (0.5, 0, 0, 0, 0.25, 0, 0, 0.125, 1)
        tag = make_lut(2, 2, [LINE_16] * 3, [0] * 32, [LINE_16] * 4, matrix)
        profile = read_ICC_profile(make_profile({"B2A0": tag}, connection_space="XYZ"))
        elements = profile.transforms["B2A0"].elements
        self.assertEqual(elements[0], Matrix((matrix[:3], matrix[3:6], matrix[6:]), (0, 0, 0)))
        self.assertEqual(len(elements), 4)
        tag = make_lut(2, 1, [LINE_16] * 4, [0] * 3, [LINE_16] * 3)
        self.assert_refused(make_profile({"A2B0": tag}), "grid points")
        self.assert_refused(make_profile({"A2B0": make_lut(2, 2, [(0,)] * 4, [0] * 48, [LINE_16] * 3)}), "2 values")

    def test_luts_with_offsets(self):
        """Test the elements of lutAToBType and lutBToAType tags, in the order they're applied"""
        b_curves = [make_curve(256 + i) for i in range(3)]
        # Curves of 6, 0 and 2 values, so that some need padding
        m_curves = [make_curve(*range(0, 600, 100)), make_curve(), make_curve(5, 65535)]
        a_curves = [make_parametric_curve(0, 1 + i / 4) for i in range(4)]
        matrix = tuple(i / 8 for i in range(12))
        table = (1, (2, 3, 2, 2), [i * 3 for i in range(72)])
        tag = make_lut_with_offsets("mAB ", (4, 3), b_curves, matrix, m_curves, table, a_curves)
        transform = read_ICC_profile(make_profile({"A2B0": tag})).transforms["A2B0"]
        self.assertEqual(transform[:3], ("lutAToBType", 4, 3))
        A, clut, M, offsets, B = transform.elements
        self.assertEqual(A, tuple(ParametricCurve(0, (1 + i / 4,)) for i in range(4)))
        self.assertEqual(clut, CLUT((2, 3, 2, 2), 3, bytes(i * 3 for i in range(72)), 255))
        self.assertEqual([list(M[0].values), M[1], list(M[2].values)],
                         [[0, 100, 200, 300, 400, 500], ParametricCurve(0, (1.0,)), [5, 65535]])
        self.assertEqual(offsets, Matrix((matrix[:3], matrix[3:6], matrix[6:9]), matrix[9:]))
        self.assertEqual(B, tuple(ParametricCurve(0, (1 + i / 256,)) for i in range(3)))

        # The other direction, with codes of 2 bytes
        table = (2, (3, 2, 2), [i * 1000 for i in range(48)])
        tag = make_lut_with_offsets("mBA ", (3, 4), b_curves, matrix, m_curves, table, a_curves)
        transform = read_ICC_profile(make_profile({"B2A0": tag})).transforms["B2A0"]
        self.assertEqual(transform[:3], ("lutBToAType", 3, 4))
        self.assertEqual(transform.elements[0], B)
        self.assertEqual(transform.elements[1:3], (offsets, M))
        self.assertEqual((transform.elements[3].grid_points, transform.elements[3].outputs), ((3, 2, 2), 4))
        self.assertEqual(list(transform.elements[3].values), [i * 1000 for i in range(48)])
        self.assertEqual(transform.elements[4], A)

        # Only the B curves
        tag = make_lut_with_offsets("mAB ", (3, 3), b_curves)
        profile = read_ICC_profile(make_profile({"A2B0": tag}, "mntr", "RGB"))
        self.assertEqual(profile.transforms["A2B0"].elements, (B,))
        # Without a CLUT, the number of channels can't change
        self.assert_refused(make_profile({"A2B0": make_lut_with_offsets("mAB ", (4, 3), b_curves)}), "don't match")
        self.assert_refused(make_profile({"A2B0": make_lut_with_offsets("mAB ", (4, 3))}), "no elements")

    def test_multi_process_elements(self):
        """Test the elements with float values, and that transforms with undefined elements are skipped"""
        curve = make_segmented_curve(
            (0, 0.5), FORMULA, make_sampled_segment(0.25, 0.75), make_formula_segment(1, 1, 2, 3, 4, 5))
        curves = make_element("cvst", (4, 4), struct.pack(">8I", *(44, len(curve)) * 4) + curve)
        matrix = make_element("matf", (4, 3), make_floats(*range(15)))
        values = tuple(i / 4 - 2 for i in range(36))
        table = make_element("clut", (3, 3), bytes((2, 2, 3)).ljust(16, b"\0") + make_floats(*values))
        placeholder = make_element("bACS", (4, 4), b"test")
        profile = read_ICC_profile(make_profile({"D2B3": make_elements(placeholder, curves, matrix, table)}))
        transform = profile.transforms["D2B3"]
        self.assertEqual(transform[:3], ("multiProcessElementsType", 4, 3))
        segments = (FormulaSegment(0, (1, 1, 0, 0)), SampledSegment((0.25, 0.75)), FormulaSegment(1, (1, 2, 3, 4, 5)))
        self.assertEqual(transform.elements, (
            (SegmentedCurve((0, 0.5), segments),) * 4,
            Matrix(((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)), (12, 13, 14)),
            CLUT((2, 2, 3), 3, values, 1)))

        # LittleCMS writes the sizes of the elements 8 bytes too small, so they aren't used
        tag = bytearray(make_elements(matrix))
        self.assertEqual(int.from_bytes(tag[20:24], "big"), len(matrix))
        tag[20:24] = (len(matrix) - 8).to_bytes(4, "big")
        self.assertEqual(len(read_ICC_profile(make_profile({"D2B0": bytes(tag)})).transforms["D2B0"].elements), 1)

        # 10.16.1: the whole tag isn't used, and the one of the same intent without floats takes its place
        unknown = make_elements(matrix, make_element("abcd", (3, 3), b""))
        profile = read_ICC_profile(make_profile({"D2B0": unknown, "A2B0": make_cmyk_lut()}))
        self.assertEqual(list(profile.transforms), ["A2B0"])

        def make_curves(curve: bytes) -> bytes:
            positions = struct.pack(">8I", *(44, len(curve)) * 4)
            return make_elements(make_element("cvst", (4, 4), positions + curve), matrix)

        for tag, message in (
                (make_elements(table), "don't match"), (make_elements(), "no elements"),
                (make_elements(make_element("matf", (4, 3), make_floats(*range(14), float("nan")))), "finite"),
                (make_elements(make_element("matf", (4, 0), b"")), "empty matrix"),
                (make_elements(make_element("cvst", (4, 3), b"")), "don't match"),
                (make_elements(make_element("clut", (17, 3), bytes(16))), "16 inputs"),
                (make_curves(make_segmented_curve(())), "without segments"),
                (make_curves(make_segmented_curve((0.5, 0.25), *[FORMULA] * 3)), "order"),
                (make_curves(make_segmented_curve((), make_sampled_segment(1))), "samples"),
                (make_curves(make_segmented_curve((), make_formula_segment(3, 1, 1, 1, 1))), "unknown type 3"),
                (make_curves(make_segmented_curve((), b"abcd" + bytes(20))), "segment of an unknown type"),
                (make_curves(b"abcd" + bytes(20)), "curve of an unknown type")):
            with self.subTest(message=message):
                self.assert_refused(make_profile({"D2B0": tag}), message)

    def test_named_colors_and_colorants(self):
        """Test a NamedColor profile, with and without device values, and the ink names of a 6-color profile"""
        tag = make_named_colors("Test ", " C", ("Red", (32000, 50000, 40000), (0, 65535, 60000, 0)),
                                ("Blue", (20000, 35000, 10000), (65535, 50000, 0, 0)))
        profile = read_ICC_profile(make_profile({"ncl2": tag}, "nmcl"))
        self.assertEqual(profile.named_colors, (NamedColor("Test Red C", (32000, 50000, 40000), (0, 65535, 60000, 0)),
                                                NamedColor("Test Blue C", (20000, 35000, 10000), (65535, 50000, 0, 0))))
        tag = make_named_colors("", "", ("Red", (1, 2, 3), ()))
        profile = read_ICC_profile(make_profile({"ncl2": tag}, "nmcl"))
        self.assertEqual(profile.named_colors, (NamedColor("Red", (1, 2, 3), ()),))
        tag = make_named_colors("", "", ("Red", (1, 2, 3), (4, 5)))
        self.assert_refused(make_profile({"ncl2": tag}, "nmcl"), "channels")

        names = ("Cyan", "Magenta", "Yellow", "Black", "Orange", "Green")
        tags = {"A2B0": make_lut(1, 2, [LINE_8] * 6, [0] * 192, [LINE_8] * 3), "clrt": make_colorant_table(*names)}
        self.assertEqual(read_ICC_profile(make_profile(tags, color_space="6CLR")).colorant_names, names)

    def test_channels(self):
        """Test that transforms have to go between the color spaces of the header"""
        lut = make_cmyk_lut()
        gamut = make_lut(1, 2, [LINE_8] * 3, [0] * 8, [LINE_8])
        self.assertEqual(set(read_ICC_profile(make_profile({"A2B0": lut, "gamt": gamut})).transforms), {"A2B0", "gamt"})
        self.assert_refused(make_profile({"B2A0": lut}), "'B2A0' tag of the ICC profile doesn't have the channels")
        self.assert_refused(make_profile({"A2B0": lut}, color_space="RGB"), "doesn't have the channels")
        self.assert_refused(make_profile({"A2B0": lut, "gamt": lut}), "'gamt' tag")

    def test_refused_profiles(self):
        """Test the errors for data that isn't a profile the library supports"""
        data = make_profile({"A2B0": make_cmyk_lut()})
        self.assert_refused(b"", "isn't an ICC profile")
        self.assert_refused(b"GIF89a" + bytes(200), "isn't an ICC profile")
        self.assert_refused(make_profile({"A2B0": make_cmyk_lut()}, version=(5, 0)), "version 5.0")
        self.assert_refused(make_profile({"A2B0": make_cmyk_lut()}, "abcd"), "class: 'abcd'")
        self.assert_refused(make_profile({"A2B0": make_cmyk_lut()}, color_space="1CLR"), "color space: '1CLR'")
        self.assert_refused(make_profile({"A2B0": make_cmyk_lut()}, connection_space="RGB"), "to 'RGB'")
        self.assert_refused(make_profile({}), "no data to convert")
        self.assert_refused(make_profile({"A2B0": make_text("text")}), "'A2B0' tag of the ICC profile is damaged")
        self.assert_refused(data[:140], "tag table is cut off")
        self.assert_refused(data[:-8], "'A2B0' tag ends after the end of the file")

    def test_damaged_profiles(self):
        """Test that damaged profiles of every kind either can still be read or give a ValueError, and no other error"""
        curve = make_segmented_curve((0, 0.5), FORMULA, make_sampled_segment(0.25, 0.75), FORMULA)
        elements = make_elements(
            make_element("cvst", (4, 4), struct.pack(">8I", *(44, len(curve)) * 4) + curve),
            make_element("clut", (4, 3), bytes((2, 2, 2, 2)).ljust(16, b"\0") + make_floats(*range(48))))
        lut = make_lut_with_offsets("mAB ", (4, 3), [make_curve()] * 3, range(12), [make_curve(1, 2, 3)] * 3,
                                    (2, (2, 2, 2, 2), range(48)), [make_parametric_curve(3, 1, 1, 1, 1, 1)] * 4)
        named = make_named_colors("a", "b", ("c", (1, 2, 3), (4, 5, 6, 7)))
        transforms = (("A2B0", make_cmyk_lut()), ("A2B0", lut), ("D2B0", elements), ("ncl2", named))
        profiles = [make_profile({"desc": make_localized_text(("en", "US", "Test")), signature: tag})
                    for signature, tag in transforms]
        generator = random.Random(1)
        refused = 0
        for data in profiles:
            damaged = [data[:length] for length in range(0, len(data), 7)]
            for _ in range(1500):
                changed = bytearray(data)
                for _ in range(generator.randint(1, 4)):
                    value = generator.choice((0, 1, 127, 128, 255, generator.randrange(256)))
                    changed[generator.randrange(len(data))] = value
                damaged.append(bytes(changed))
            for i in damaged:
                try:
                    read_ICC_profile.__wrapped__(i)
                except ValueError:
                    refused += 1
        self.assertGreater(refused, 1000)

    def test_get_ICC_profile(self):
        """Test the ways to give a profile, that it's read once, and the errors"""
        data = make_profile({"A2B0": make_cmyk_lut()})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.icc"
            path.write_bytes(data)
            profile = get_ICC_profile(check_ICC_profile(path))
            self.assertIs(get_ICC_profile(check_ICC_profile(str(path))), profile)
            self.assertEqual(get_ICC_profile(check_ICC_profile(data)).color_space, profile.color_space)
            damaged = Path(folder) / "damaged.icc"
            damaged.write_bytes(data[:-8])
            with self.assertRaises(ValueError) as context:
                check_ICC_profile(damaged)
            # The error says which file it's about
            self.assertIn("damaged.icc: The ICC profile is damaged", str(context.exception))
            with self.assertRaises(FileNotFoundError):
                check_ICC_profile(Path(folder) / "missing.icc")
        for wrong in (None, 5, ["test.icc"]):
            with self.subTest(wrong=wrong), self.assertRaises(TypeError):
                check_ICC_profile(wrong)
        # The class and the color space that a function takes
        self.assertEqual(check_ICC_profile(data, color_space="CMYK"), data)
        with self.assertRaisesRegex(ValueError, "is for CMYK colors, not for RGB"):
            check_ICC_profile(data, color_space="RGB")
        with self.assertRaisesRegex(ValueError, "of the class Output, but it must be of the class DeviceLink or Abstract"):
            check_ICC_profile(data, ("DeviceLink", "Abstract"))
        self.assertIsInstance(profile.transforms["A2B0"].elements[0][0], SampledCurve)
