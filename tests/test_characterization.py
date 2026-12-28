"""Compares the library's results with the characterization record, see `tests/characterization.py`"""
import unittest

from color_utilities import Color

from .characterization import (LIBRARY_FUNCTIONS, RECORD_PATH, CallList, compare_results, make_calls,
                               read_record, run_calls)


class TestCharacterization(unittest.TestCase):
    """Compares the library's results with the record"""
    record: dict
    call_list: CallList
    results: dict

    @classmethod
    def setUpClass(cls) -> None:
        if not RECORD_PATH.exists():
            raise unittest.SkipTest("No record: write it with python -m tests.characterization write --commit <commit>")
        cls.record = read_record()["results"]
        cls.call_list = make_calls()
        cls.results = run_calls(cls.call_list)

    def test_calls(self):
        """Test that the record and the call list have the same calls"""
        missing, added, _ = compare_results(self.record, self.results)
        self.assertFalse(missing, f"{len(missing)} calls only in the record, such as {missing[:5]}")
        self.assertFalse(added, f"{len(added)} calls not in the record, such as {added[:5]}")

    def test_results(self):
        """Test that every result matches the record, floats within the tolerance"""
        _, _, differences = compare_results(self.record, self.results)
        beyond = {text: [item for item in found if not item[3]] for text, found in differences.items()}
        beyond = {text: found for text, found in beyond.items() if found}
        examples = "\n".join(f"{text}: {found[:2]}" for text, found in list(beyond.items())[:10])
        self.assertFalse(beyond, f"{len(beyond)} calls differ from the record:\n{examples}")

    def test_coverage(self):
        """Test that every public function and Color method has calls"""
        methods = {f"Color.{name}" for name in vars(Color) if not name.startswith("_")
                   and callable(getattr(Color, name)) and not isinstance(vars(Color)[name], property)}
        self.assertFalse((LIBRARY_FUNCTIONS.keys() | methods) - self.call_list.names)
