import csv
import tempfile
import unittest
from pathlib import Path

import candidates
import extractor


class PriceTests(unittest.TestCase):
    def test_exact_span(self):
        ranked = [(1, "12,5к"), (0.8, "12,5")]
        self.assertEqual(candidates.menu(ranked), ["12,5к"])
        self.assertEqual(candidates.choose(ranked, {"12,5": 3, "NONE": 0}, "Goods"), "12,5к")

    def test_rejection(self):
        self.assertEqual(candidates.choose([], {}, "Realty"), "NONE")
        self.assertEqual(candidates.choose([(1, "500")], {"500": 0, "NONE": 5}, "Services"), "NONE")

    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            chat = extractor.Chat(
                "007", "Goods", ["За 12,5к?", "Отдам за 15"], [True, False], "NONE", [], [], []
            )
            extractor.write_output(path, [chat], ["12,5к"])
            with path.open(encoding="utf-8", newline="") as file:
                self.assertEqual(
                    list(csv.reader(file)), [["chat_id", "target_price"], ["007", "12,5к"]]
                )
            with self.assertRaises(ValueError):
                extractor.write_output(path, [chat], ["15"])


if __name__ == "__main__":
    unittest.main()
