import os
import unittest

import numpy as np

from menu_translate.pipeline import _translate_resilient
from menu_translate.price_preserve import (
    attach_price_regions,
    compose_translated_line,
    is_price_only,
    split_menu_line,
)


class _SelectiveFailureTranslator:
    def translate(self, texts, **_):
        if "bad" in texts:
            raise RuntimeError("synthetic failure")
        return [f"zh:{text}" for text in texts]


class V30PriorityIntegrationTest(unittest.TestCase):
    def test_split_explicit_prices_and_keep_ambiguous_numbers(self):
        self.assertEqual(
            split_menu_line("Pizza Margherita 12.50")["main_text"],
            "Pizza Margherita",
        )
        self.assertEqual(split_menu_line("Fish & Chips ... $12.99")["price"], "$12.99")
        self.assertEqual(split_menu_line("Singha..95")["price"], "95")
        for text in ("FRENCH 75", "serves 2", "Caesar 16", "Sparkling Water 330 ml"):
            self.assertEqual(split_menu_line(text)["preserve_suffix"], "")

    def test_joined_price_columns_do_not_reach_translation(self):
        for text in ("17,00 € 30,00 €", "€500€5.50", "€5,50/&G00"):
            self.assertTrue(is_price_only(text), text)
            parts = split_menu_line(text)
            self.assertTrue(parts["price_only"])
            self.assertEqual(parts["main_text"], "")

        parts = split_menu_line("Ración. 14€")
        self.assertEqual(parts["main_text"], "Ración.")
        self.assertEqual(parts["preserve_suffix"], "14€")

        parts = split_menu_line("Lunch 17,00 € 30,00 €")
        self.assertEqual(parts["main_text"], "Lunch")
        self.assertEqual(parts["preserve_suffix"], "17,00 € 30,00 €")

        parts = split_menu_line("POLLO RELLENO;220 2'60€")
        self.assertEqual(parts["main_text"], "POLLO RELLENO;")
        self.assertEqual(parts["preserve_suffix"], "220 2'60€")

    def test_price_region_keeps_one_output_item_and_smaller_render_box(self):
        block = {
            "text": "Pizza Margherita ... $12.99",
            "bbox": [[0, 0], [300, 0], [300, 30], [0, 30]],
            "vertical": False,
        }
        attach_price_regions(block)
        self.assertEqual(block["translation_text"], "Pizza Margherita")
        self.assertEqual(block["preserve_suffix"], "... $12.99")
        self.assertLess(block["render_bbox"][1][0], 300)
        self.assertEqual(
            block["preserve_bboxes"][0][0][0], block["render_bbox"][1][0]
        )
        self.assertEqual(
            compose_translated_line(block, "玛格丽特披萨"),
            "玛格丽特披萨 ... $12.99",
        )

    def test_translation_failure_isolated_to_one_line(self):
        previous = os.environ.get("TRANSLATE_CHUNK_SIZE")
        os.environ["TRANSLATE_CHUNK_SIZE"] = "64"
        try:
            result = _translate_resilient(
                _SelectiveFailureTranslator(),
                ["one", "bad", "three"],
                task_id="test",
            )
        finally:
            if previous is None:
                os.environ.pop("TRANSLATE_CHUNK_SIZE", None)
            else:
                os.environ["TRANSLATE_CHUNK_SIZE"] = previous
        self.assertEqual(result, ["zh:one", "bad", "zh:three"])

    def test_price_preserve_bbox_is_valid_for_rotated_line(self):
        block = {
            "text": "Coffee €4.50",
            "bbox": [[10, 10], [210, 30], [207, 60], [7, 40]],
        }
        attach_price_regions(block)
        self.assertEqual(len(block["render_bbox"]), 4)
        self.assertEqual(len(block["preserve_bboxes"][0]), 4)
        self.assertEqual(np.asarray(block["render_bbox"]).shape, (4, 2))


if __name__ == "__main__":
    unittest.main()
