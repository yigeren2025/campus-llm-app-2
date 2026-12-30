"""Static safety checks for the audit/recommendation UI (unit 39)."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")


class TestUIAuditDisplay(unittest.TestCase):
    def test_no_dynamic_innerhtml(self):
        self.assertNotIn("innerHTML", HTML)

    def test_audit_metadata_and_evidence_are_rendered(self):
        for token in (
            "textContent",
            "replaceChildren",
            "evidence_span",
            "sourceNode",
            "degradedNode",
            "已降级",
            "证据",
            "mark",
        ):
            self.assertIn(token, HTML)

    def test_recommend_cards_show_reason_and_item_id(self):
        self.assertIn("推荐理由：", HTML)
        self.assertIn("item.item_id", HTML)


if __name__ == "__main__":
    unittest.main()
