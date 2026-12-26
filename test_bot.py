"""Tests for the Telegram AI/FAQ support bot demo.

Run: python3 -m unittest test_bot -v
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import bot


class FaqBotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = bot.load_faq(Path(__file__).parent / "faq.json")
        cls.index = bot.FaqIndex(cls.entries)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "unanswered.db"
        # Ensure the optional LLM path is off unless a test enables it.
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("OPENAI_API_KEY", None)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def answer(self, question, **kwargs):
        kwargs.setdefault("db_path", self.db)
        return bot.answer_question(question, self.index, **kwargs)

    def test_pricing_question_matches_pricing_faq(self):
        result = self.answer("How much does a bot cost?")
        self.assertEqual(result["source"], "faq")
        self.assertEqual(result["faq_id"], "pricing")
        self.assertIn("USDT", result["text"])

    def test_payment_question_matches_payment_faq(self):
        result = self.answer("Can I pay in USDT or USDC?")
        self.assertEqual(result["source"], "faq")
        self.assertEqual(result["faq_id"], "payment")

    def test_delivery_question_matches_delivery_faq(self):
        result = self.answer("How long will delivery take?")
        self.assertEqual(result["source"], "faq")
        self.assertEqual(result["faq_id"], "delivery")

    def test_refund_question_matches_refunds_faq(self):
        result = self.answer("What is your refund policy?")
        self.assertEqual(result["source"], "faq")
        self.assertEqual(result["faq_id"], "refunds")

    def test_unknown_question_hands_off_and_logs(self):
        result = self.answer("Do you sell airplane tickets to Mars?", chat_id=42)
        self.assertEqual(result["source"], "handoff")
        self.assertEqual(result["text"], bot.HANDOFF_MESSAGE)
        rows = bot.recent_unanswered(db_path=self.db)
        self.assertEqual(len(rows), 1)
        self.assertIn("airplane", rows[0][2])
        self.assertEqual(rows[0][1], "42")

    def test_high_threshold_forces_handoff(self):
        result = self.answer("How much does it cost?", threshold=0.99)
        self.assertEqual(result["source"], "handoff")

    def test_llm_disabled_without_api_key(self):
        self.assertIsNone(bot.llm_answer("Anything?", self.entries))

    def test_llm_fallback_used_when_configured(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
                mock.patch.object(bot, "llm_answer", return_value="LLM reply"):
            result = self.answer("Something totally unrelated zqxjkv")
        self.assertEqual(result["source"], "llm")
        self.assertEqual(result["text"], "LLM reply")

    def test_commands(self):
        self.assertIn("/faq", bot.handle_message("/start", self.index, db_path=self.db))
        self.assertIn("/faq", bot.handle_message("/help", self.index, db_path=self.db))
        faq_reply = bot.handle_message("/faq", self.index, db_path=self.db)
        self.assertIn("Common topics", faq_reply)
        admin_reply = bot.handle_message("/admin", self.index, chat_id=7, db_path=self.db)
        self.assertIn("admin", admin_reply.lower())

    def test_admin_can_list_unanswered(self):
        self.answer("Do you sell airplane tickets to Mars?", chat_id=42)
        reply = bot.handle_message("/admin", self.index, chat_id=99,
                                   admin_chat_id="99", db_path=self.db)
        self.assertIn("airplane", reply)


if __name__ == "__main__":
    unittest.main()
