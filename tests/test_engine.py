import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chatbot.engine import AMBIGUOUS_ANSWER, ChatbotEngine


BASE = [
    {"intent": "acesso", "question": "Esqueci minha senha", "answer": "Recupere a senha fictícia."},
    {"intent": "acesso", "question": "Conta bloqueada", "answer": "Solicite desbloqueio simulado."},
    {"intent": "rede", "question": "Conexão instável", "answer": "Verifique a conexão."},
    {"intent": "hardware", "question": "Monitor apagado", "answer": "Confira o cabo externo."},
    {"intent": "impressora", "question": "Papel preso", "answer": "Solicite suporte simulado."},
]


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "knowledge.json"
        self.write_base(BASE)

    def write_base(self, entries):
        self.path.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")

    def test_recovers_each_specific_answer(self):
        engine = ChatbotEngine(self.path)
        for entry in BASE:
            with self.subTest(question=entry["question"]):
                result = engine.respond(entry["question"])
                self.assertEqual(result["intent"], entry["intent"])
                self.assertEqual(result["answer"], entry["answer"])
                self.assertEqual(result["matched_question"], entry["question"])
                self.assertAlmostEqual(result["similarity"], 1.0)
                self.assertIsNone(result["fallback_reason"])

    def test_normalization(self):
        result = ChatbotEngine(self.path).respond("CONEXAO INSTAVEL!")
        self.assertEqual(result["intent"], "rede")

    def test_empty_and_unknown_even_with_zero_threshold(self):
        engine = ChatbotEngine(self.path, threshold=0)
        for message in ("", "  ", "!!!", "xyzqv"):
            with self.subTest(message=message):
                result = engine.respond(message)
                self.assertEqual(result["intent"], "fallback")
                self.assertEqual(result["similarity"], 0.0)
                self.assertIsNone(result["matched_question"])
                self.assertEqual(result["fallback_reason"],
                                 "empty_message" if not message.strip() else "low_similarity")

    def test_low_similarity_preserves_metadata(self):
        result = ChatbotEngine(self.path, threshold=0.99).respond("senha")
        self.assertEqual(result["intent"], "fallback")
        self.assertGreater(result["similarity"], 0)
        self.assertLess(result["similarity"], 0.99)
        self.assertEqual(result["matched_question"], BASE[0]["question"])
        self.assertEqual(result["fallback_reason"], "low_similarity")

    def test_ambiguity_between_intents(self):
        result = ChatbotEngine(self.path).respond("Monitor apagado papel preso")
        self.assertEqual(result["intent"], "fallback")
        self.assertEqual(result["answer"], AMBIGUOUS_ANSWER)
        self.assertEqual(result["fallback_reason"], "ambiguous")
        self.assertGreaterEqual(result["similarity"], 0.35)
        self.assertIsNotNone(result["matched_question"])

    def test_threshold_and_margin_control_abstention_reason(self):
        scenarios = [
            (0.34, 0.33, "low_similarity"),
            (0.35, 0.34, "ambiguous"),
            (0.40, 0.38, "ambiguous"),
            (0.50, 0.38, None),
        ]
        engine = ChatbotEngine(self.path, threshold=0.35, ambiguity_margin=0.05)
        for best, competitor, reason in scenarios:
            with self.subTest(best=best, competitor=competitor):
                scores = np.array([[best, 0.0, competitor, 0.0, 0.0]])
                with patch("chatbot.engine.cosine_similarity", return_value=scores):
                    result = engine.respond("senha")
                self.assertEqual(result["fallback_reason"], reason)
                self.assertEqual(result["intent"], "fallback" if reason else "acesso")

    def test_evaluator_consumes_actual_engine_fallback_reasons(self):
        from tests.evaluate import evaluate

        cases = [
            {"message": " ", "expected_intent": "fallback",
             "expected_fallback_reason": "empty_message"},
            {"message": "xyzqv", "expected_intent": "fallback",
             "expected_fallback_reason": "low_similarity"},
            {"message": "Monitor apagado papel preso", "expected_intent": "fallback",
             "expected_fallback_reason": "ambiguous"},
        ]
        for row in evaluate(cases, ChatbotEngine(self.path)):
            with self.subTest(message=row["case"]["message"]):
                self.assertTrue(row["intent_ok"])
                self.assertTrue(row["fallback_reason_ok"])

    def test_configured_threshold_changes_acceptance(self):
        scores = np.array([[0.38, 0.0, 0.20, 0.0, 0.0]])
        for threshold in (0.30, 0.35, 0.40, 0.45):
            with self.subTest(threshold=threshold):
                engine = ChatbotEngine(self.path, threshold=threshold)
                with patch("chatbot.engine.cosine_similarity", return_value=scores):
                    result = engine.respond("senha")
                if threshold in (0.30, 0.35):
                    self.assertEqual(result["intent"], "acesso")
                    self.assertIsNone(result["fallback_reason"])
                else:
                    self.assertEqual(result["intent"], "fallback")
                    self.assertEqual(result["fallback_reason"], "low_similarity")

    def test_configured_margin_changes_clarification(self):
        scores = np.array([[0.50, 0.0, 0.46, 0.0, 0.0]])
        for margin in (0.03, 0.05, 0.08, 0.12):
            with self.subTest(margin=margin):
                engine = ChatbotEngine(self.path, ambiguity_margin=margin)
                with patch("chatbot.engine.cosine_similarity", return_value=scores):
                    result = engine.respond("senha")
                if margin == 0.03:
                    self.assertEqual(result["intent"], "acesso")
                    self.assertIsNone(result["fallback_reason"])
                else:
                    self.assertEqual(result["intent"], "fallback")
                    self.assertEqual(result["fallback_reason"], "ambiguous")
                    self.assertEqual(result["answer"], AMBIGUOUS_ANSWER)

    def test_same_intent_tie_is_not_ambiguous(self):
        self.write_base([BASE[0], dict(BASE[0])])
        result = ChatbotEngine(self.path).respond("Esqueci minha senha")
        self.assertEqual(result["intent"], "acesso")
        self.assertIsNone(result["fallback_reason"])

    def test_banking_context_abstains_despite_password_similarity(self):
        engine = ChatbotEngine(self.path, threshold=0, ambiguity_margin=0)
        for message in ("Esqueci minha senha bancária", "Esqueci minha senha do banco",
                        "Minha CONTA BANCÁRIA está bloqueada",
                        "Esqueci minha senha do aplicativo do banco",
                        "Esqueci minha senha do internet banking"):
            with self.subTest(message=message):
                result = engine.respond(message)
                self.assertEqual(result["intent"], "fallback")
                self.assertEqual(result["fallback_reason"], "low_similarity")
                self.assertGreater(result["similarity"], 0)
                self.assertIsNotNone(result["matched_question"])

    def test_legitimate_access_with_bank_or_database_is_preserved(self):
        engine = ChatbotEngine(self.path)
        for message in ("Esqueci minha senha corporativa", "Esqueci minha senha do banco de dados",
                        "Esqueci minha senha de trabalho no banco"):
            with self.subTest(message=message):
                result = engine.respond(message)
                self.assertEqual(result["intent"], "acesso")
                self.assertIsNone(result["fallback_reason"])

    def test_near_competitor_below_threshold_requires_clarification(self):
        engine = ChatbotEngine(self.path, threshold=0.35, ambiguity_margin=0.05)
        for best, competitor, expected in ((0.36, 0.32, "ambiguous"),
                                            (0.36, 0.20, None),
                                            (0.34, 0.33, "low_similarity")):
            with self.subTest(best=best, competitor=competitor):
                scores = np.array([[best, 0, competitor, 0, 0]])
                with patch("chatbot.engine.cosine_similarity", return_value=scores):
                    self.assertEqual(engine.respond("senha")["fallback_reason"], expected)

    def test_multiple_equipment_mentions_do_not_force_clarification(self):
        self.write_base([
            {"intent": "rede", "question": "Notebook acessa rede pelo roteador", "answer": "Rede."},
            {"intent": "impressora", "question": "Papel preso na impressora", "answer": "Papel."},
        ])
        engine = ChatbotEngine(self.path)
        result = engine.respond("Notebook acessa rede pelo roteador ao lado da impressora")
        self.assertEqual(result["intent"], "rede")
        self.assertIsNone(result["fallback_reason"])

    def test_all_reference_questions_keep_their_registered_answers(self):
        engine = ChatbotEngine(Path(__file__).resolve().parents[1] / "data/knowledge.json")
        for entry in engine.knowledge:
            with self.subTest(question=entry["question"]):
                result = engine.respond(entry["question"])
                self.assertEqual(result["intent"], entry["intent"])
                self.assertEqual(result["answer"], entry["answer"])

    def test_different_intent_checked_beyond_second_question(self):
        self.write_base([BASE[2], dict(BASE[2]), {**BASE[2], "intent": "hardware"}])
        result = ChatbotEngine(self.path).respond(BASE[2]["question"])
        self.assertEqual(result["answer"], AMBIGUOUS_ANSWER)
        self.assertEqual(result["fallback_reason"], "ambiguous")

    def test_does_not_refit_during_conversation(self):
        engine = ChatbotEngine(self.path)
        with patch.object(engine.vectorizer, "fit_transform", side_effect=AssertionError("refit")):
            engine.respond("senha")
            engine.respond("monitor")

    def test_invalid_bases(self):
        for entries in ([], {}, [None], [{}], [{**BASE[0], "answer": " "}],
                        [{**BASE[0], "intent": "rh"}],
                        [{**BASE[0], "question": "!!!"}],
                        [BASE[0], {**BASE[1], "question": "!!!"}]):
            with self.subTest(entries=entries):
                self.write_base(entries)
                with self.assertRaises(ValueError):
                    ChatbotEngine(self.path)

    def test_missing_and_invalid_json(self):
        with self.assertRaises(ValueError):
            ChatbotEngine(self.path.parent / "missing.json")
        self.path.write_text("{", encoding="utf-8")
        with self.assertRaises(ValueError):
            ChatbotEngine(self.path)

    def test_invalid_parameters_and_message(self):
        for parameter in ("threshold", "ambiguity_margin"):
            for value in (-1, 2, float("nan"), float("inf"), None, "0.35", True):
                with self.subTest(parameter=parameter, value=value):
                    with self.assertRaises(ValueError):
                        ChatbotEngine(self.path, **{parameter: value})
        with self.assertRaises(TypeError):
            ChatbotEngine(self.path).respond(None)


if __name__ == "__main__":
    unittest.main()
