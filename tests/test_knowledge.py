from pathlib import Path
import unittest

from chatbot.engine import ChatbotEngine
from tests.evaluate import evaluate, load_cases


class KnowledgeRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ChatbotEngine(Path(__file__).resolve().parents[1] / 'data/knowledge.json')
        cls.cases = {case['id']: case for case in load_cases()}

    def assert_case_passes(self, case_id):
        row = evaluate([self.cases[case_id]], self.engine)[0]
        self.assertTrue(row['intent_ok'], row['result'])
        self.assertTrue(row['answer_ok'], row['result'])
        self.assertIsNone(row['result']['fallback_reason'])

    def test_forgotten_password_and_blocked_account_receive_different_guidance(self):
        for case_id in ('exp-01', 'exp-06'):
            with self.subTest(case_id=case_id):
                self.assert_case_passes(case_id)

    def test_authenticator_loss_receives_second_factor_guidance(self):
        self.assert_case_passes('exp-05')

    def test_overheating_does_not_receive_network_guidance(self):
        self.assert_case_passes('exp-18')

    def test_empty_tray_and_jammed_page_receive_specific_guidance(self):
        for case_id in ('exp-21', 'exp-22'):
            with self.subTest(case_id=case_id):
                self.assert_case_passes(case_id)

    def test_weak_wireless_signal_receives_signal_guidance(self):
        self.assert_case_passes('exp-07')

    def test_single_portal_failure_receives_service_specific_guidance(self):
        self.assert_case_passes('exp-10')

    def test_wired_connection_failure_receives_external_cable_guidance(self):
        self.assert_case_passes('exp-11')

    def test_network_symptoms_receive_distinct_answers_in_other_wordings(self):
        scenarios = (
            ('O sinal sem fio está fraco perto da mesa', 'intensidade do sinal'),
            ('Somente um portal dá erro, os outros sites funcionam', 'mensagem de erro'),
            ('A conexão cabeada não funciona com o cabo conectado', 'cabo de rede externo'),
        )
        for message, expected in scenarios:
            with self.subTest(message=message):
                result = self.engine.respond(message)
                self.assertEqual(result['intent'], 'rede', result)
                self.assertIn(expected, result['answer'])
                self.assertIsNone(result['fallback_reason'])

    def test_network_expansion_preserves_out_of_scope_rejections(self):
        for case in self.cases.values():
            if case['category'] == 'out_of_scope':
                with self.subTest(case_id=case['id']):
                    row = evaluate([case], self.engine)[0]
                    self.assertEqual(row['verdict'], 'PASS', row['result'])
                    self.assertEqual(row['result']['fallback_reason'], 'low_similarity')

    def test_network_expansion_preserves_all_printer_cases(self):
        for case in self.cases.values():
            if case['expected_intent'] == 'impressora':
                with self.subTest(case_id=case['id']):
                    self.assert_case_passes(case['id'])

    def test_network_vocabulary_does_not_reject_slow_computer(self):
        self.assert_case_passes('exp-17')


if __name__ == '__main__':
    unittest.main()
