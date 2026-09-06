"""Unit tests for the Groq-only generation dispatcher."""

import unittest
from unittest.mock import patch

from src.generate.generator import generate
from src.generate.groq_client import GroqRateLimitError


class TestGroqGeneration(unittest.TestCase):
    @patch("src.generate.groq_client.generate")
    def test_generate_returns_groq_backend(self, mock_groq):
        mock_groq.return_value = "Answer from Groq"

        answer, backend = generate("test prompt")

        self.assertEqual(answer, "Answer from Groq")
        self.assertEqual(backend, "groq")
        mock_groq.assert_called_once_with(
            "test prompt", system=None, temperature=0.1
        )

    @patch("src.generate.groq_client.generate")
    def test_groq_errors_are_propagated_without_fallback(self, mock_groq):
        mock_groq.side_effect = GroqRateLimitError("quota exhausted")

        with self.assertRaises(GroqRateLimitError):
            generate("test prompt")

        mock_groq.assert_called_once()

    def test_non_groq_backend_override_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Only the Groq generation backend"):
            generate("test prompt", backend_override="local")


if __name__ == "__main__":
    unittest.main(verbosity=2)
