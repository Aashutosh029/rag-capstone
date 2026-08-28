"""
Comprehensive verification test suite for P7 Automatic Local-Generation Fallback.

Tests:
1. "groq" mode: only calls Groq, tags output with 'groq', raises on error without fallback.
2. "local" mode: only calls local Ollama client, tags output with 'local', never calls Groq.
3. "auto" mode (healthy): calls Groq, tags output with 'groq'.
4. "auto" mode (Groq 429 / quota error):
   - Catches Groq 429 / RateLimitError.
   - Automatically fails over to local client for that call.
   - Returns answer tagged with 'local'.
   - Latches failover state so subsequent calls go straight to local without hitting Groq.
5. "auto" mode (subsequent calls after 429):
   - Skips Groq entirely and uses local directly.
6. "auto" mode (non-429 Groq error):
   - Does NOT trigger failover; raises error directly.
7. "auto" mode (both Groq 429 and local fail):
   - Raises CombinedGenerationError with informative message.
8. End-to-end answer_query() integration:
   - Verifies `generation_backend` field is properly populated.
"""

import unittest
from unittest.mock import MagicMock, patch

from src.generate.generator import (
    CombinedGenerationError,
    generate,
    is_failover_active,
    reset_failover_state,
)
from src.generate.groq_client import (
    GroqConnectionError,
    GroqGenerationError,
    GroqRateLimitError,
)
from src.generate.local_client import (
    LocalLLMConnectionError,
    LocalLLMGenerationError,
)
from src.generate.rag_service import answer_query


class TestGenerationFallback(unittest.TestCase):

    def setUp(self):
        reset_failover_state()

    def tearDown(self):
        reset_failover_state()

    # ── 1. GROQ-ONLY MODE ────────────────────────────────────────────────────

    @patch("src.generate.local_client.generate")
    @patch("src.generate.groq_client.generate")
    def test_groq_mode_success(self, mock_groq, mock_local):
        mock_groq.return_value = "Answer from Groq cloud"

        ans, backend = generate("test prompt", backend_override="groq")

        self.assertEqual(ans, "Answer from Groq cloud")
        self.assertEqual(backend, "groq")
        mock_groq.assert_called_once()
        mock_local.assert_not_called()

    @patch("src.generate.local_client.generate")
    @patch("src.generate.groq_client.generate")
    def test_groq_mode_rate_limit_does_not_fallback(self, mock_groq, mock_local):
        mock_groq.side_effect = GroqRateLimitError("Rate limit exceeded 429")

        with self.assertRaises(GroqRateLimitError):
            generate("test prompt", backend_override="groq")

        mock_groq.assert_called_once()
        mock_local.assert_not_called()
        self.assertFalse(is_failover_active())

    # ── 2. LOCAL-ONLY MODE ───────────────────────────────────────────────────

    @patch("src.generate.groq_client.generate")
    @patch("src.generate.local_client.generate")
    def test_local_mode_success(self, mock_local, mock_groq):
        mock_local.return_value = "Answer from local Phi-3"

        ans, backend = generate("test prompt", backend_override="local")

        self.assertEqual(ans, "Answer from local Phi-3")
        self.assertEqual(backend, "local")
        mock_local.assert_called_once()
        mock_groq.assert_not_called()

    @patch("src.generate.groq_client.generate")
    @patch("src.generate.local_client.generate")
    def test_local_mode_failure_raises(self, mock_local, mock_groq):
        mock_local.side_effect = LocalLLMConnectionError("Ollama not running")

        with self.assertRaises(LocalLLMConnectionError):
            generate("test prompt", backend_override="local")

        mock_local.assert_called_once()
        mock_groq.assert_not_called()

    # ── 3. AUTO MODE (NORMAL OPERATION) ──────────────────────────────────────

    @patch("src.generate.local_client.generate")
    @patch("src.generate.groq_client.generate")
    def test_auto_mode_uses_groq_when_healthy(self, mock_groq, mock_local):
        mock_groq.return_value = "Groq cloud normal response"

        ans, backend = generate("test query", backend_override="auto")

        self.assertEqual(ans, "Groq cloud normal response")
        self.assertEqual(backend, "groq")
        mock_groq.assert_called_once()
        mock_local.assert_not_called()
        self.assertFalse(is_failover_active())

    # ── 4. AUTO MODE (FAILOVER ON 429 RATE LIMIT) ────────────────────────────

    @patch("src.generate.local_client.generate")
    @patch("src.generate.groq_client.generate")
    def test_auto_mode_failover_on_groq_429(self, mock_groq, mock_local):
        mock_groq.side_effect = GroqRateLimitError("TPD quota exhausted (429)")
        mock_local.return_value = "Fallback answer from local Phi-3 Mini"

        ans, backend = generate(
            "What is a path parameter?",
            query_summary="path parameter query",
            backend_override="auto",
        )

        self.assertEqual(ans, "Fallback answer from local Phi-3 Mini")
        self.assertEqual(backend, "local")
        mock_groq.assert_called_once()
        mock_local.assert_called_once()
        self.assertTrue(is_failover_active(), "Failover should latch to local mode")

    @patch("src.generate.local_client.generate")
    @patch("src.generate.groq_client.generate")
    def test_auto_mode_failover_latches_for_subsequent_calls(self, mock_groq, mock_local):
        mock_groq.side_effect = GroqRateLimitError("429 rate limit")
        mock_local.side_effect = ["First local answer", "Second local answer"]

        # Call 1: triggers 429 and failover
        ans1, backend1 = generate("Query 1", backend_override="auto")
        self.assertEqual(ans1, "First local answer")
        self.assertEqual(backend1, "local")
        self.assertEqual(mock_groq.call_count, 1)
        self.assertEqual(mock_local.call_count, 1)
        self.assertTrue(is_failover_active())

        # Call 2: should NOT call Groq at all; must go directly to local
        mock_groq.reset_mock()
        mock_local.reset_mock()
        mock_local.return_value = "Second local answer"

        ans2, backend2 = generate("Query 2", backend_override="auto")
        self.assertEqual(ans2, "Second local answer")
        self.assertEqual(backend2, "local")
        mock_groq.assert_not_called()
        mock_local.assert_called_once()

    # ── 5. AUTO MODE (NON-429 ERROR DOES NOT FALLBACK) ───────────────────────

    @patch("src.generate.local_client.generate")
    @patch("src.generate.groq_client.generate")
    def test_auto_mode_non_429_error_raises_without_failover(self, mock_groq, mock_local):
        mock_groq.side_effect = GroqGenerationError("Invalid API key 401", status_code=401)

        with self.assertRaises(GroqGenerationError):
            generate("test query", backend_override="auto")

        mock_groq.assert_called_once()
        mock_local.assert_not_called()
        self.assertFalse(is_failover_active())

    # ── 6. AUTO MODE (BOTH GROQ AND LOCAL FAIL) ──────────────────────────────

    @patch("src.generate.local_client.generate")
    @patch("src.generate.groq_client.generate")
    def test_auto_mode_combined_failure_raises_informative_error(self, mock_groq, mock_local):
        mock_groq.side_effect = GroqRateLimitError("Groq 429 quota hit")
        mock_local.side_effect = LocalLLMConnectionError("Ollama daemon is down")

        with self.assertRaises(CombinedGenerationError) as ctx:
            generate("test query", backend_override="auto")

        err_msg = str(ctx.exception)
        self.assertIn("Groq rate limit exceeded", err_msg)
        self.assertIn("local Ollama generation failed", err_msg)

    # ── 7. INTEGRATION WITH answer_query() ───────────────────────────────────

    @patch("src.generate.rag_service.generate")
    @patch("src.generate.rag_service.hybrid_retrieve")
    @patch("src.generate.rag_service.rerank")
    def test_answer_query_tags_generation_backend(self, mock_rerank, mock_retrieve, mock_gen):
        mock_retrieve.return_value = [{"chunk_id": 1, "chunk_text": "Sample text", "doc_title": "Doc", "filepath": "doc.md"}]
        mock_rerank.return_value = [{"chunk_id": 1, "chunk_text": "Sample text", "doc_title": "Doc", "filepath": "doc.md", "rerank_score": 0.95}]
        mock_gen.return_value = ("Synthesized answer.", "local")

        res = answer_query("What is FastAPI?")

        self.assertIsNone(res["error"])
        self.assertEqual(res["answer"], "Synthesized answer.")
        self.assertEqual(res["generation_backend"], "local")
        self.assertEqual(len(res["sources"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
