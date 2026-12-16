"""Exercise the real HTTP adapter with simulated responses and no network."""
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import httpx

import evaluate
from gemini import Gemini, GeminiError, Usage, usage_summary
from main import build_assistant


class GeminiTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"GEMINI_API_KEY": "test-only"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.requests = []
        self.responses = []

        def handle(request):
            self.requests.append(request)
            return self.responses.pop(0)

        self.api = Gemini(transport=httpx.MockTransport(handle))
        self.addCleanup(self.api.close)

    def add_response(self, data, status=200):
        self.responses.append(httpx.Response(status, json=data))

    def add_index(self):
        self.add_response({"embeddings": [{"values": [1, 0]}] * 20,
                           "usageMetadata": {"promptTokenCount": 200}})

    def add_query(self):
        self.add_response({"embedding": {"values": [1, 0]},
                           "usageMetadata": {"promptTokenCount": 9}})

    def add_generation(self, decision):
        self.add_response({
            "candidates": [{"finishReason": "STOP",
                            "content": {"parts": [{"text": json.dumps(decision)}]}}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 15,
                              "thoughtsTokenCount": 5, "totalTokenCount": 120},
        })

    def test_full_request_and_evidence(self):
        self.add_index()
        self.add_query()
        self.add_generation({"status": "answered", "sources": ["academics.txt#1"]})
        result = build_assistant(self.api).ask("What is the minimum attendance?")
        self.assertEqual(result.status, "answered")
        self.assertIn("75%", result.answer)
        self.assertEqual(len(result.retrieved), 5)
        first, query, generation = self.requests
        self.assertTrue(first.url.path.endswith(":batchEmbedContents"))
        self.assertEqual(len(json.loads(first.content)["requests"]), 20)
        self.assertTrue(query.url.path.endswith(":embedContent"))
        self.assertTrue(generation.url.path.endswith(":generateContent"))
        self.assertEqual(generation.headers["x-goog-api-key"], "test-only")
        self.assertNotIn("test-only", str(generation.url))
        payload = json.loads(generation.content)
        self.assertIn("responseJsonSchema", payload["generationConfig"])
        self.assertNotIn("expected_status", generation.content.decode())
        self.assertEqual(self.api.usage.generation_tokens, 120)
        self.assertEqual(self.api.usage.embedding_tokens, 209)

    def test_no_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with self.assertRaises(GeminiError):
                Gemini()

    def test_quota_error_hides_api_response(self):
        self.add_response({"error": {"message": "secret details"}}, 429)
        with self.assertRaises(GeminiError) as caught:
            self.api.embed_query("Library hours")
        self.assertIn("429", str(caught.exception))
        self.assertNotIn("secret", str(caught.exception))

    def test_truncated_generation_counted_but_rejected(self):
        self.add_response({"candidates": [{"finishReason": "MAX_TOKENS"}],
                           "usageMetadata": {"totalTokenCount": 90}})
        with self.assertRaises(GeminiError):
            self.api.generate("system", "data")
        self.assertEqual(self.api.usage.generation_tokens, 90)

    def test_missing_token_report(self):
        usage = Usage(generation_calls=2)
        usage.record("generation", None)
        usage.record("generation", {"promptTokenCount": 6})
        self.assertIn("unavailable", usage_summary(usage.snapshot()))
        self.assertEqual(usage.generation_reports, 0)
        self.assertEqual(usage.prompt_tokens, 6)

    def test_report_counts_and_token_deltas(self):
        # A deliberately wrong decision must lower the score, even with a valid citation.
        cases = [evaluate.read_cases()[11], evaluate.read_cases()[20], evaluate.read_cases()[38]]
        self.add_index()
        for _ in range(2):
            self.add_query()
            self.add_generation({"status": "answered", "sources": ["academics.txt#1"]})
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            with patch.object(evaluate, "FOLDER", Path(folder)), \
                    patch.object(evaluate, "read_cases", return_value=cases):
                report = evaluate.live_evaluation(self.api)
            self.assertEqual(report["overall"]["passed"], 2)
            self.assertEqual(report["failed_ids"], ["Q21"])
            self.assertEqual(report["total_usage"]["generation_tokens"], 240)
            self.assertEqual(report["total_usage"]["embedding_tokens"], 218)
            self.assertEqual(report["indexing_usage"]["embedding_tokens"], 200)
            self.assertEqual(report["results"][2]["usage"]["embedding_calls"], 0)
            self.assertTrue((Path(folder) / "RESULTS.md").is_file())
            self.assertNotIn("test-only", (Path(folder) / "results.json").read_text())

    def test_failed_run_does_not_replace_full_results(self):
        cases = evaluate.read_cases()[:1]
        self.add_index()
        self.add_response({}, 429)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            path = Path(folder)
            (path / "results.json").write_text("previous report")
            with patch.object(evaluate, "FOLDER", path), \
                    patch.object(evaluate, "read_cases", return_value=cases):
                with self.assertRaises(GeminiError):
                    evaluate.live_evaluation(self.api)
            self.assertEqual((path / "results.json").read_text(), "previous report")
            self.assertTrue((path / "incomplete_results.json").is_file())


    def test_resume_skips_completed_cases_and_retains_usage(self):
        cases = [evaluate.read_cases()[11], evaluate.read_cases()[20]]
        self.add_index()
        self.add_query()
        self.add_generation({"status": "answered", "sources": ["academics.txt#1"]})
        self.add_query()
        self.add_response({}, 429)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            with patch.object(evaluate, "FOLDER", Path(folder)), \
                    patch.object(evaluate, "read_cases", return_value=cases):
                with self.assertRaises(GeminiError):
                    evaluate.live_evaluation(self.api)
                self.add_index()
                self.add_query()
                self.add_generation({"status": "not_found", "sources": []})
                report = evaluate.live_evaluation(self.api, resume=True)
                self.assertEqual(report["overall"]["passed"], 2)
                self.assertEqual(report["total_usage"]["generation_calls"], 3)
                self.assertEqual(report["total_usage"]["generation_reports"], 2)
                self.assertEqual(report["total_usage"]["embedding_tokens"], 427)
                self.assertEqual(report["indexing_usage"]["embedding_tokens"], 400)
                self.assertFalse((Path(folder) / "incomplete_results.json").exists())

    def test_resume_rejects_changed_model(self):
        self.add_index()
        self.add_response({}, 429)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            cases = evaluate.read_cases()[:1]
            with patch.object(evaluate, "FOLDER", Path(folder)), \
                    patch.object(evaluate, "read_cases", return_value=cases):
                with self.assertRaises(GeminiError):
                    evaluate.live_evaluation(self.api)
                self.api.model = "changed"
                with self.assertRaisesRegex(GeminiError, "changed"):
                    evaluate.live_evaluation(self.api, resume=True)

if __name__ == "__main__":
    unittest.main()
