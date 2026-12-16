"""Call the Gemini REST API. Keep API keys out of URLs, logs and reports."""
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from dotenv import load_dotenv

from schema import Decision

ROOT = Path(__file__).resolve().parent
BASE = "https://generativelanguage.googleapis.com/v1beta/models/"


class GeminiError(RuntimeError):
    """A message that is safe to display without printing a raw HTTP response."""


@dataclass
class Usage:
    embedding_calls: int = 0
    generation_calls: int = 0
    embedding_reports: int = 0
    generation_reports: int = 0
    embedding_tokens: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    generation_tokens: int = 0

    def record(self, kind, metadata):
        # A missing total is visible through the coverage counters.
        if not metadata:
            return
        if kind == "embedding":
            if "promptTokenCount" in metadata:
                self.embedding_reports += 1
                self.embedding_tokens += metadata["promptTokenCount"]
            return
        self.prompt_tokens += metadata.get("promptTokenCount", 0)
        self.output_tokens += metadata.get("candidatesTokenCount", 0)
        self.thinking_tokens += metadata.get("thoughtsTokenCount", 0)
        if "totalTokenCount" in metadata:
            self.generation_reports += 1
            self.generation_tokens += metadata["totalTokenCount"]

    def snapshot(self):
        return asdict(self)


def usage_summary(usage):
    parts = []
    for kind in ("generation", "embedding"):
        calls = usage[kind + "_calls"]
        reports = usage[kind + "_reports"]
        tokens = usage[kind + "_tokens"] if reports else "unavailable"
        if calls:
            parts.append(f"{kind}: {tokens} tokens ({reports}/{calls} calls reported)")
    return " | ".join(parts) or "No API calls"


class Gemini:
    def __init__(self, transport=None):
        load_dotenv(ROOT / "API.env")
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key or key == "your_api_key_here":
            raise GeminiError("Set GEMINI_API_KEY in API.env before running live.")
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
        self.usage = Usage()
        self.client = httpx.Client(headers={"x-goog-api-key": key}, timeout=45,
                                   transport=transport)

    def _post(self, model, method, body):
        kind = "generation" if method == "generateContent" else "embedding"
        if kind == "generation":
            self.usage.generation_calls += 1
        else:
            self.usage.embedding_calls += 1
        try:
            response = self.client.post(f"{BASE}{model}:{method}", json=body)
        except httpx.RequestError:
            raise GeminiError("Cannot reach Gemini. Check your network and retry.") from None
        if not response.is_success:
            hints = {400: "Check model settings and API key.",
                     401: "Check API.env.", 403: "Check API access and key restrictions.",
                     404: "Check the model names in API.env.",
                     429: "Check your quota or retry later with --delay."}
            hint = hints.get(response.status_code, "Try again later.")
            raise GeminiError(f"{method} HTTP {response.status_code}. {hint}")
        data = response.json()
        self.usage.record(kind, data.get("usageMetadata"))
        return data

    def embed_documents(self, texts):
        # A single batch keeps one separate vector per paragraph.
        requests = []
        for text in texts:
            part = {"text": "title: campus policy | text: " + text}
            requests.append({"model": "models/" + self.embedding_model,
                             "content": {"parts": [part]}})
        data = self._post(self.embedding_model, "batchEmbedContents", {"requests": requests})
        return [embedding["values"] for embedding in data["embeddings"]]

    def embed_query(self, question):
        part = {"text": "task: search result | query: " + question}
        data = self._post(self.embedding_model, "embedContent", {"content": {"parts": [part]}})
        return data["embedding"]["values"]

    def generate(self, system, data):
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": data}]}],
            "generationConfig": {"responseMimeType": "application/json",
                                 "responseJsonSchema": Decision.model_json_schema()},
        }
        response = self._post(self.model, "generateContent", body)
        candidates = response.get("candidates", [])
        if not candidates or candidates[0].get("finishReason") != "STOP":
            raise GeminiError("Gemini did not return a complete decision.")
        parts = candidates[0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))

    def close(self):
        self.client.close()
