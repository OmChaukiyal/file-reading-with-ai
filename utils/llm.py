"""
Gemini LLM Integration Module for RAG-based Document Q&A application.

Uses Google's Interactions API (POST /v1beta/interactions) over plain REST,
so it works with any Google AI Studio API key — including new accounts that
can no longer use the older 2.x chat-completion models.

Handles prompt management, context formatting, answer generation (with a
model-retry fallback), API key validation, and source citation formatting.
"""

import json
import logging
import urllib.error
import urllib.request
from typing import Any, Dict, Generator, List, Optional

import config

logger = logging.getLogger(__name__)

INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
API_REVISION = "2026-05-20"

RAG_PROMPT_TEMPLATE = """You are a helpful document Q&A assistant. Answer the user's question based ONLY on the provided context from their uploaded documents.

Rules:
1. Answer ONLY using information found in the context below.
2. If the context does not contain enough information to answer, say: "I don't have enough information in the uploaded documents to answer this question."
3. Always cite your sources using the format [Source: filename, Page X] at the end of relevant sentences.
4. Be concise but thorough.
5. If multiple documents contain relevant information, synthesize the answer and cite all sources.
6. Do NOT make up information or use knowledge outside of the provided context.

Context from uploaded documents:
---
{context}
---

User's Question: {question}

Answer:"""

# Fallback model candidates tried when the configured model is unavailable.
PREFERRED_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.1-pro-preview",
    "gemini-3-flash",
]


def _ascii(text: Any) -> str:
    return str(text).encode("ascii", "replace").decode("ascii")


def list_gemini_models(api_key: str, timeout: int = 30) -> list[str]:
    """Fetch available Gemini model names for the given Google AI Studio API key.

    Returns:
        list[str]: Model names like "gemini-3.5-flash" (without the "models/" prefix),
                   newest-first where possible.
    """
    req = urllib.request.Request(MODELS_URL, headers={"x-goog-api-key": api_key})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.load(resp)

    models: list[str] = []
    for m in payload.get("models", []):
        name = (m.get("name") or "").replace("models/", "")
        methods = m.get("supportedGenerationMethods", [])
        if name.startswith("gemini-") and "generateContent" in methods:
            models.append(name)

    def sort_key(name: str) -> tuple:
        return (name.count("-"), name)
    models.sort(key=sort_key)
    return models


class OpenAILLM:
    """
    Gemini LLM wrapper (Interactions API) for RAG-based document Q&A.

    Kept the name 'OpenAILLM' for backward compatibility with the rest of the
    app; it now talks to Gemini directly via REST.
    """

    def __init__(self, api_key: str, model_name: str = "gemini-3.5-flash",
                 base_url: str | None = None) -> None:
        """Initialize the LLM client.

        Args:
            api_key (str): Google AI Studio API key.
            model_name (str): Gemini model identifier.
            base_url (str | None): Unused; kept for compatibility.
        """
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url

    # ── Low-level request helpers ──────────────────────────────────────
    def _post(self, payload: dict, timeout: int = 60) -> dict:
        """POST to the Interactions API and return the parsed JSON response."""
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            INTERACTIONS_URL,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
                "Api-Revision": API_REVISION,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            raw = e.read()
            detail = ""
            try:
                err = json.loads(raw)
                detail = _ascii(err.get("error", {}).get("message", "") or err)
            except Exception:
                detail = _ascii(raw[:500])
            raise RuntimeError(f"HTTP {e.code}: {detail}") from e

    def _create_interaction(self, prompt: str) -> dict:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": prompt,
        }
        return self._post(payload)

    @staticmethod
    def _extract_text(interaction: dict) -> str:
        """Pull the final model text out of an Interaction's steps timeline."""
        steps = interaction.get("steps") or []
        parts: list[str] = []
        for step in steps:
            if step.get("type") == "model_output":
                for item in step.get("content") or []:
                    if item.get("type") == "text" and item.get("text"):
                        parts.append(item["text"])
        return "".join(parts)

    # ── Model availability helpers ─────────────────────────────────────
    @staticmethod
    def _model_unavailable_error(e: Exception) -> bool:
        msg = str(e)
        return "404" in msg and ("no longer available" in msg.lower() or "model" in msg.lower())

    def _resolve_available_model(self) -> str | None:
        """Return a usable model name from this account's live model list."""
        try:
            names = list_gemini_models(self.api_key, timeout=20)
        except Exception as err:
            logger.warning("Model discovery failed: %s", _ascii(err))
            names = []
        preferred = next((m for m in PREFERRED_MODELS if m in names), None)
        return preferred or (names[0] if names else None)

    def _candidates(self) -> list[str]:
        candidates = [self.model_name]
        fallback = self._resolve_available_model()
        if fallback and fallback != self.model_name:
            candidates.append(fallback)
        return candidates

    # ── Public API ─────────────────────────────────────────────────────
    def _format_context(self, context_chunks: List[Dict[str, Any]]) -> str:
        formatted = []
        for chunk in context_chunks:
            source = chunk.get("source", "Unknown")
            page = chunk.get("page", "N/A")
            text = chunk.get("text", "").strip()
            formatted.append(f"[Source: {source}, Page {page}]\n{text}")
        return "\n\n".join(formatted)

    def generate_answer(self, question: str, context_chunks: List[Dict[str, Any]]) -> str:
        """Generate a RAG answer for the given question and context chunks."""
        context_str = self._format_context(context_chunks)
        prompt = RAG_PROMPT_TEMPLATE.format(context=context_str, question=question)

        last_error: Exception | None = None
        for model in self._candidates():
            original = self.model_name
            self.model_name = model
            try:
                interaction = self._create_interaction(prompt)
                return self._extract_text(interaction)
            except Exception as e:
                last_error = e
                if self._model_unavailable_error(e):
                    logger.info("Model '%s' unavailable; trying next", model)
                    continue
                break
            finally:
                self.model_name = original

        safe = _ascii(last_error) if last_error else "unknown"
        logger.error("Error generating answer from Gemini API: %s", safe)
        raise RuntimeError(f"Gemini API generation error: {safe}") from last_error

    def generate_answer_stream(
        self, question: str, context_chunks: List[Dict[str, Any]],
        temperature: float = 0.3,
    ) -> Generator[str, None, None]:
        """Generate the answer, yielding it in chunks for a streaming UI.

        The Interactions API is consumed in one request here; text is split
        into short chunks so the app's streaming placeholder still animates.
        """
        context_str = self._format_context(context_chunks)
        prompt = RAG_PROMPT_TEMPLATE.format(context=context_str, question=question)

        last_error: Exception | None = None
        for model in self._candidates():
            original = self.model_name
            self.model_name = model
            try:
                interaction = self._create_interaction(prompt)
                text = self._extract_text(interaction)
                if not text:
                    text = "No response received from Gemini."
                for i in range(0, len(text), 180):
                    yield text[i:i + 180]
                return
            except Exception as e:
                last_error = e
                if self._model_unavailable_error(e):
                    logger.info("Model '%s' unavailable; trying next", model)
                    continue
                break
            finally:
                self.model_name = original

        safe = _ascii(last_error) if last_error else "unknown"
        logger.error("Error streaming answer from Gemini API: %s", safe)
        raise RuntimeError(f"Gemini API streaming error: {safe}") from last_error

    def validate_api_key(self) -> tuple[bool, str]:
        """Validate the API key by sending a lightweight test request."""
        try:
            last_error: Exception | None = None
            for model in self._candidates():
                original = self.model_name
                self.model_name = model
                try:
                    interaction = self._create_interaction("Say OK")
                    text = self._extract_text(interaction)
                    if text:
                        return True, ""
                    return False, "No response received from Gemini API."
                except Exception as e:
                    last_error = e
                    if self._model_unavailable_error(e):
                        logger.info("Validation model '%s' unavailable; trying next", model)
                        continue
                    raise
                finally:
                    self.model_name = original
            raise last_error  # type: ignore[misc]
        except Exception as e:
            import traceback
            parts = [f"{type(e).__module__}.{type(e).__name__}: {e}"]
            if isinstance(e, UnicodeEncodeError):
                parts.append(f"object={e.object!r} start={e.start} end={e.end} reason={e.reason}")
            cause = e.__cause__ or e.__context__
            if cause is not None:
                parts.append(f"cause: {type(cause).__name__}: {cause}")
            parts.append("traceback:\n" + traceback.format_exc()[:1500])
            error_msg = ("\n".join(parts)).encode("ascii", "replace").decode("ascii")
            logger.error("API key validation failed: %s", error_msg)
            if "401" in error_msg or "invalid_api_key" in error_msg.lower():
                return False, "Invalid API key. Please check your key at https://aistudio.google.com/apikey"
            elif "429" in error_msg or "rate_limit" in error_msg.lower():
                return False, "Rate limit exceeded. Please wait a moment and try again."
            elif "insufficient_quota" in error_msg.lower() or "billing" in error_msg.lower():
                return False, "Insufficient quota. Check your usage at https://aistudio.google.com/usage"
            elif "model_not_found" in error_msg.lower() or "404" in error_msg:
                return False, (f"Model '{self.model_name}' not found on this account. "
                               f"Try another model in Settings, or check: {error_msg}")
            else:
                return False, f"Validation error: {error_msg}"


def format_sources_for_display(
    context_chunks: List[Dict[str, Any]], distances: List[float]
) -> List[Dict[str, Any]]:
    """
    Format source context chunks and similarity scores for display.

    Args:
        context_chunks (List[Dict[str, Any]]): List of context chunk dicts.
        distances (List[float]): Corresponding vector distance scores.

    Returns:
        List[Dict[str, Any]]: Formatted sources sorted by relevance_score descending.
            Each dictionary contains: source, page, text_preview, relevance_score.
    """
    formatted_sources = []

    for i, chunk in enumerate(context_chunks):
        distance = distances[i] if i < len(distances) else 0.0
        # Calculate relevance score as percentage: (1 - distance) * 100
        relevance_score = round(max(0.0, (1.0 - float(distance))) * 100, 2)

        text = chunk.get("text", "")
        text_preview = text[:200]

        formatted_sources.append({
            "source": chunk.get("source", "Unknown"),
            "page": chunk.get("page", "N/A"),
            "text_preview": text_preview,
            "relevance_score": relevance_score,
        })

    formatted_sources.sort(key=lambda s: s["relevance_score"], reverse=True)
    return formatted_sources
