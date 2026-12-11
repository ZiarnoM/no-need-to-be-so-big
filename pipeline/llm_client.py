"""Ollama client used by the ShallKnow extractor.

Compared with upstream this version:
  * sends generation options where Ollama expects them (``options``);
  * caps the generated tokens and can force reasoning on/off;
  * has connect/read timeouts and retries;
  * returns a structured result (tokens, finish reason, latency, error) so the
    experiment can log per-call telemetry.

Endpoint configuration (unchanged):
  * ``OLLAMA_URL``   full /api/generate URL (takes precedence);
  * ``ADRES_MODELU`` base URL of the server, ``/api/generate`` is appended;
  * ``TOKEN_MODELU`` optional API key sent as ``X-Api-Key``.
"""
from __future__ import annotations

import hashlib
import os
import re
import time

import requests


class LLMQuery:
    def __init__(self, max_output_tokens: int | None = None, think: str = "auto",
                 timeout: float | None = None, retries: int | None = None,
                 num_ctx: int | None = None):
        base = os.environ.get("ADRES_MODELU", "http://localhost:11434").rstrip("/")
        if base.endswith("/api/generate"):
            base = base[: -len("/api/generate")]
        self.api_url = base + "/api/generate"
        self.api_key = os.environ.get("TOKEN_MODELU")

        self.temperature = float(os.environ.get("LLM_TEMPERATURE", "0"))
        tokens = max_output_tokens
        if tokens is None:
            tokens = os.environ.get("LLM_NUM_PREDICT")
        self.max_output_tokens = int(tokens) if tokens else 0
        self.think = think
        self.timeout = float(timeout or os.environ.get("LLM_TIMEOUT", "1800"))
        self.retries = int(retries or os.environ.get("LLM_RETRIES", "3"))
        ctx = num_ctx if num_ctx is not None else os.environ.get("LLM_NUM_CTX", "8192")
        self.num_ctx = int(ctx) if ctx else 0
        # A finite keep_alive lets Ollama evict one model before the next starts.
        self.keep_alive = os.environ.get("LLM_KEEP_ALIVE", "10m")

    def endpoint(self) -> str:
        return os.environ.get("OLLAMA_URL", self.api_url)

    def remove_thinking_part(self, response: str) -> str:
        """Remove <think>/<reasoning>/<internal> blocks, including unclosed ones."""
        cleaned = re.sub(
            r"(<think>|<reasoning>|<internal>).*?(</think>|</reasoning>|</internal>|$)",
            "",
            response,
            flags=re.DOTALL,
        )
        return cleaned.strip()

    def generate_relationship_prompt(self, entity1: str, entity2: str, page_content: str) -> str:
        prompt = (
            f"Read the content below and write a natural paragraph using only the information that clearly involves both {entity1} and {entity2}. "
            f"Do not include anything unrelated to these two entities. "
            f"Write only in plain, fluent sentences without formatting, lists, subheadings, or commentary. "
            f"Only include clear and direct or indirect facts that connect or describe {entity1} and {entity2}.\n\n"
            f"Do not generate new text, omit information, or use any external knowledge."
            f"Content:\n{page_content}\n\n"
            f"Do not miss or exclude any information that depicts a connection between {entity1} and {entity2}"
            f"Avoid phrases like 'there is no information about' or 'the only mention is'. "
            f"If the provided text does not mention a direct or indirect connection between {entity1} and {entity2} then output 'No Response'. "
        )
        return prompt.strip()

    def build_payload(self, model: str, prompt: str) -> dict:
        options = {"temperature": self.temperature}
        if self.max_output_tokens > 0:
            options["num_predict"] = self.max_output_tokens
        if self.num_ctx > 0:
            options["num_ctx"] = self.num_ctx
        payload = {
            "model": model,
            "keep_alive": self.keep_alive,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        if self.think == "on":
            payload["think"] = True
        elif self.think == "off":
            payload["think"] = False
        return payload

    def query(self, page_content: str, entity1: str, entity2: str, model: str) -> dict:
        prompt = self.generate_relationship_prompt(entity1, entity2, page_content)
        return self.generate(prompt, model)

    def generate(self, prompt: str, model: str) -> dict:
        """Send any prompt; same options, retries and result fields as ``query``."""
        payload = self.build_payload(model, prompt)
        headers = {"X-Api-Key": self.api_key} if self.api_key else {}

        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        started = time.perf_counter()
        last_error = None
        for attempt in range(1, self.retries + 1):
            try:
                response = requests.post(
                    self.endpoint(),
                    json=payload,
                    headers=headers,
                    timeout=(30, self.timeout),
                )
                response.raise_for_status()
                data = response.json()
                raw = data.get("response") or ""
                thinking = data.get("thinking") or ""
                return {
                    "text": self.remove_thinking_part(raw),
                    "raw_text": raw,
                    "thinking": thinking,
                    "prompt": prompt,
                    "prompt_sha256": prompt_sha,
                    "prompt_tokens": data.get("prompt_eval_count"),
                    "generated_tokens": data.get("eval_count"),
                    "done_reason": data.get("done_reason"),
                    "seconds": time.perf_counter() - started,
                    "attempts": attempt,
                    "error": None,
                }
            except Exception as exc:  # requests errors, JSON errors, HTTP errors
                detail = ""
                if isinstance(exc, requests.HTTPError) and exc.response is not None:
                    try:
                        detail = " | " + exc.response.text[:500]
                    except Exception:
                        pass
                last_error = f"{exc}{detail}"
                if attempt < self.retries:
                    time.sleep(2 ** attempt)

        return {
            "text": "",
            "raw_text": "",
            "thinking": "",
            "prompt": prompt,
            "prompt_sha256": prompt_sha,
            "prompt_tokens": None,
            "generated_tokens": None,
            "done_reason": None,
            "seconds": time.perf_counter() - started,
            "attempts": self.retries,
            "error": last_error,
        }

    # Backwards-compatible wrapper: the upstream extractor used a string.
    def get_response_from_api_call(self, page_content: str, entity1: str, entity2: str, model: str) -> str:
        return self.query(page_content, entity1, entity2, model)["text"]
