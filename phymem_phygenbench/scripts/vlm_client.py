#!/usr/bin/env python3
"""Unified VLM client for OpenAI-compatible VLM evaluation calls."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o"
DEFAULT_OPENAI_MODEL = "gpt-4o"
DEFAULT_KIMI_BASE_URL = "https://api.moonshot.ai/v1"
DEFAULT_KIMI_MODEL = "kimi-k2.6"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_KIMI_CODING_BASE_URL = "https://api.kimi.com/coding/"
DEFAULT_KIMI_CODING_MODEL = "kimi-k2.6"


@dataclass
class VLMConfig:
    provider: str = "openrouter"
    model: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    base_url: str | None = None
    app_name: str = "PhyGenBench-SA-Eval"
    app_url: str = "https://openrouter.ai"
    temperature: float = 0.0
    max_tokens: int = 800
    max_retries: int = 3
    retry_delay_sec: float = 2.0


def encode_image_path(image_path: str | Path) -> str:
    image_path = str(image_path)
    with open(image_path, "rb") as handle:
        return base64.b64encode(handle.read()).decode("utf-8")


def parse_json_response(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        return json.loads(match.group(0))

    raise ValueError("Failed to parse JSON object from model response")


def coerce_score_fields(parsed: dict[str, Any]) -> dict[str, Any]:
    if "score" in parsed and not isinstance(parsed.get("score"), int):
        try:
            parsed["score"] = int(parsed["score"])
        except Exception:
            match = re.search(r"\b([0-3])\b", str(parsed["score"]))
            if match:
                parsed["score"] = int(match.group(1))
    return parsed


class ChatCompletionVLM:
    """OpenAI-compatible chat completion wrapper for vision prompts."""

    def __init__(self, config: VLMConfig):
        self.config = config
        self._client = None

    def _resolve_api_key(self) -> str:
        if self.config.api_key:
            return self.config.api_key
        if self.config.api_key_env:
            api_key = os.environ.get(self.config.api_key_env)
            if api_key:
                return api_key
        if self.config.provider == "openrouter":
            api_key = os.environ.get("OPENROUTER_API_KEY")
            if api_key:
                return api_key
        if self.config.provider == "kimi":
            api_key = os.environ.get("MOONSHOT_API_KEY")
            if api_key:
                return api_key
        if self.config.provider == "custom":
            api_key = os.environ.get("VLM_API_KEY")
            if api_key:
                return api_key
        if self.config.provider == "kimi_coding":
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if api_key:
                return api_key
        if self.config.provider == "anthropic":
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if api_key:
                return api_key
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            return api_key
        raise RuntimeError(
            "No API key found. Set one of: "
            f"{self.config.api_key_env or '<custom env>'}, OPENROUTER_API_KEY, "
            "MOONSHOT_API_KEY, VLM_API_KEY, OPENAI_API_KEY."
        )

    def _resolve_model(self) -> str:
        if self.config.model:
            return self.config.model
        if self.config.provider == "openrouter":
            return DEFAULT_OPENROUTER_MODEL
        if self.config.provider == "kimi":
            return DEFAULT_KIMI_MODEL
        if self.config.provider == "kimi_coding":
            return DEFAULT_KIMI_CODING_MODEL
        return DEFAULT_OPENAI_MODEL

    def _resolve_base_url(self) -> str | None:
        if self.config.base_url:
            return self.config.base_url
        if self.config.provider == "openrouter":
            return DEFAULT_OPENROUTER_BASE_URL
        if self.config.provider == "kimi":
            return DEFAULT_KIMI_BASE_URL
        if self.config.provider == "custom":
            return os.environ.get("VLM_BASE_URL")
        if self.config.provider == "kimi_coding":
            return DEFAULT_KIMI_CODING_BASE_URL
        return None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            kwargs: dict[str, Any] = {
                "api_key": self._resolve_api_key(),
            }
            base_url = self._resolve_base_url()
            if base_url:
                kwargs["base_url"] = base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def build_content(self, prompt_text: str, image_paths: Iterable[str | Path]) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for image_path in image_paths:
            encoded = encode_image_path(image_path)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                }
            )
        return content

    def _build_anthropic_content(self, prompt_text: str, image_paths: Iterable[str | Path]) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        for image_path in image_paths:
            image_path = Path(image_path)
            encoded = encode_image_path(image_path)
            media_type = mimetypes.guess_type(str(image_path))[0] or "image/jpeg"
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": encoded,
                    },
                }
            )
        content.append({"type": "text", "text": prompt_text})
        return content

    def _request_text_anthropic(self, prompt_text: str, image_paths: Iterable[str | Path]) -> tuple[str, str]:
        model = self._resolve_model()
        base_url = self._resolve_base_url()
        if not base_url:
            raise RuntimeError("Anthropic-compatible provider requires a base_url")

        url = base_url.rstrip("/") + "/v1/messages"
        payload = {
            "model": model,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "messages": [
                {
                    "role": "user",
                    "content": self._build_anthropic_content(prompt_text, image_paths),
                }
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "content-type": "application/json",
                "x-api-key": self._resolve_api_key(),
                "anthropic-version": DEFAULT_ANTHROPIC_VERSION,
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        texts = []
        for block in body.get("content", []):
            if block.get("type") == "text":
                texts.append(block.get("text", ""))
        return model, "\n".join(texts).strip()

    def _request_text(self, prompt_text: str, image_paths: Iterable[str | Path]) -> tuple[str, str]:
        if self.config.provider in {"anthropic", "kimi_coding"}:
            return self._request_text_anthropic(prompt_text, image_paths)

        client = self._get_client()
        model = self._resolve_model()
        extra_headers: dict[str, str] = {}
        if self.config.provider == "openrouter":
            extra_headers["HTTP-Referer"] = self.config.app_url
            extra_headers["X-Title"] = self.config.app_name

        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": self.build_content(prompt_text, image_paths)}],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            extra_headers=extra_headers or None,
        )
        raw_text = response.choices[0].message.content or ""
        return model, raw_text

    def _repair_json(self, raw_text: str, image_paths: Iterable[str | Path]) -> dict[str, Any]:
        repair_prompt = f"""Convert the following model output into a single valid JSON object only.

Rules:
- Return JSON only, no markdown fences.
- Preserve the original meaning.
- If there is a score, normalize it to an integer 0-3.
- If fields are missing, infer only from the text below.

Original output:
{raw_text}
"""
        _, repaired_text = self._request_text(repair_prompt, image_paths)
        return parse_json_response(repaired_text)

    def complete_json(self, prompt_text: str, image_paths: Iterable[str | Path]) -> dict[str, Any]:
        last_error: Exception | None = None
        last_raw_text = ""
        model = self._resolve_model()

        for attempt in range(1, self.config.max_retries + 1):
            try:
                model, raw_text = self._request_text(prompt_text, image_paths)
                last_raw_text = raw_text
                try:
                    parsed = parse_json_response(raw_text)
                except Exception:
                    parsed = self._repair_json(raw_text, image_paths)
                parsed = coerce_score_fields(parsed)
                return {
                    "provider": self.config.provider,
                    "model": model,
                    "attempt": attempt,
                    "raw_response": raw_text,
                    "parsed": parsed,
                }
            except Exception as exc:
                last_error = exc
                if attempt < self.config.max_retries:
                    time.sleep(self.config.retry_delay_sec * attempt)

        raise RuntimeError(
            f"VLM JSON completion failed after {self.config.max_retries} attempts: {last_error}. "
            f"Last raw response snippet: {last_raw_text[:300]!r}"
        )
