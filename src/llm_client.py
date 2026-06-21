from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_MAX_OUTPUT_TOKENS = 300


@dataclass
class LLMResponse:
    raw_text: str
    total_tokens: int
    model: str


def load_env_file(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_model(model: str | None = None) -> str:
    return (
        model
        or os.getenv("WHO_WHEN_MODEL")
        or os.getenv("OPENAI_MODEL")
        or DEFAULT_MODEL
    )


def _usage_total_tokens(usage: Any) -> int:
    if usage is None:
        return 0

    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    if input_tokens is not None and output_tokens is not None:
        return int(input_tokens) + int(output_tokens)

    total_tokens = getattr(usage, "total_tokens", None)
    if total_tokens is not None:
        return int(total_tokens)

    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    if prompt_tokens is not None and completion_tokens is not None:
        return int(prompt_tokens) + int(completion_tokens)

    return 0


def _response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text)

    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                chunks.append(str(text))
    return "\n".join(chunks)


def send_prompt(
    prompt: str,
    *,
    model: str | None = None,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    temperature: float = 0.0,
    env_path: str | Path = ".env",
) -> LLMResponse:
    """Send one prompt and return raw response text plus input+output tokens."""
    load_env_file(env_path)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is not installed.") from exc

    selected_model = get_model(model)
    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=selected_model,
        input=prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        store=False,
    )
    return LLMResponse(
        raw_text=_response_text(response),
        total_tokens=_usage_total_tokens(getattr(response, "usage", None)),
        model=selected_model,
    )


@dataclass
class LLMClient:
    model: str | None = None
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    temperature: float = 0.0
    env_path: str | Path = ".env"

    def complete(self, prompt: str) -> LLMResponse:
        return send_prompt(
            prompt,
            model=self.model,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
            env_path=self.env_path,
        )
