"""OpenAI-compatible LLM client wrapper for OpenRouter and DeepSeek."""

from __future__ import annotations

import json
import re
import threading
from typing import Any, TypeVar

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .config import RuntimeConfig, provider_base_url
from .exceptions import AgentValidationError, LLMProviderError

T = TypeVar("T", bound=BaseModel)


def build_client(config: RuntimeConfig) -> OpenAI:
    """Build an OpenAI-compatible client for the selected provider."""
    headers: dict[str, str] = {}
    if config.provider == "OpenRouter":
        headers = {
            "HTTP-Referer": "http://localhost:8501",
            "X-OpenRouter-Title": "Academic Paper Summarizer Agent",
        }

    return OpenAI(
        api_key=config.api_key,
        base_url=provider_base_url(config.provider),
        default_headers=headers or None,
        timeout=300,  # 5 minutes — large payloads (Targeted Extraction) need more time
        max_retries=0,  # retries are handled explicitly by tenacity below
    )


def _strip_markdown_fences(content: str) -> str:
    """Remove common markdown fences before parsing model output."""
    content = content.strip()
    content = re.sub(r"^```(?:json|markdown|md)?\s*", "", content, flags=re.I)
    content = re.sub(r"\s*```$", "", content)
    return content.strip()


def _extract_first_json_object(content: str) -> dict[str, Any]:
    """Parse the first JSON object from an LLM response.

    Some models add a short preface, markdown fence, or trailing explanation even
    when asked for JSON. This function first tries full JSON parsing, then scans
    for the first decodable JSON object using json.JSONDecoder.raw_decode.
    """
    if not content or not content.strip():
        raise AgentValidationError("The model response was empty.")

    cleaned = _strip_markdown_fences(content)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        raise AgentValidationError("The model returned JSON, but the root value is not an object.")
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[index:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    preview = cleaned[:900].replace("\n", " ")
    raise AgentValidationError(
        "The model response did not contain a valid JSON object. "
        f"Response preview: {preview}"
    )


def _shorten(text: str, limit: int = 3500) -> str:
    """Shorten text before re-sending it to the model for JSON repair."""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n[TRUNCATED FOR JSON REPAIR]"


class LLMClient:
    """Thin wrapper around an OpenAI-compatible chat completion client."""

    def __init__(self, config: RuntimeConfig):
        config.validate()
        self.config = config
        self.client = build_client(config)
        self._usage_records: list[dict[str, Any]] = []
        self._usage_lock = threading.Lock()

    def _record_usage(self, agent_name: str, usage: Any) -> None:
        """Thread-safe recording of token usage from an API response."""
        if usage is None:
            return
        record = {
            "agent": agent_name,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage, "total_tokens", 0) or 0,
        }
        with self._usage_lock:
            self._usage_records.append(record)

    @property
    def usage_summary(self) -> dict[str, Any]:
        """Return accumulated token usage across all agent calls."""
        with self._usage_lock:
            records = list(self._usage_records)
        total_prompt = sum(r["prompt_tokens"] for r in records)
        total_completion = sum(r["completion_tokens"] for r in records)
        return {
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_tokens": total_prompt + total_completion,
            "per_agent": records,
        }

    @retry(
        retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError)),
        wait=wait_exponential(multiplier=2, min=3, max=30),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _create_chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        use_json_mode: bool | None = None,
        max_tokens: int | None = None,
        agent_name: str = "unknown",
    ) -> str:
        effective_json_mode = self.config.use_json_mode if use_json_mode is None else use_json_mode
        effective_max_tokens = max_tokens or getattr(self.config, "max_output_tokens", 6000)

        kwargs: dict[str, Any] = {
            "model": self.config.model.strip(),
            "temperature": self.config.temperature,
            "messages": messages,
            "max_tokens": effective_max_tokens,
        }

        if effective_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self.client.chat.completions.create(**kwargs)
        except (APIConnectionError, APITimeoutError, RateLimitError):
            raise
        except APIError as exc:
            raise LLMProviderError(
                f"{self.config.provider} returned an API error for model '{self.config.model}'. Detail: {exc}"
            ) from exc
        except Exception as exc:
            raise LLMProviderError(
                f"Unexpected error while calling {self.config.provider} model '{self.config.model}'. Detail: {exc}"
            ) from exc

        if not response.choices:
            raise LLMProviderError("The provider returned no choices.")

        content = response.choices[0].message.content
        self._record_usage(agent_name, getattr(response, "usage", None))
        if not content or not content.strip():
            raise LLMProviderError("The model returned an empty response.")

        return content

    def run_text_agent(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> str:
        """Run an agent that is expected to return normal text/Markdown.

        This is used for the final synthesis step. The extraction agents still
        use strict JSON validation, but the final report is more reliable as
        plain Markdown because many models prefer to answer that task directly.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            return _strip_markdown_fences(
                self._create_chat_completion(messages, use_json_mode=False, max_tokens=max_tokens, agent_name=agent_name)
            )
        except (APIConnectionError, APITimeoutError, RateLimitError) as exc:
            raise LLMProviderError(
                f"Network/rate-limit problem while running {agent_name}. Detail: {exc}"
            ) from exc

    def _repair_json_response(
        self,
        *,
        agent_name: str,
        original_messages: list[dict[str, str]],
        invalid_response: str,
        schema: type[T],
    ) -> T:
        """Ask the same model once to convert its invalid output into valid JSON.

        This is intentionally a single repair attempt to avoid uncontrolled cost.
        It is most useful when provider JSON mode is disabled or the selected
        model adds prose around the JSON object.
        """
        repair_messages = original_messages + [
            {
                "role": "assistant",
                "content": _shorten(invalid_response),
            },
            {
                "role": "user",
                "content": (
                    "Your previous answer was not a valid JSON object. "
                    "Rewrite the same information as ONE valid JSON object only. "
                    "Do not include markdown fences, explanations, bullets, or text outside JSON."
                ),
            },
        ]

        raw = self._create_chat_completion(repair_messages, agent_name=f"{agent_name} (repair)")
        parsed = _extract_first_json_object(raw)
        try:
            return schema.model_validate(parsed)
        except ValidationError as exc:
            raise AgentValidationError(
                f"{agent_name} returned repaired JSON but it still did not match the expected schema. "
                f"Detail: {exc}"
            ) from exc

    def run_json_agent(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        max_tokens: int | None = None,
    ) -> T:
        """Run an agent and validate the JSON response against a Pydantic schema."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            raw = self._create_chat_completion(messages, max_tokens=max_tokens, agent_name=agent_name)
            try:
                parsed = _extract_first_json_object(raw)
                return schema.model_validate(parsed)
            except (AgentValidationError, ValidationError):
                # One controlled repair attempt. This catches the common case
                # where JSON mode is disabled and the model replies with prose.
                return self._repair_json_response(
                    agent_name=agent_name,
                    original_messages=messages,
                    invalid_response=raw,
                    schema=schema,
                )
        except ValidationError as exc:
            raise AgentValidationError(
                f"{agent_name} returned JSON but it did not match the expected schema. Detail: {exc}"
            ) from exc
        except AgentValidationError:
            raise
        except (APIConnectionError, APITimeoutError, RateLimitError) as exc:
            raise LLMProviderError(
                f"Network/rate-limit problem while running {agent_name}. Detail: {exc}"
            ) from exc

    @retry(
        retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError)),
        wait=wait_exponential(multiplier=2, min=3, max=30),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate semantic embeddings for a list of texts.

        This works for any provider exposed through the OpenAI-compatible
        embeddings endpoint configured in ``provider_base_url``. That includes
        OpenRouter embedding models when ``provider=OpenRouter`` and the model
        slug is an embeddings-capable OpenRouter model, for example
        ``openai/text-embedding-3-large``.
        """
        if not texts:
            return []

        model_name = self.config.model.strip()
        if not model_name:
            raise LLMProviderError("Embedding model ID is required.")

        try:
            response = self.client.embeddings.create(
                input=texts,
                model=model_name,
            )
            ordered = sorted(response.data, key=lambda item: getattr(item, "index", 0))
            vectors = [data.embedding for data in ordered]
            if len(vectors) != len(texts):
                raise LLMProviderError(
                    f"Embedding response count mismatch: expected {len(texts)}, got {len(vectors)}."
                )
            return vectors
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(
                f"Failed to generate embeddings using {self.config.provider} model '{model_name}'. Detail: {exc}"
            ) from exc
