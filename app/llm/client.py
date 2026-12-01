"""Instructor-patched multimodal LLM client for Ollama (JSON mode), Anthropic Claude, and OpenAI."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

import httpx
import instructor
from pydantic import BaseModel

from app.config import settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMClientManager:
    """Factory and caller for Instructor-wrapped Vision LLMs with automatic provider detection."""

    def __init__(self, provider: Optional[str] = None) -> None:
        self._provider_override = provider.lower() if provider else None

    @property
    def configured_provider(self) -> str:
        return (self._provider_override or settings.doc_intel_llm_provider).lower()

    def _is_ollama_available(self) -> bool:
        try:
            resp = httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=0.5)
            return resp.status_code == 200
        except Exception:
            return False

    def resolve_provider(self) -> str:
        """Resolve which LLM backend to use ('groq', 'ollama', 'anthropic', 'openai', or 'heuristic')."""
        configured = self.configured_provider
        if configured in {"groq", "ollama", "anthropic", "openai", "heuristic"}:
            return configured

        if settings.groq_api_key:
            return "groq"
        if settings.anthropic_api_key:
            return "anthropic"
        if settings.openai_api_key:
            return "openai"
        if self._is_ollama_available():
            return "ollama"
        return "heuristic"

    def active_model(self) -> str:
        """Return the active model name for the resolved LLM provider."""
        provider = self.resolve_provider()
        if provider == "groq":
            return settings.groq_model
        if provider == "anthropic":
            return settings.anthropic_model
        if provider == "openai":
            return settings.openai_model
        if provider == "ollama":
            return settings.ollama_model
        return "local-deterministic-fallback"

    def get_instructor_client(self, provider: Optional[str] = None) -> Tuple[Any, str, str]:
        """Return (instructor_client, provider_name, model_name)."""
        active = provider or self.resolve_provider()

        if active == "groq":
            from openai import OpenAI

            raw_client = OpenAI(
                base_url=settings.groq_base_url.rstrip("/"),
                api_key=settings.groq_api_key,
            )
            client = instructor.from_openai(raw_client, mode=instructor.Mode.JSON)
            return client, "groq", settings.groq_model

        if active == "ollama":
            from openai import OpenAI

            raw_client = OpenAI(
                base_url=f"{settings.ollama_base_url.rstrip('/')}/v1",
                api_key="ollama",
            )
            # Patch OpenAI-compatible Ollama client for strict JSON schema mode
            client = instructor.from_openai(raw_client, mode=instructor.Mode.JSON)
            return client, "ollama", settings.ollama_model

        if active == "anthropic":
            from anthropic import Anthropic

            raw_client = Anthropic(api_key=settings.anthropic_api_key)
            client = instructor.from_anthropic(raw_client, mode=instructor.Mode.ANTHROPIC_JSON)
            return client, "anthropic", settings.anthropic_model

        if active == "openai":
            from openai import OpenAI

            raw_client = OpenAI(api_key=settings.openai_api_key)
            client = instructor.from_openai(raw_client, mode=instructor.Mode.TOOLS)
            return client, "openai", settings.openai_model

        raise RuntimeError("No live LLM provider configured; using deterministic heuristic mode.")

    @staticmethod
    def build_multimodal_messages(
        system_prompt: str,
        user_prompt: str,
        images_b64: Optional[List[str]] = None,
        provider: str = "ollama",
    ) -> List[Dict[str, Any]]:
        """Build multimodal messages compatible with Ollama Qwen-VL, OpenAI Vision, and Claude."""
        content_blocks: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]

        for b64 in (images_b64 or [])[:2]:
            if provider == "anthropic":
                content_blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": b64,
                        },
                    }
                )
            else:
                content_blocks.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                )

        if provider == "anthropic":
            return [{"role": "user", "content": content_blocks}]

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_blocks},
        ]

    def create_structured(
        self,
        response_model: Type[T],
        system_prompt: str,
        user_prompt: str,
        images_b64: Optional[List[str]] = None,
        max_retries: Optional[int] = None,
        provider_override: Optional[str] = None,
    ) -> Tuple[T, Any]:
        """Execute structured extraction via Instructor and return (model_instance, raw_completion)."""
        client, provider, model_name = self.get_instructor_client(provider_override)
        messages = self.build_multimodal_messages(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images_b64=images_b64,
            provider=provider,
        )
        retries = max_retries if max_retries is not None else settings.doc_intel_max_retries

        kwargs: Dict[str, Any] = {
            "model": model_name,
            "response_model": response_model,
            "messages": messages,
            "max_retries": retries,
        }
        if provider == "anthropic":
            kwargs["system"] = system_prompt
            kwargs["max_tokens"] = 4096
        elif provider == "openai":
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 1

        parsed, completion = client.chat.completions.create_with_completion(**kwargs)
        return parsed, completion
