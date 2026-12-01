"""Shared pytest fixtures keeping tests deterministic regardless of local .env keys."""

from __future__ import annotations

import pytest

from app.config import settings


@pytest.fixture(autouse=True)
def _isolate_llm_settings():
    """Ensure test suite does not depend on live external API keys stored in .env."""
    snapshot = (
        settings.doc_intel_llm_provider,
        settings.groq_api_key,
        settings.anthropic_api_key,
        settings.openai_api_key,
    )
    settings.doc_intel_llm_provider = "heuristic"
    settings.groq_api_key = ""
    settings.anthropic_api_key = ""
    settings.openai_api_key = ""
    try:
        yield
    finally:
        (
            settings.doc_intel_llm_provider,
            settings.groq_api_key,
            settings.anthropic_api_key,
            settings.openai_api_key,
        ) = snapshot
