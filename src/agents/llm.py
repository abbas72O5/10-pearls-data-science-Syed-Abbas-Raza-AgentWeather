"""Groq generation with deterministic fallback and Feature Store call logging."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any, TypeVar

from .. import config
from ..store.hopsworks_client import (
    get_agent_call_logs_feature_group,
    insert_agent_call_log,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _response_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        pieces = [
            item.get("text", "")
            for item in content
            if isinstance(item, Mapping) and isinstance(item.get("text"), str)
        ]
        text = "\n".join(piece for piece in pieces if piece).strip()
        if text:
            return text
    raise ValueError("Groq returned an empty or unsupported response")


def generate_with_fallback(
    agent_name: str,
    prompt: str,
    fallback: T,
    feature_store: Any | None = None,
    parser: Callable[[str], T] | None = None,
) -> tuple[T, str]:
    """Generate text, validate it, use a fallback on failure, and persist the call."""
    started = time.monotonic()
    raw_response = ""
    error_type: str | None = None
    status = "success"
    result: T

    if not config.GROQ_API_KEY:
        status = "fallback_missing_api_key"
        error_type = "MissingGroqApiKey"
        result = fallback
    else:
        try:
            from langchain_groq import ChatGroq

            model = ChatGroq(
                model="llama-3.3-70b-versatile",
                api_key=config.GROQ_API_KEY,
                temperature=0,
                timeout=30,
                max_retries=1,
            )
            raw_response = _response_text(model.invoke(prompt))
            result = parser(raw_response) if parser is not None else raw_response
        except Exception as exc:
            status = "fallback_error"
            error_type = type(exc).__name__
            result = fallback
            logger.error("%s Groq generation failed (%s)", agent_name, error_type)

    latency_ms = (time.monotonic() - started) * 1000
    fallback_text = (
        json.dumps(fallback, ensure_ascii=False)
        if isinstance(fallback, (dict, list))
        else str(fallback)
    )
    logged_response = raw_response or fallback_text
    row = {
        "call_id": str(uuid.uuid4()),
        "agent_name": agent_name,
        "prompt": prompt,
        "response": logged_response,
        "latency_ms": latency_ms,
        "status": status,
        "error_type": error_type or "",
        "created_at": datetime.now(timezone.utc),
    }
    group = get_agent_call_logs_feature_group(feature_store)
    insert_agent_call_log(row, group)
    if status != "success":
        logger.warning("%s used deterministic fallback (%s)", agent_name, status)
    return result, status

