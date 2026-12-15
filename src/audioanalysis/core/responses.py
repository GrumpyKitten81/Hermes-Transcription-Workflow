"""Responses."""

from __future__ import annotations


def extract_response_text(response: dict) -> str:
    output_text = response.get("output_text")
    if output_text:
        return str(output_text).strip()

    text_parts: list[str] = []
    for item in response.get("output", []):
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if isinstance(content, dict) and content.get("text"):
                text_parts.append(str(content["text"]))
    return "\n".join(text_parts).strip()


def extract_transcription_text(response: dict) -> str:
    return str(response.get("text", "")).strip()
