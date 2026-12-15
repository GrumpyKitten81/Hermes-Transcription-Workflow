"""
Minimal OpenAI REST client using only the Python standard library.
"""

from __future__ import annotations

import json
import mimetypes
import uuid
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from audioanalysis.core.diagnostics import diagnostic_url
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAIRestError(RuntimeError):
    """Raised when the OpenAI REST API returns an error or invalid response."""


def _base_url(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    return settings.get("OPENAI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def _headers(api_key: str, content_type: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": content_type,
    }


def _decode_error_body(error: HTTPError) -> str:
    try:
        body = error.read().decode("utf-8", errors="replace").strip()
    except Exception:  # noqa: BLE001
        body = ""
    return body


def _request_json(
    path: str,
    api_key: str,
    body: bytes,
    content_type: str,
    timeout: float | None = None,
    base_url: str | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    request = Request(
        f"{base_url or _base_url(settings=settings)}{path}",
        data=body,
        headers=_headers(api_key, content_type),
        method="POST",
    )

    timeout_value = timeout or float(settings.get("OPENAI_TIMEOUT", "120"))
    try:
        with urlopen(request, timeout=timeout_value) as response:
            response_body = response.read().decode("utf-8")
    except HTTPError as exc:
        error_body = _decode_error_body(exc)
        message = f"OpenAI API request failed with HTTP {exc.code}"
        if error_body:
            message = f"{message}: {error_body}"
        raise OpenAIRestError(
            message.replace(api_key, "[redacted]") if api_key else message
        ) from None
    except TimeoutError:
        raise OpenAIRestError(
            f"OpenAI API request timed out after {timeout_value}s on {path} "
            f"({diagnostic_url(base_url or _base_url(settings=settings))})"
        ) from None
    except URLError as exc:
        raise _url_error(path, base_url, exc, settings=settings) from None

    try:
        decoded = json.loads(response_body)
    except json.JSONDecodeError as exc:
        raise OpenAIRestError("OpenAI API returned invalid JSON.") from exc
    if not isinstance(decoded, dict):
        raise OpenAIRestError("OpenAI API returned an unexpected JSON payload.")
    return decoded


def _url_error(
    path: str, base_url: str | None, exc: URLError, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> OpenAIRestError:
    kind = "lost" if "remote end closed" in str(exc).lower() else "failed"
    return OpenAIRestError(
        f"API connection {kind} on {path} "
        f"({diagnostic_url(base_url or _base_url(settings=settings))})"
    )


def get_json(
    path: str,
    api_key: str = "",
    timeout: float | None = None,
    base_url: str | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    request = Request(
        f"{base_url or _base_url(settings=settings)}{path}",
        headers=_headers(api_key, "application/json"),
        method="GET",
    )

    timeout_value = timeout or float(settings.get("OPENAI_TIMEOUT", "120"))
    try:
        with urlopen(request, timeout=timeout_value) as response:
            response_body = response.read().decode("utf-8")
    except HTTPError as exc:
        error_body = _decode_error_body(exc)
        message = f"OpenAI API request failed with HTTP {exc.code}"
        if error_body:
            message = f"{message}: {error_body}"
        raise OpenAIRestError(
            message.replace(api_key, "[redacted]") if api_key else message
        ) from None
    except TimeoutError:
        raise OpenAIRestError(
            f"OpenAI API request timed out after {timeout_value}s on {path} "
            f"({diagnostic_url(base_url or _base_url(settings=settings))})"
        ) from None
    except URLError as exc:
        raise _url_error(path, base_url, exc, settings=settings) from None

    try:
        decoded = json.loads(response_body)
    except json.JSONDecodeError as exc:
        raise OpenAIRestError("OpenAI API returned invalid JSON.") from exc
    if not isinstance(decoded, dict):
        raise OpenAIRestError("OpenAI API returned an unexpected JSON payload.")
    return decoded


def post_json(
    path: str,
    payload: dict[str, Any],
    api_key: str = "",
    timeout: float | None = None,
    base_url: str | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    return _request_json(
        path,
        api_key=api_key,
        body=json.dumps(payload).encode("utf-8"),
        content_type="application/json",
        timeout=timeout,
        base_url=base_url,
        settings=settings,
    )


def encode_multipart_formdata(
    fields: dict[str, str],
    file_field: str,
    file_path: Path,
) -> tuple[bytes, str]:
    boundary = f"audioanalysis-{uuid.uuid4().hex}"
    lines: list[bytes] = []

    for name, value in fields.items():
        lines.extend(
            [
                f"--{boundary}".encode("utf-8"),
                f'Content-Disposition: form-data; name="{name}"'.encode("utf-8"),
                b"",
                value.encode("utf-8"),
            ]
        )

    content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    lines.extend(
        [
            f"--{boundary}".encode("utf-8"),
            (
                f'Content-Disposition: form-data; name="{file_field}"; '
                f'filename="{file_path.name}"'
            ).encode("utf-8"),
            f"Content-Type: {content_type}".encode("utf-8"),
            b"",
            file_path.read_bytes(),
            f"--{boundary}--".encode("utf-8"),
            b"",
        ]
    )
    return b"\r\n".join(lines), f"multipart/form-data; boundary={boundary}"


def create_transcription(
    file_path: Path,
    model: str,
    api_key: str,
    language: str | None = None,
    response_format: str = "json",
    base_url: str | None = None,
    timeout: float | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    fields = {
        "model": model,
        "response_format": response_format,
    }
    if language:
        fields["language"] = language

    body, content_type = encode_multipart_formdata(fields, "file", file_path)
    return _request_json(
        "/audio/transcriptions",
        api_key=api_key,
        body=body,
        content_type=content_type,
        base_url=base_url,
        timeout=timeout,
        settings=settings,
    )


def create_response(
    model: str,
    input: str,
    api_key: str,
    max_output_tokens: int | None = None,
    reasoning: dict[str, str] | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "input": input,
    }
    if max_output_tokens is not None:
        payload["max_output_tokens"] = max_output_tokens
    if reasoning is not None:
        payload["reasoning"] = reasoning

    return _request_json(
        "/responses",
        api_key=api_key,
        body=json.dumps(payload).encode("utf-8"),
        content_type="application/json",
        settings=settings,
    )


def create_chat_completion(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    max_tokens: int | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    stop: list[str] | None = None,
    extra_body: dict[str, Any] | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if temperature is not None:
        payload["temperature"] = temperature
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if stop is not None:
        payload["stop"] = stop
    if extra_body is not None:
        payload.update(extra_body)

    return _request_json(
        "/chat/completions",
        api_key=api_key,
        body=json.dumps(payload).encode("utf-8"),
        content_type="application/json",
        base_url=base_url,
        timeout=timeout,
        settings=settings,
    )
