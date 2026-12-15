import json
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest

from audioanalysis.config.environment import capture_settings
from audioanalysis.infrastructure import http as openai_rest
from audioanalysis.infrastructure.http import (
    OpenAIRestError,
    create_chat_completion,
    create_response,
    create_transcription,
    encode_multipart_formdata,
)


def test_encode_multipart_formdata_includes_file_model_language_and_response_format(tmp_path):
    audio = tmp_path / "sample.m4a"
    audio.write_bytes(b"audio-bytes")

    body, content_type = encode_multipart_formdata(
        {
            "model": "gpt-4o-transcribe",
            "language": "es",
            "response_format": "json",
        },
        "file",
        audio,
    )

    assert content_type.startswith("multipart/form-data; boundary=audioanalysis-")
    assert b'name="model"\r\n\r\ngpt-4o-transcribe' in body
    assert b'name="language"\r\n\r\nes' in body
    assert b'name="response_format"\r\n\r\njson' in body
    assert b'name="file"; filename="sample.m4a"' in body
    assert b"audio-bytes" in body


def test_create_transcription_posts_multipart(monkeypatch, tmp_path):
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"audio")
    captured = {}

    def fake_request_json(
        path,
        api_key,
        body,
        content_type,
        timeout=None,
        base_url=None,
        *,
        settings=None,
        services=None,
    ):
        captured.update(
            {
                "path": path,
                "api_key": api_key,
                "body": body,
                "content_type": content_type,
                "timeout": timeout,
                "base_url": base_url,
            }
        )
        return {"text": "hello"}

    monkeypatch.setattr(openai_rest, "_request_json", fake_request_json)

    result = create_transcription(
        file_path=audio,
        model="gpt-4o-transcribe",
        api_key="key",
        language="en",
        base_url="http://127.0.0.1:8080/v1",
        timeout=1800,
        settings=capture_settings(),
    )

    assert result == {"text": "hello"}
    assert captured["path"] == "/audio/transcriptions"
    assert captured["api_key"] == "key"
    assert captured["content_type"].startswith("multipart/form-data")
    assert captured["base_url"] == "http://127.0.0.1:8080/v1"
    assert captured["timeout"] == 1800
    assert b'name="language"\r\n\r\nen' in captured["body"]


def test_create_response_posts_json(monkeypatch):
    captured = {}

    def fake_request_json(
        path, api_key, body, content_type, timeout=None, *, settings=None, services=None
    ):
        captured.update(
            {
                "path": path,
                "api_key": api_key,
                "body": body,
                "content_type": content_type,
            }
        )
        return {"output_text": "done"}

    monkeypatch.setattr(openai_rest, "_request_json", fake_request_json)

    result = create_response(
        model="gpt-4o-mini",
        input="Summarize",
        api_key="key",
        max_output_tokens=16,
        settings=capture_settings(),
    )

    payload = json.loads(captured["body"].decode("utf-8"))
    assert result == {"output_text": "done"}
    assert captured["path"] == "/responses"
    assert captured["content_type"] == "application/json"
    assert payload == {
        "model": "gpt-4o-mini",
        "input": "Summarize",
        "max_output_tokens": 16,
    }


def test_create_response_includes_reasoning(monkeypatch):
    captured = {}

    def fake_request_json(
        path, api_key, body, content_type, timeout=None, *, settings=None, services=None
    ):
        captured["body"] = body
        return {"output_text": "done"}

    monkeypatch.setattr(openai_rest, "_request_json", fake_request_json)

    create_response(
        model="gpt-5.5",
        input="Summarize",
        api_key="key",
        reasoning={"effort": "high"},
        settings=capture_settings(),
    )

    payload = json.loads(captured["body"].decode("utf-8"))
    assert payload == {
        "model": "gpt-5.5",
        "input": "Summarize",
        "reasoning": {"effort": "high"},
    }


def test_create_chat_completion_includes_local_options(monkeypatch):
    captured = {}

    def fake_request_json(
        path,
        api_key,
        body,
        content_type,
        timeout=None,
        base_url=None,
        *,
        settings=None,
        services=None,
    ):
        captured.update(
            {
                "path": path,
                "api_key": api_key,
                "body": body,
                "content_type": content_type,
                "timeout": timeout,
                "base_url": base_url,
            }
        )
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(openai_rest, "_request_json", fake_request_json)

    result = create_chat_completion(
        model="local-model",
        messages=[{"role": "user", "content": "hello"}],
        api_key="",
        max_tokens=12,
        temperature=0,
        stop=["<|im_end|>"],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=300,
        base_url="http://127.0.0.1:8081/v1",
        settings=capture_settings(),
    )

    payload = json.loads(captured["body"].decode("utf-8"))
    assert result == {"choices": [{"message": {"content": "ok"}}]}
    assert captured["path"] == "/chat/completions"
    assert captured["timeout"] == 300
    assert captured["base_url"] == "http://127.0.0.1:8081/v1"
    assert payload == {
        "model": "local-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 12,
        "temperature": 0,
        "stop": ["<|im_end|>"],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_request_json_surfaces_http_error_body(monkeypatch):
    def fake_urlopen(request, timeout, *, settings=None, services=None):
        raise HTTPError(
            url=request.full_url,
            code=400,
            msg="Bad Request",
            hdrs={},
            fp=BytesIO(b'{"error":{"message":"bad model"}}'),
        )

    monkeypatch.setattr(openai_rest, "urlopen", fake_urlopen)

    with pytest.raises(OpenAIRestError, match="HTTP 400.*bad model"):
        openai_rest._request_json(
            "/responses",
            api_key="key",
            body=b"{}",
            content_type="application/json",
            settings=capture_settings(),
        )


def test_request_json_wraps_timeout_error(monkeypatch):
    def fake_urlopen(request, timeout, *, settings=None, services=None):
        raise TimeoutError("The read operation timed out")

    monkeypatch.setattr(openai_rest, "urlopen", fake_urlopen)
    monkeypatch.setenv("OPENAI_TIMEOUT", "120")

    with pytest.raises(OpenAIRestError, match=r"timed out after 120(\.0)?s on /responses"):
        openai_rest._request_json(
            "/responses",
            api_key="key",
            body=b"{}",
            content_type="application/json",
            settings=capture_settings(),
        )


def test_request_json_describes_connection_loss(monkeypatch):
    def fake_urlopen(request, timeout, *, settings=None, services=None):
        raise URLError("Remote end closed connection without response")

    monkeypatch.setattr(openai_rest, "urlopen", fake_urlopen)

    with pytest.raises(OpenAIRestError, match="connection lost on /responses"):
        openai_rest._request_json(
            "/responses",
            api_key="key",
            body=b"{}",
            content_type="application/json",
            settings=capture_settings(),
        )
