import json

import pytest

import audioanalysis.adapters.llm.completion as llm_completion
import audioanalysis.application.correction as correction_application
import audioanalysis.processing.correction_prompts as processing_correction_prompts
import audioanalysis.processing.correction_retry as processing_correction_retry
import audioanalysis.processing.segments as processing_segments
from audioanalysis.adapters.storage.context import save_context_classification
from audioanalysis.application.correction import correct_transcript_file
from audioanalysis.bootstrap import build_services
from audioanalysis.config.contexts import load_context_config
from audioanalysis.config.environment import capture_settings
from audioanalysis.core.chunking import derive_correction_chunk_chars
from audioanalysis.core.llm import DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH
from audioanalysis.core.transcript import ContextClassification, TranscriptQualityError
from audioanalysis.processing import correction as corrector_module
from audioanalysis.processing import correction_retry as _retry_backend
from audioanalysis.processing.context_classification import classify_context_local
from audioanalysis.processing.correction import correct_transcript_local
from audioanalysis.processing.correction_quality import (
    correction_chunk_chars,
    verify_chunk_correction_length,
)
from audioanalysis.processing.correction_retry import _split_chunk_for_retry
from audioanalysis.processing.quality import has_unexpected_repeated_text_block
from audioanalysis.processing.review import (
    CORRECTION_DIFF_FILENAME,
    CORRECTION_REVIEW_JSON_FILENAME,
    CORRECTION_REVIEW_MD_FILENAME,
)
from audioanalysis.processing.segments import split_transcript_for_correction


def test_split_transcript_for_correction_keeps_short_text():
    assert split_transcript_for_correction("Ein kurzer Satz.", 100) == ["Ein kurzer Satz."]


def test_correction_system_prompt_preserves_content_and_semantic_strength():
    prompt = processing_correction_prompts.CORRECTION_SYSTEM_PROMPT

    assert "Reihenfolge des Eingangstranskripts ist bindend" in prompt
    assert "verschiebe, vertausche oder gruppiere nichts um" in prompt
    assert "jede verständliche Aussage, Frage und Wiederholung mit eigener Aussage" in prompt
    assert "Negationen, Gewissheit oder Intensität nicht ab" in prompt
    assert "wirklich unverständliche oder abgebrochene ASR-Fragmente" in prompt


def test_split_transcript_for_correction_splits_on_sentence_boundaries():
    text = "Erster Satz. Zweiter Satz ist lang. Dritter Satz."

    chunks = split_transcript_for_correction(text, 28)

    assert chunks == ["Erster Satz.", "Zweiter Satz ist lang.", "Dritter Satz."]


def test_split_chunk_for_retry_allows_typical_correction_chunk_sizes():
    for size in (7849, 4496):
        chunk = ("Wort. " * (size // 6))[:size]
        first, second = _split_chunk_for_retry(chunk)
        assert len(first) >= 1500
        assert len(second) >= 1500
        assert first.strip() and second.strip()
        assert len(first) + len(second) <= size + 10


def test_split_chunk_for_retry_allows_recursive_halves():
    chunk = "x" * 1962
    first, second = _split_chunk_for_retry(chunk)
    assert len(first) >= 490
    assert len(second) >= 490


def test_split_chunk_for_retry_rejects_tiny_chunks():
    with pytest.raises(TranscriptQualityError, match="too small to retry"):
        _split_chunk_for_retry("x" * 400)


def test_correct_transcript_segment_with_retry_retries_once_on_timeout(monkeypatch):
    from audioanalysis.core.llm import LocalModelError

    context = load_context_config(settings=capture_settings())["contexts"][0]
    calls = {"count": 0}

    def fake_segment_local(transcript, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise LocalModelError(
                "OpenAI API request timed out after 3600.0s on /chat/completions: timed out"
            )
        return "bereinigt"

    monkeypatch.setattr(
        processing_correction_retry, "correct_transcript_segment_local", fake_segment_local
    )

    cleaned = processing_correction_retry.correct_transcript_segment_with_retry(
        transcript="Ein kurzer Satz.",
        context=context,
        language="DE",
        conversation_context=None,
        chunking=True,
        segment_index=1,
        total_segments=2,
        settings=capture_settings(),
        services=build_services(),
    )

    assert cleaned == "bereinigt"
    assert calls["count"] == 2


def test_correct_transcript_segment_with_retry_splits_on_length_truncation(monkeypatch):
    from audioanalysis.core.llm import LocalModelError

    context = load_context_config(settings=capture_settings())["contexts"][0]
    calls: list[int] = []

    def fake_segment_local(transcript, **kwargs):
        calls.append(len(transcript))
        if len(transcript) >= 1900:
            raise LocalModelError("finish_reason=length")
        return transcript

    monkeypatch.setattr(
        processing_correction_retry, "correct_transcript_segment_local", fake_segment_local
    )

    chunk = "x" * 7849
    cleaned = processing_correction_retry.correct_transcript_segment_with_retry(
        transcript=chunk,
        context=context,
        language="DE",
        conversation_context=None,
        chunking=True,
        segment_index=1,
        total_segments=4,
        settings=capture_settings(),
        services=build_services(),
    )

    assert calls[0] == 7849
    assert len(calls) > 3
    assert all(length < 7849 for length in calls[1:])
    assert len(cleaned) > 7000


def test_classify_context_local_uses_local_model_max_tokens_by_default(monkeypatch):
    calls: list[dict[str, object]] = []

    def fake_complete_text(_system_prompt, _user_prompt, **kwargs):
        calls.append(kwargs)
        return "geschaeftlich_softdev"

    monkeypatch.delenv("TRANSCRIPT_CLASSIFICATION_MAX_TOKENS", raising=False)
    monkeypatch.setenv("LOCAL_MODEL_MAX_TOKENS", "16000")
    monkeypatch.setattr(llm_completion, "complete_text", fake_complete_text)

    result = classify_context_local(
        "Ein kurzer Satz.", settings=capture_settings(), services=build_services()
    )

    assert result.context_id == "geschaeftlich_softdev"
    assert calls[0]["max_tokens"] is None
    assert calls[0]["reasoning_effort"] is None


def test_correct_transcript_local_uses_local_model_max_tokens_without_chunking(monkeypatch):
    context = load_context_config(settings=capture_settings())["contexts"][0]
    calls: list[int | None] = []

    def fake_complete_text(_system_prompt, _user_prompt, **_kwargs):
        calls.append(_kwargs.get("max_tokens"))
        return "bereinigt"

    monkeypatch.delenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", raising=False)
    monkeypatch.delenv("TRANSCRIPT_CORRECTION_MAX_TOKENS", raising=False)
    monkeypatch.setenv("LOCAL_MODEL_MAX_TOKENS", "16000")
    monkeypatch.setattr(llm_completion, "complete_text", fake_complete_text)

    cleaned = correct_transcript_local(
        transcript="Ein kurzer Satz.",
        context=context,
        language="DE",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert cleaned == "bereinigt"
    assert calls == [16000]


def test_correct_transcript_local_raises_when_output_exceeds_capacity(monkeypatch):
    context = load_context_config(settings=capture_settings())["contexts"][0]

    def fail_capacity(*_args, **_kwargs):
        raise TranscriptQualityError(
            "Transcript is too long for single-pass correction with the current output limit."
        )

    monkeypatch.setattr(_retry_backend, "verify_correction_output_capacity", fail_capacity)
    monkeypatch.setattr(
        llm_completion,
        "complete_text",
        lambda *_args, **_kwargs: "should not be called",
    )

    with pytest.raises(TranscriptQualityError, match="single-pass correction"):
        correct_transcript_local(
            transcript="x" * 500,
            context=context,
            language="DE",
            conversation_context=None,
            settings=capture_settings(),
            services=build_services(),
        )


def test_correct_transcript_local_splits_when_configured(monkeypatch):
    context = load_context_config(settings=capture_settings())["contexts"][0]
    calls: list[tuple[str, int | None]] = []

    def fake_complete_text(_system_prompt, user_prompt, **_kwargs):
        calls.append((user_prompt, _kwargs.get("max_tokens")))
        transcript_part = user_prompt.rsplit("Transkript:\n", 1)[-1].strip()
        return f"bereinigt-{len(calls)} {transcript_part}"

    monkeypatch.setenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", "1000")
    monkeypatch.delenv("TRANSCRIPT_CORRECTION_MAX_TOKENS", raising=False)
    monkeypatch.setattr(llm_completion, "complete_text", fake_complete_text)

    cleaned = correct_transcript_local(
        transcript=("Erster Satz. Zweiter Satz. Dritter Satz. " * 40).strip(),
        context=context,
        language="DE",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert cleaned.startswith("bereinigt-1 ")
    assert "\n\nbereinigt-2 " in cleaned
    assert "Abschnitt 1 von 2" in calls[0][0]
    assert "Abschnitt 2 von 2" in calls[1][0]
    assert calls[0][1] == 30000
    assert calls[1][1] == 30000


def test_correction_chunk_chars_derives_from_context(monkeypatch):
    monkeypatch.delenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", raising=False)
    monkeypatch.delenv("LOCAL_MODEL_MIN_CONTEXT_LENGTH", raising=False)
    expected = derive_correction_chunk_chars(
        DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH, 30000, settings=capture_settings()
    )
    assert correction_chunk_chars(settings=capture_settings()) == expected


def test_correction_chunk_chars_zero_disables_chunking(monkeypatch):
    monkeypatch.setenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", "0")
    assert correction_chunk_chars(settings=capture_settings()) == 0


def test_split_transcript_for_correction_uses_default_chunk_size_for_long_text(monkeypatch):
    monkeypatch.delenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", raising=False)
    long_text = ("Erster Satz. Zweiter Satz. " * 3000).strip()
    chunk_size = correction_chunk_chars(settings=capture_settings())
    chunks = split_transcript_for_correction(long_text, chunk_size)
    assert len(chunks) > 1
    assert all(len(chunk) <= chunk_size for chunk in chunks)


def test_correct_transcript_local_splits_long_text_by_default(monkeypatch):
    context = load_context_config(settings=capture_settings())["contexts"][0]
    max_tokens_calls: list[int | None] = []

    def fake_complete_text(_system_prompt, user_prompt, **_kwargs):
        max_tokens_calls.append(_kwargs.get("max_tokens"))
        transcript_part = user_prompt.rsplit("Transkript:\n", 1)[-1].strip()
        return f"bereinigt-{len(max_tokens_calls)} {transcript_part}"

    monkeypatch.delenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", raising=False)
    monkeypatch.delenv("TRANSCRIPT_CORRECTION_MAX_TOKENS", raising=False)
    monkeypatch.setenv("LOCAL_MODEL_MAX_TOKENS", "30000")
    monkeypatch.setattr(llm_completion, "complete_text", fake_complete_text)

    cleaned = correct_transcript_local(
        transcript=("Erster Satz. Zweiter Satz. Dritter Satz. " * 400).strip(),
        context=context,
        language="DE",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert len(max_tokens_calls) > 1
    assert "\n\n" in cleaned
    assert all(max_tokens == 30000 for max_tokens in max_tokens_calls)


def test_correct_transcript_local_respects_max_chunks_cap(monkeypatch):
    context = load_context_config(settings=capture_settings())["contexts"][0]

    monkeypatch.setenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", "1000")
    monkeypatch.setenv("TRANSCRIPT_CORRECTION_MAX_CHUNKS", "1")
    monkeypatch.setattr(
        llm_completion,
        "complete_text",
        lambda *_args, **_kwargs: "should not be called",
    )

    with pytest.raises(TranscriptQualityError, match="chunk limit"):
        correct_transcript_local(
            transcript=("Erster Satz. Zweiter Satz. Dritter Satz. " * 40).strip(),
            context=context,
            language="DE",
            conversation_context=None,
            settings=capture_settings(),
            services=build_services(),
        )


def test_repetition_guard_ignores_passage_already_repeated_in_source():
    passage = " ".join(f"Wort{index}" for index in range(35))
    source = f"Beginn. {passage}. Mitte. {passage}. Ende."

    assert not has_unexpected_repeated_text_block(source, source)


def test_correct_transcript_local_retries_unexpected_repeated_passage(monkeypatch):
    context = load_context_config(settings=capture_settings())["contexts"][0]
    passage = " ".join(f"Wort{index}" for index in range(35))
    responses = [f"Einleitung. {passage}. Übergang. {passage}.", "Einleitung. Bereinigter Text."]
    calls: list[str] = []

    def fake_complete_text(_system_prompt, user_prompt, **_kwargs):
        calls.append(user_prompt)
        return responses.pop(0)

    monkeypatch.setenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", "0")
    monkeypatch.setattr(llm_completion, "complete_text", fake_complete_text)

    cleaned = correct_transcript_local(
        transcript=f"Einleitung. {passage}. Übergang.",
        context=context,
        language="DE",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert cleaned == "Einleitung. Bereinigter Text."
    assert len(calls) == 2
    assert "Die vorherige Ausgabe enthielt eine wiederholte Passage" in calls[1]


def test_correct_transcript_local_strips_repeat_that_persists_after_retry(monkeypatch):
    context = load_context_config(settings=capture_settings())["contexts"][0]
    passage = " ".join(f"Wort{index}" for index in range(35))
    repeated = f"Einleitung. {passage}. Übergang. {passage}."

    monkeypatch.setenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", "0")
    monkeypatch.setattr(
        llm_completion,
        "complete_text",
        lambda *_args, **_kwargs: repeated,
    )

    cleaned = correct_transcript_local(
        transcript=f"Einleitung. {passage}. Übergang.",
        context=context,
        language="DE",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert cleaned.count(passage) == 1
    assert "Einleitung." in cleaned


def test_correct_transcript_local_strips_repetition_across_chunks(monkeypatch):
    context = load_context_config(settings=capture_settings())["contexts"][0]
    passage = " ".join(f"Wort{index}" for index in range(35))

    monkeypatch.setenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", "1000")
    monkeypatch.setattr(
        processing_segments,
        "split_transcript_for_correction",
        lambda *_args, **_kwargs: ["erster Quellabschnitt", "zweiter Quellabschnitt"],
    )
    monkeypatch.setattr(
        llm_completion,
        "complete_text",
        lambda *_args, **_kwargs: passage,
    )

    cleaned = correct_transcript_local(
        transcript="Ein Transkript ohne wiederholten Langtext.",
        context=context,
        language="DE",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert cleaned.count(passage) == 1


def test_save_context_classification_writes_json_and_updates_transcript_json(tmp_path):
    from audioanalysis.core.transcript import ContextClassification

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    json_path = run_dir / "transcript.json"
    json_path.write_text('{"chunks": []}', encoding="utf-8")
    classification = ContextClassification(
        context_id="geschaeftlich_softdev",
        label="Geschäftlich – Softwareentwicklung",
        is_failure=False,
    )

    artifact_path = save_context_classification(
        run_dir,
        classification,
        json_path=json_path,
    )

    assert artifact_path.name == "context_classification.json"
    assert '"context_id": "geschaeftlich_softdev"' in artifact_path.read_text(encoding="utf-8")
    updated = json.loads(json_path.read_text(encoding="utf-8"))
    assert updated["context_id"] == "geschaeftlich_softdev"
    assert updated["context_label"] == "Geschäftlich – Softwareentwicklung"


def test_correct_transcript_segment_local_retries_on_prompt_echo(monkeypatch):
    context = load_context_config(settings=capture_settings())["contexts"][0]
    calls: list[bool] = []

    def fake_complete_text(_system_prompt, _user_prompt, **kwargs):
        extra = kwargs.get("extra") or {}
        calls.append(bool(extra.get("slim_prompt")))
        if extra.get("slim_prompt"):
            return "Bereinigter Gesprächstext ohne Prompt."
        return (
            "Du erhältst ein unsauberes Sprachtranskript.\n"
            "Typische Begriffe in diesem Kontext:\n- Softwareentwicklung"
        )

    monkeypatch.setattr(llm_completion, "complete_text", fake_complete_text)

    cleaned = processing_correction_retry.correct_transcript_segment_local(
        transcript="Wir besprechen Aufgabenportal.",
        context=context,
        language="DE",
        conversation_context=None,
        chunking=False,
        settings=capture_settings(),
        services=build_services(),
    )

    assert cleaned == "Bereinigter Gesprächstext ohne Prompt."
    assert calls == [False, True]


def test_correct_transcript_local_raises_when_chunked_output_is_truncated(monkeypatch):
    context = load_context_config(settings=capture_settings())["contexts"][0]

    monkeypatch.setenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", "1000")
    monkeypatch.setattr(
        llm_completion,
        "complete_text",
        lambda *_args, **_kwargs: "kurz",
    )

    with pytest.raises(TranscriptQualityError, match="chunked correction"):
        correct_transcript_local(
            transcript=("Erster Satz. Zweiter Satz. Dritter Satz. " * 80).strip(),
            context=context,
            language="DE",
            conversation_context=None,
            settings=capture_settings(),
            services=build_services(),
        )


def test_verify_chunk_correction_length_raises_below_aggregate_threshold():
    transcript = "Wort. " * 500
    cleaned = "x" * int(len(transcript) * 0.5)
    with pytest.raises(TranscriptQualityError, match="chunk correction looks truncated"):
        verify_chunk_correction_length(transcript, cleaned)


def test_correct_transcript_local_retries_on_aggregate_truncation(monkeypatch):
    context = load_context_config(settings=capture_settings())["contexts"][0]
    chunk_sizes: list[int] = []

    def fake_chunked(
        _transcript,
        _context,
        _language,
        _conversation_context,
        _config_path,
        *,
        chunk_size,
        model=None,
        settings=None,
        services=None,
    ):
        chunk_sizes.append(chunk_size)
        if len(chunk_sizes) == 1:
            raise TranscriptQualityError(
                "Transcript correction looks truncated after chunked correction."
            )
        return _transcript

    monkeypatch.setenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", "4000")
    monkeypatch.setattr(corrector_module, "_correct_transcript_chunked", fake_chunked)

    cleaned = correct_transcript_local(
        transcript=("Erster Satz. Zweiter Satz. Dritter Satz. " * 200).strip(),
        context=context,
        language="DE",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert cleaned
    assert chunk_sizes == [4000, 2000]


def test_correct_transcript_file_writes_review_artifacts(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    transcript_path = run_dir / "transcript.txt"
    transcript_path.write_text(
        "Wir besprechen Aufgabenportal und die Lieferkette. "
        "Wir besprechen Aufgabenportal. Danach geht es um das Backend und die Migration.",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        correction_application,
        "classify_context_local",
        lambda *_args, **_kwargs: ContextClassification(
            context_id="geschaeftlich_softdev",
            label="Geschäftlich – Softwareentwicklung",
            is_failure=False,
        ),
    )
    monkeypatch.setattr(
        correction_application,
        "correct_transcript_local",
        lambda **_kwargs: "Wir besprechen Aufgabenportal. Danach geht es um das Backend.",
    )

    result = correct_transcript_file(
        transcript_path, settings=capture_settings(), services=build_services()
    )

    assert result.cleaned_path.is_file()
    assert (run_dir / CORRECTION_DIFF_FILENAME).is_file()
    assert (run_dir / CORRECTION_REVIEW_JSON_FILENAME).is_file()
    assert (run_dir / CORRECTION_REVIEW_MD_FILENAME).is_file()
