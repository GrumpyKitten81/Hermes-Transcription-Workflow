from __future__ import annotations

from audioanalysis.application.pipeline import detected_language
from audioanalysis.config.environment import capture_settings


def test_detected_language_keeps_explicit_request() -> None:
    chunks = [{"language": "en", "text": "Hello world"}]
    assert detected_language(chunks, "DE", settings=capture_settings()) == "DE"


def test_detected_language_majority_by_text_weight() -> None:
    chunks = [
        {"language": "de", "text": "Guten Morgen."},
        {"language": "en", "text": " ".join(["English sentence."] * 40)},
        {"language": "en", "text": " ".join(["More English content."] * 40)},
    ]
    assert detected_language(chunks, "AUTO", settings=capture_settings()) == "EN"


def test_detected_language_uses_first_signal_when_no_text() -> None:
    chunks = [{"language": "es", "text": ""}, {"language": "en", "text": ""}]
    assert detected_language(chunks, "AUTO", settings=capture_settings()) == "ES"
