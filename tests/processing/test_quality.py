from audioanalysis.adapters.asr.speech_bounds import (
    effective_audio_end_from_silence_events,
    parse_silencedetect_events,
)
from audioanalysis.config.environment import capture_settings
from audioanalysis.processing.quality import (
    apply_transcript_structure,
    classification_sample,
    dedupe_consecutive_sentences,
    has_unexpected_repeated_text_block,
    looks_like_correction_prompt_echo,
    looks_like_failed_transcription,
    remove_later_duplicate_passages,
    remove_repetitive_runs,
    remove_unexpected_repeated_passages,
    sanitize_asr_transcript,
    structure_transcript_paragraphs,
    trim_after_meeting_end,
    trim_repetitive_tail,
)


def test_remove_later_duplicate_passages_drops_second_copy():
    passage = " ".join(f"wort{index}" for index in range(35))
    text = f"Intro. {passage}. Mitte. {passage}. Ende."
    cleaned = remove_later_duplicate_passages(text, min_words=30)
    assert cleaned.count(passage) == 1
    assert "Intro." in cleaned
    assert "Ende." in cleaned


def test_remove_unexpected_repeated_passages_strips_llm_duplicate():
    passage = " ".join(f"wort{index}" for index in range(35))
    source = f"Intro. {passage}. Mitte."
    candidate = f"Intro. {passage}. Mitte. {passage}."
    assert has_unexpected_repeated_text_block(source, candidate)
    cleaned = remove_unexpected_repeated_passages(source, candidate, min_words=30)
    assert not has_unexpected_repeated_text_block(source, cleaned)
    assert cleaned.count(passage) == 1


def test_sanitize_asr_transcript_removes_non_consecutive_duplicate_passage():
    passage = " ".join(f"wort{index}" for index in range(35))
    text = f"Start. {passage}. Mitte. {passage}. Ende."
    cleaned = sanitize_asr_transcript(text)
    assert cleaned.count(passage) == 1


def test_dedupe_consecutive_sentences():
    text = "Hallo Welt. Hallo Welt. Hallo Welt. Nächster Satz."
    assert dedupe_consecutive_sentences(text) == "Hallo Welt. Nächster Satz."


def test_remove_repetitive_runs_collapses_phrase_loop():
    loop = "die Arbeit von der Arbeit "
    text = "Intro. " + loop * 20 + "Danach geht es weiter."
    cleaned = remove_repetitive_runs(text, min_unit=15, min_repeats=4)
    assert "die Arbeit von der Arbeit die Arbeit von der Arbeit" not in cleaned
    assert "Danach geht es weiter." in cleaned


def test_trim_repetitive_tail_keeps_prefix():
    prefix = "Guten Morgen. " + ("Wir besprechen Tickets. " * 20)
    tail = "Ich bin jetzt nicht mehr so gut. " * 80
    text = prefix + tail
    trimmed = trim_repetitive_tail(text, tail_window_chars=2500, min_repeats=5)
    assert trimmed.startswith("Guten Morgen.")
    assert "Ich bin jetzt nicht mehr so gut." not in trimmed


def test_sanitize_asr_transcript_cleans_131551_style_sample():
    valid = (
        "Ja, ich wollte noch die Informationen geben. "
        "Wo wir unsere Webhook einstellen oder deployen können. "
        "Bis später dann."
    )
    garbage = "Ich bin jetzt nicht mehr so gut. " * 60
    text = valid + " " + garbage
    cleaned = sanitize_asr_transcript(text)
    assert "Webhook" in cleaned or "Webbook" in cleaned
    assert cleaned.count("Ich bin jetzt nicht mehr so gut.") <= 1
    assert len(cleaned) < len(text) / 2


def test_classification_sample_uses_cleaned_prefix():
    valid = "Meeting zum Ticketpott. " * 10
    garbage = "Ich bin jetzt nicht mehr so gut. " * 80
    sample = classification_sample(valid + garbage, 500)
    assert "Ticketpott" in sample
    assert sample.count("Ich bin jetzt nicht mehr so gut.") <= 1


def test_looks_like_failed_transcription_detects_pure_garbage():
    garbage = "die Arbeit von der Arbeit " * 80
    assert looks_like_failed_transcription(garbage) is True


def test_looks_like_failed_transcription_accepts_real_meeting_text():
    text = "Meeting zum Ticketpott. " + "Wir besprechen Aufgabenportal und das Backend. " * 15
    assert looks_like_failed_transcription(text) is False


def test_trim_after_meeting_end_drops_trailing_hallucination():
    valid = "Wir besprechen Webhooks. Bis später dann."
    garbage = "Ich bin jetzt nicht mehr so gut. " * 200
    trimmed = trim_after_meeting_end(valid + " " + garbage)
    assert trimmed.endswith("Bis später dann.")
    assert "Ich bin jetzt nicht mehr so gut." not in trimmed


def test_trim_after_meeting_end_drops_short_repetitive_goodbye_tail():
    text = "Wir haben alle Punkte geklärt. Bis dann. Ciao! " "Alexa, schalte das Licht aus. " + (
        "Vielen Dank. " * 30
    )

    trimmed = trim_after_meeting_end(text)

    assert trimmed.endswith("Ciao!")
    assert "Alexa" not in trimmed


def test_trim_after_meeting_end_keeps_real_conversation_after_intermediate_goodbye():
    repeated_noise = "Vielen Dank. " * 30
    continued_conversation = " ".join(
        f"Danach besprechen wir den echten Tagesordnungspunkt {index}." for index in range(20)
    )
    text = "Der erste Teil ist abgeschlossen. Ciao! " f"{repeated_noise} {continued_conversation}"

    trimmed = trim_after_meeting_end(text)

    assert continued_conversation in trimmed


def test_parse_silencedetect_events():
    stderr = """
[silencedetect @ 0x1] silence_start: 12.5
[silencedetect @ 0x1] silence_end: 20.0
[silencedetect @ 0x1] silence_start: 1800.0
"""
    assert parse_silencedetect_events(stderr) == [
        ("start", 12.5),
        ("end", 20.0),
        ("start", 1800.0),
    ]


def test_effective_audio_end_from_trailing_silence():
    events = [("start", 12.0), ("end", 20.0), ("start", 1800.0)]
    effective_end = effective_audio_end_from_silence_events(
        events,
        duration_seconds=4490.0,
        min_speech_seconds=60.0,
        padding_seconds=1.5,
    )
    assert effective_end == 1801.5


def test_looks_like_correction_prompt_echo_detects_prompt_text():
    echoed = (
        "Du erhältst ein unsauberes Sprachtranskript mit vielen Falscherkennungen.\n"
        "Typische Begriffe in diesem Kontext:\n- Softwareentwicklung"
    )
    assert looks_like_correction_prompt_echo(echoed) is True


def test_looks_like_correction_prompt_echo_detects_english_prompt_text():
    echoed = (
        "You receive a rough speech transcript with many recognition errors.\n"
        "Typical terms in this context:\n- Software development"
    )
    assert looks_like_correction_prompt_echo(echoed) is True


def test_looks_like_correction_prompt_echo_accepts_clean_transcript():
    cleaned = "Wir besprechen Aufgabenportal und die Anforderungen für Team-Dashboard."
    assert looks_like_correction_prompt_echo(cleaned) is False


def test_structure_transcript_paragraphs_splits_long_one_liner():
    sentence = "Das ist ein Satz."
    text = " ".join([sentence] * 12)
    structured = structure_transcript_paragraphs(
        text,
        max_sentences_per_paragraph=4,
        max_chars_per_paragraph=800,
        settings=capture_settings(),
    )
    paragraphs = [part for part in structured.split("\n\n") if part.strip()]
    assert len(paragraphs) >= 3
    assert all(len(paragraph) <= 850 for paragraph in paragraphs)


def test_structure_transcript_paragraphs_preserves_existing_blank_lines():
    text = "Erster Absatz Satz eins. Erster Absatz Satz zwei.\n\nZweiter Absatz Satz eins."
    structured = structure_transcript_paragraphs(
        text,
        max_sentences_per_paragraph=4,
        max_chars_per_paragraph=800,
        settings=capture_settings(),
    )
    assert "\n\n" in structured
    assert structured.startswith("Erster Absatz Satz eins.")
    assert "Zweiter Absatz Satz eins." in structured


def test_structure_transcript_paragraphs_respects_max_chars():
    sentences = [f"Satz {index} mit etwas Inhalt." for index in range(1, 9)]
    text = " ".join(sentences)
    structured = structure_transcript_paragraphs(
        text,
        max_sentences_per_paragraph=10,
        max_chars_per_paragraph=60,
        settings=capture_settings(),
    )
    paragraphs = [part for part in structured.split("\n\n") if part.strip()]
    assert len(paragraphs) >= 2
    assert all(len(paragraph) <= 120 for paragraph in paragraphs)


def test_apply_transcript_structure_can_be_disabled(monkeypatch):
    monkeypatch.setenv("TRANSCRIPT_STRUCTURE_ENABLED", "false")
    text = " ".join(["Ein langer Satz."] * 10)
    assert apply_transcript_structure(text, settings=capture_settings()) == text
