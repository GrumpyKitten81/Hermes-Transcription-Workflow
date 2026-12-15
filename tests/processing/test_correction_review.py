from pathlib import Path

from audioanalysis.adapters.storage.review import write_correction_review
from audioanalysis.processing.review import (
    CORRECTION_DIFF_FILENAME,
    CORRECTION_REVIEW_JSON_FILENAME,
    CORRECTION_REVIEW_MD_FILENAME,
    analyze_correction_changes,
    build_correction_diff,
)


def test_analyze_correction_changes_accepts_minor_typo_fix():
    raw = "Wir besprechen Aufgabenportal und die Anforderungen für Team-Dashboard."
    cleaned = "Wir besprechen Aufgabenportal und die Anforderungen für Team-Dashboard."
    review = analyze_correction_changes(raw, cleaned)
    assert review.status == "ok"
    assert not review.warnings


def test_analyze_correction_changes_classifies_duplicate_removal():
    raw = (
        "Wir starten mit dem Ticketpott. "
        "Wir starten mit dem Ticketpott. "
        "Danach geht es um das Backend."
    )
    cleaned = "Wir starten mit dem Ticketpott. Danach geht es um das Backend."
    review = analyze_correction_changes(raw, cleaned)
    assert review.deleted_blocks
    assert review.deleted_blocks[0].kind == "duplicate_removal"
    assert review.status == "ok"


def test_analyze_correction_changes_flags_suspected_content_loss():
    raw = (
        "Einleitung zum Meeting. "
        "Wir besprechen die Architektur für Aufgabenportal. "
        "Das betrifft Prioritätsstufen und Wiedervorlagen. "
        "Außerdem planen wir die API-Schnittstelle. "
        "Zum Abschluss klären wir offene Punkte."
    )
    cleaned = "Einleitung zum Meeting. Zum Abschluss klären wir offene Punkte."
    review = analyze_correction_changes(raw, cleaned)
    assert review.status == "review_recommended"
    assert any(block.kind == "suspected_content_loss" for block in review.deleted_blocks)
    assert review.warnings


def test_analyze_correction_changes_classifies_long_rewritten_block_as_correction():
    raw = (
        "Also dann würden auf einmal Themen, die eigentlich fast fertig dastehen oder Bugs "
        "oder Verfalle, Einschliff nie zum Zug kommen nach der Prio. "
        "Und deswegen sind meiner Meinung gerade einige Prio, fünf Themen gerade im Doing, "
        "also im Implementierungs-Doing oder im Sprint-Backlog-Doing, die von der Prio "
        "eigentlich keine Vorfahrt hätten."
    )
    cleaned = (
        "Also dann würden auf einmal Themen, die eigentlich fast fertig dastehen oder Bugs "
        "oder Refactoring, nie zum Zug kommen nach der Prio. "
        "Und deswegen sind meiner Meinung gerade einige Prio-fünf-Themen gerade im Doing, "
        "also im Implementierungs-Doing oder im Sprint-Backlog-Doing, die von der Prio "
        "eigentlich keine Vorfahrt hätten."
    )

    review = analyze_correction_changes(raw, cleaned)

    assert review.status == "ok"
    assert review.deleted_blocks
    assert all(block.kind == "correction" for block in review.deleted_blocks)


def test_analyze_correction_changes_keeps_warning_for_lossy_replacement():
    raw = (
        "Wir besprechen die Architektur für Aufgabenportal und dokumentieren alle Entscheidungen. "
        "Danach planen wir die API-Schnittstelle mit ihren fachlichen Feldern. "
        "Zum Abschluss verteilen wir konkrete Aufgaben an das Team."
    )
    cleaned = "Wir besprechen kurz das Projekt und beenden danach das Meeting."

    review = analyze_correction_changes(raw, cleaned)

    assert review.status == "review_recommended"
    assert any(block.kind == "suspected_content_loss" for block in review.deleted_blocks)


def test_analyze_correction_changes_records_tiny_fragment_without_warning():
    raw = "Wir besprechen Aufgabenportal. Bis auf den Tag. Danach ist das Meeting beendet."
    cleaned = "Wir besprechen Aufgabenportal. Danach ist das Meeting beendet."

    review = analyze_correction_changes(raw, cleaned)

    assert review.status == "ok"
    assert any(block.kind == "suspected_content_loss" for block in review.deleted_blocks)
    assert not review.warnings


def test_build_correction_diff_contains_plus_and_minus_lines():
    raw = "Hallo Welt."
    cleaned = "Hallo schöne Welt."
    diff = build_correction_diff(raw, cleaned)
    assert "--- transcript.txt" in diff
    assert "+++ transcript_bereinigt.txt" in diff
    assert "-Hallo Welt." in diff or "-Hallo" in diff
    assert "+Hallo schöne Welt." in diff or "+Hallo" in diff


def test_write_correction_review_writes_artifacts(tmp_path: Path):
    raw = "Erster Satz. Zweiter Satz."
    cleaned = "Erster Satz. Zweiter Satz korrigiert."
    warnings = write_correction_review(tmp_path, raw, cleaned)
    assert isinstance(warnings, list)
    assert (tmp_path / CORRECTION_DIFF_FILENAME).is_file()
    assert (tmp_path / CORRECTION_REVIEW_JSON_FILENAME).is_file()
    assert (tmp_path / CORRECTION_REVIEW_MD_FILENAME).is_file()
