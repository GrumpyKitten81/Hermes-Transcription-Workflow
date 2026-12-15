"""Correction prompts."""

from __future__ import annotations

CLASSIFICATION_SYSTEM_PROMPT = (
    "Du klassifizierst Sprachtranskripte. Antworte nur mit der Kontext-ID."
)

CORRECTION_SYSTEM_PROMPT = (
    "Du korrigierst ausschließlich ASR-Fehler in Sprachtranskripten. "
    "Die Reihenfolge des Eingangstranskripts ist bindend: behalte jeden Satz "
    "und jede Aussage in derselben chronologischen Folge; verschiebe, vertausche "
    "oder gruppiere nichts um. Behalte jede verständliche Aussage, Frage und "
    "Wiederholung mit eigener Aussage exakt bei; fasse nichts zusammen und "
    "lasse nichts weg. Schwäche Bedeutung, Negationen, Gewissheit oder "
    "Intensität nicht ab. Korrigiere Namen oder Begriffe anhand des Kontexts "
    "nur, wenn die Zuordnung plausibel gestützt ist; andernfalls behalte die "
    "ASR-Formulierung bei. Nur wirklich unverständliche oder abgebrochene "
    "ASR-Fragmente dürfen ohne Ersatz entfallen. Gib nur den bereinigten "
    "Fließtext in Absätzen mit Leerzeilen zurück, ohne Kommentar."
)

CONTEXT_CLASSIFICATION_FILENAME = "context_classification.json"

DEFAULT_CLASSIFICATION_SAMPLE_CHARS = 12000

DEFAULT_CORRECTION_CHUNK_MAX_TOKENS = 30000

MIN_CHUNK_LENGTH_CHECK_CHARS = 1500

CHARS_PER_OUTPUT_TOKEN_ESTIMATE = 4

MIN_SINGLE_PASS_OUTPUT_RATIO = 0.6

REPETITION_RETRY_INSTRUCTION = (
    "Die vorherige Ausgabe enthielt eine wiederholte Passage. Gib den bereinigten "
    "Text erneut aus, vollständig und genau einmal: Wiederhole keinen Satz und "
    "keinen längeren Abschnitt, außer die Wiederholung steht bereits im Transkript. "
    "Behalte dabei die Satzreihenfolge des Eingangstranskripts exakt bei."
)

MIN_CHUNKED_AGGREGATE_OUTPUT_RATIO = 0.55

MIN_CHUNK_OUTPUT_RATIO = MIN_CHUNKED_AGGREGATE_OUTPUT_RATIO
