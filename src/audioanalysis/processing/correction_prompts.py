"""Correction prompts."""

from __future__ import annotations

CLASSIFICATION_SYSTEM_PROMPT = (
    "You classify speech transcripts. Reply only with the context ID."
)

CORRECTION_SYSTEM_PROMPT = (
    "You correct only ASR errors in speech transcripts. "
    "The input transcript order is binding: keep every sentence and statement "
    "in the same chronological order; do not move, swap or regroup anything. "
    "Preserve every intelligible statement, question and repetition with distinct "
    "meaning exactly; do not summarize or omit anything. Do not weaken meaning, "
    "negation, certainty or intensity. Correct names or terms using context only "
    "when the mapping is plausibly supported; otherwise retain the ASR wording. "
    "Only truly unintelligible or incomplete ASR fragments may be omitted without "
    "replacement. Preserve the transcript language. Return only the corrected "
    "continuous prose in paragraphs separated by blank lines, without commentary."
)

CONTEXT_CLASSIFICATION_FILENAME = "context_classification.json"

DEFAULT_CLASSIFICATION_SAMPLE_CHARS = 12000

DEFAULT_CORRECTION_CHUNK_MAX_TOKENS = 30000

MIN_CHUNK_LENGTH_CHECK_CHARS = 1500

CHARS_PER_OUTPUT_TOKEN_ESTIMATE = 4

MIN_SINGLE_PASS_OUTPUT_RATIO = 0.6

REPETITION_RETRY_INSTRUCTION = (
    "The previous output contained a repeated passage. Return the corrected text "
    "again, completely and exactly once: do not repeat any sentence or longer "
    "passage unless the repetition already appears in the transcript. "
    "Preserve the input transcript sentence order exactly."
)

MIN_CHUNKED_AGGREGATE_OUTPUT_RATIO = 0.55

MIN_CHUNK_OUTPUT_RATIO = MIN_CHUNKED_AGGREGATE_OUTPUT_RATIO
