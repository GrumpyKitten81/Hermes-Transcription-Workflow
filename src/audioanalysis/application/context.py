"""Read explicit conversation context for processing services."""

from pathlib import Path


def read_context(context: str | None) -> str | None:
    if not context:
        return None
    context_path = Path(context)
    if not context_path.is_file():
        raise FileNotFoundError(f"Context file not found: {context_path}")
    return context_path.read_text(encoding="utf-8").strip()
