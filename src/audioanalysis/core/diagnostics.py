"""Diagnostics."""

from urllib.parse import urlsplit, urlunsplit


def diagnostic_url(value: str) -> str:
    """Remove credentials, query and fragment from an endpoint for display."""
    try:
        parts = urlsplit(value)
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if parts.port is not None:
            host += f":{parts.port}"
        return urlunsplit((parts.scheme, host, parts.path, "", ""))
    except ValueError:
        return "<invalid URL>"


def redact_values(text: str, values) -> str:
    """Redact invocation-owned credentials, including arbitrarily named slot secrets."""
    for value in sorted({value for value in values if value}, key=len, reverse=True):
        text = text.replace(value, "[redacted]")
    return text
