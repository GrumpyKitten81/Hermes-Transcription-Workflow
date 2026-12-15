"""Settings flags."""

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def setting_flag(
    name: str, default: bool = False, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> bool:
    value = settings.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
