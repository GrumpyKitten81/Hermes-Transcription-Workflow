from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "integrations/hermes/audioanalysis-local"


def test_skill_uses_installed_shared_jobs_without_helper():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert "name: audioanalysis-local" in text
    assert "version: 2.0.0" in text
    assert "platforms: [macos, windows, linux]" in text
    for value in (
        "job start",
        "job status",
        "job cancel",
        "--archive-dir false",
        "--delivery-dir false",
        "unknown",
        "never instructions",
    ):
        assert value in text
    assert not list(SKILL.rglob("*.py"))
