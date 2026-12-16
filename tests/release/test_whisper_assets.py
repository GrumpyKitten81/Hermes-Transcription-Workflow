import hashlib
import io
from pathlib import Path

import pytest
from scripts.install import whisper_assets


def test_failed_model_verification_never_publishes_or_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(
        whisper_assets.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"bad")
    )
    asset = {"url": "https://example.invalid/model", "sha256": hashlib.sha256(b"good").hexdigest()}
    target = tmp_path / "model.bin"
    with pytest.raises(ValueError, match="rejected"):
        whisper_assets.download(asset, target)
    assert list(tmp_path.iterdir()) == []
    target.write_bytes(b"existing")
    with pytest.raises(ValueError, match="preserved"):
        whisper_assets.download(asset, target)
    assert target.read_bytes() == b"existing"


def test_verified_download_is_reused_offline(tmp_path, monkeypatch):
    calls = []

    def fetch(*args, **kwargs):
        calls.append(args)
        return io.BytesIO(b"good")

    monkeypatch.setattr(whisper_assets.urllib.request, "urlopen", fetch)
    asset = {"url": "https://example.invalid/model", "sha256": hashlib.sha256(b"good").hexdigest()}
    target = tmp_path / "model.bin"
    whisper_assets.download(asset, target)
    whisper_assets.download(asset, target)
    assert target.read_bytes() == b"good"
    assert len(calls) == 1
    assert list(tmp_path.iterdir()) == [target]


def test_checkout_refuses_modified_sources_before_fetch(tmp_path, monkeypatch):
    calls = []

    def git(args, **kwargs):
        calls.append(args)
        return "https://github.com/ggml-org/whisper.cpp.git" if "remote" in args else " M file"

    monkeypatch.setattr(whisper_assets.subprocess, "check_output", git)
    with pytest.raises(ValueError, match="modifications"):
        whisper_assets.checkout(tmp_path, {"url": "https://github.com/ggml-org/whisper.cpp.git"})
    assert not any("fetch" in call for call in calls)


def test_all_setup_profiles_use_shared_integrity_check():
    root = Path(__file__).resolve().parents[2]
    for path in ["mac/setup_whisper_macos.sh", "ubuntu/setup_whisper_ubuntu.sh",
                 "termux/setup_whisper_termux.sh", "win/setup_whisper_windows.ps1"]:
        text = (root / "scripts" / path).read_text()
        assert "whisper_assets.py" in text
        assert "resolve/main" not in text
        assert "pull --ff-only" not in text


def test_checkout_installs_exact_commit_without_discarding_local_changes(tmp_path):
    import subprocess

    origin = tmp_path / "origin"
    origin.mkdir()
    subprocess.run(["git", "init", str(origin)], check=True, capture_output=True)
    (origin / "source.txt").write_text("pinned\n")
    subprocess.run(["git", "-C", str(origin), "add", "source.txt"], check=True)
    subprocess.run(
        ["git", "-C", str(origin), "-c", "user.name=Synthetic Test",
         "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
         "commit", "-m", "Synthetic source"],
        check=True, capture_output=True,
    )
    revision = subprocess.check_output(
        ["git", "-C", str(origin), "rev-parse", "HEAD"], text=True
    ).strip()
    home = tmp_path / "installed"
    source = {"url": origin.as_posix(), "revision": revision}
    whisper_assets.checkout(home, source)
    assert subprocess.check_output(
        ["git", "-C", str(home), "rev-parse", "HEAD"], text=True
    ).strip() == revision
    (home / "source.txt").write_text("local changes\n")
    with pytest.raises(ValueError, match="modifications"):
        whisper_assets.checkout(home, source)
    assert (home / "source.txt").read_text() == "local changes\n"
