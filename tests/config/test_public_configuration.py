import json
import os

import pytest

from audioanalysis.adapters.termux import upload
from audioanalysis.config.environment import capture_settings, load_environment, redact_secrets
from audioanalysis.config.profiles import parse_run_profile
from audioanalysis.config.routing import profile_summary


def test_termux_environment_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONFIG_PRIORITY_PROCESS", "")
    (tmp_path / ".env.termux").write_text(
        "CONFIG_PRIORITY_PROCESS=termux\nCONFIG_PRIORITY_FILE=termux\n", encoding="utf-8"
    )
    (tmp_path / ".env").write_text(
        "CONFIG_PRIORITY_PROCESS=base\nCONFIG_PRIORITY_FILE=base\nCONFIG_PRIORITY_BASE=base\n",
        encoding="utf-8",
    )
    for key in ("CONFIG_PRIORITY_FILE", "CONFIG_PRIORITY_BASE"):
        monkeypatch.delenv(key, raising=False)
    load_environment(termux=True)
    assert os.environ["CONFIG_PRIORITY_PROCESS"] == ""
    assert os.environ["CONFIG_PRIORITY_FILE"] == "termux"
    assert os.environ["CONFIG_PRIORITY_BASE"] == "base"


def test_profile_summary_removes_credentials(monkeypatch):
    sentinel = "test-secret-sentinel"
    monkeypatch.setenv("LOCAL_MODEL_API_KEY", "environment-key")
    profile = parse_run_profile(
        {
            "models": {
                "local": {
                    "model": "example",
                    "base_url": f"http://user:{sentinel}@localhost:1234/v1?token={sentinel}#{sentinel}",
                }
            },
            "steps": {"infer_label": "local"},
        },
        settings=capture_settings(),
    )
    assert profile.models["local"].api_key == "environment-key"
    assert sentinel not in json.dumps(profile_summary(profile))


def test_upload_requires_explicit_drive_destination(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GDRIVE_REMOTE", raising=False)
    monkeypatch.delenv("GDRIVE_BASE_DIR", raising=False)
    assert upload.main([], settings=capture_settings()) == 1
    assert "GDRIVE_REMOTE" in capsys.readouterr().err


def test_profile_rejects_embedded_key():
    with pytest.raises(ValueError, match="LOCAL_MODEL_API_KEY"):
        parse_run_profile(
            {"models": {"local": {"model": "x", "api_key": "secret"}}}, settings=capture_settings()
        )


def test_invalid_diagnostic_url():
    from audioanalysis.core.diagnostics import diagnostic_url

    assert diagnostic_url("http://[invalid") == "<invalid URL>"


def test_analysis_requires_drive(tmp_path, monkeypatch, capsys):
    from audioanalysis.adapters.termux import analysis

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GDRIVE_REMOTE", raising=False)
    monkeypatch.delenv("GDRIVE_BASE_DIR", raising=False)
    assert analysis.main([], settings=capture_settings()) == 1
    assert "GDRIVE_REMOTE" in capsys.readouterr().err


def test_sentinel_diagnostic_channels(tmp_path, monkeypatch, capsys):
    import traceback
    from urllib.error import URLError

    from audioanalysis.adapters.termux import analysis, mailer
    from audioanalysis.adapters.termux import transport as common
    from audioanalysis.config import routing as run_profile
    from audioanalysis.config.profiles import load_run_profile
    from audioanalysis.infrastructure import http as openai_rest

    sentinel = "test-secret-sentinel"
    monkeypatch.setenv("LOCAL_MODEL_API_KEY", sentinel)
    url = f"http://user:{sentinel}@localhost:1234/v1"
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "models": {"local": {"model": "example", "base_url": url}},
                "steps": {"infer_label": "local"},
            }
        )
    )
    print(
        json.dumps(
            run_profile.profile_summary(load_run_profile(profile, settings=capture_settings()))
        )
    )
    assert sentinel not in capsys.readouterr().out

    def fail(*args, **kwargs):
        raise URLError(url)

    monkeypatch.setattr(openai_rest, "urlopen", fail)
    with pytest.raises(openai_rest.OpenAIRestError) as raised:
        openai_rest.get_json("/models", base_url=url, settings=capture_settings())
    assert sentinel not in "".join(traceback.format_exception(raised.value))

    log = common.WorkflowRunLog(tmp_path / "a.wav", "a", tmp_path, settings=capture_settings())
    with pytest.raises(RuntimeError) as raised_rt:
        raise RuntimeError(sentinel)
    exc = raised_rt.value
    log.record_exception("test", exc)
    assert sentinel not in log.render_error_report(exc)
    (tmp_path / "rclone.log").write_text(sentinel)
    attachment = analysis._rclone_log_for_mail(tmp_path, settings=capture_settings())
    assert sentinel not in attachment.read_text()
    sent = []

    class SMTP:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self, *, settings=None, services=None):
            return self

        def __exit__(self, *args, settings=None, services=None):
            pass

        def starttls(self, *, settings=None, services=None):
            pass

        def login(self, *args, settings=None, services=None):
            pass

        def send_message(self, msg, *, settings=None, services=None):
            sent.append(msg)

    monkeypatch.setattr(mailer.smtplib, "SMTP", SMTP)
    for key in ("MAIL_FROM", "MAIL_TO", "MAIL_APP_PASSWORD"):
        monkeypatch.setenv(key, "dummy")
    analysis.send_workflow_error_mail(
        tmp_path / "a.wav",
        "a",
        exc,
        tmp_path / "error.md",
        [attachment],
        common.Notifier(False, settings=capture_settings()),
        log,
        settings=capture_settings(),
    )
    assert sent and sentinel not in sent[0].as_string()


def test_model_slots_resolve_distinct_secret_environment_variables(monkeypatch):
    monkeypatch.setenv("TEST_SLOT_A_KEY", "synthetic-key-a")
    monkeypatch.setenv("TEST_SLOT_B_KEY", "synthetic-key-b")
    monkeypatch.setenv("LOCAL_MODEL_API_KEY", "synthetic-global-key")
    profile = parse_run_profile(
        {
            "models": {
                "a": {"model": "a", "api_key_env": "TEST_SLOT_A_KEY"},
                "b": {"model": "b", "api_key_env": "TEST_SLOT_B_KEY"},
            }
        },
        settings=capture_settings(),
    )
    assert profile.models["a"].api_key == "synthetic-key-a"
    assert profile.models["b"].api_key == "synthetic-key-b"
    summary = json.dumps(profile_summary(profile))
    assert "synthetic-key-" not in summary
    assert redact_secrets(
        "provider echoed synthetic-key-a / synthetic-key-b", settings=capture_settings()
    ) == ("provider echoed [redacted] / [redacted]")


@pytest.mark.parametrize("name", ["MISSING_TEST_SLOT_KEY", "", "BAD-NAME", 123])
def test_invalid_or_missing_slot_secret_is_explicit(monkeypatch, name):
    monkeypatch.delenv("MISSING_TEST_SLOT_KEY", raising=False)
    with pytest.raises(ValueError):
        parse_run_profile(
            {"models": {"a": {"model": "a", "api_key_env": name}}}, settings=capture_settings()
        )
