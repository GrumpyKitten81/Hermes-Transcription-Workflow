from email.message import EmailMessage

import pytest

from audioanalysis.adapters.termux import mailer as send_mail_module
from audioanalysis.config.environment import capture_settings


class FakeSMTP:
    sent_message: EmailMessage | None = None
    login_args: tuple[str, str] | None = None

    def __init__(
        self, host: str, port: int, timeout: float | None = None, *, settings=None, services=None
    ):
        self.host = host
        self.port = port
        self.timeout = timeout

    def __enter__(self, *, settings=None, services=None):
        return self

    def __exit__(self, exc_type, exc, tb, *, settings=None, services=None):
        return False

    def starttls(self, *, settings=None, services=None):
        self.started_tls = True

    def login(self, mail_from: str, password: str, *, settings=None, services=None):
        FakeSMTP.login_args = (mail_from, password)

    def send_message(self, message: EmailMessage, *, settings=None, services=None):
        FakeSMTP.sent_message = message


def test_send_mail_requires_env(monkeypatch):
    monkeypatch.delenv("MAIL_FROM", raising=False)
    monkeypatch.delenv("MAIL_TO", raising=False)
    monkeypatch.delenv("MAIL_APP_PASSWORD", raising=False)

    with pytest.raises(RuntimeError, match="MAIL_FROM"):
        send_mail_module.send_mail("subject", "body", settings=capture_settings())


def test_send_mail_attaches_markdown_reports(tmp_path, monkeypatch):
    FakeSMTP.sent_message = None
    FakeSMTP.login_args = None
    report = tmp_path / "report.md"
    report.write_text("# Report", encoding="utf-8")

    monkeypatch.setenv("MAIL_FROM", "from@example.com")
    monkeypatch.setenv("MAIL_TO", "to@example.com")
    monkeypatch.setenv("MAIL_APP_PASSWORD", "secret")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "2525")
    monkeypatch.setattr(send_mail_module.smtplib, "SMTP", FakeSMTP)

    send_mail_module.send_mail(
        "subject", "body", attachment_paths=[report], settings=capture_settings()
    )

    assert FakeSMTP.login_args == ("from@example.com", "secret")
    assert FakeSMTP.sent_message is not None
    assert FakeSMTP.sent_message["To"] == "to@example.com"
    attachments = list(FakeSMTP.sent_message.iter_attachments())
    assert len(attachments) == 1
    assert attachments[0].get_filename() == "report.md"


def test_send_mail_attaches_plain_text_transcript(tmp_path, monkeypatch):
    FakeSMTP.sent_message = None
    transcript = tmp_path / "recording_DE_20260101_transcript.txt"
    transcript.write_text("Full transcript text.", encoding="utf-8")

    monkeypatch.setenv("MAIL_FROM", "from@example.com")
    monkeypatch.setenv("MAIL_TO", "to@example.com")
    monkeypatch.setenv("MAIL_APP_PASSWORD", "secret")
    monkeypatch.setattr(send_mail_module.smtplib, "SMTP", FakeSMTP)

    send_mail_module.send_mail(
        "subject", "body", attachment_paths=[transcript], settings=capture_settings()
    )

    attachments = list(FakeSMTP.sent_message.iter_attachments())
    assert len(attachments) == 1
    assert attachments[0].get_filename() == transcript.name
    assert attachments[0].get_content_type() == "text/plain"
