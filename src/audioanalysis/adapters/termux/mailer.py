import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Iterable

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def _required_env(name: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    value = settings.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def send_mail(
    subject: str,
    body: str,
    attachment_path: str | None = None,
    attachment_paths: Iterable[str | Path] | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> None:
    smtp_host = settings.get("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(settings.get("SMTP_PORT", "587"))
    mail_from = _required_env("MAIL_FROM", settings=settings)
    mail_to = _required_env("MAIL_TO", settings=settings)
    app_password = _required_env("MAIL_APP_PASSWORD", settings=settings)

    msg = EmailMessage()
    msg["From"] = mail_from
    msg["To"] = mail_to
    msg["Subject"] = subject
    msg.set_content(body)

    paths: list[str | Path] = []
    if attachment_path:
        paths.append(attachment_path)
    if attachment_paths:
        paths.extend(attachment_paths)

    def attachment_mime(path: Path) -> tuple[str, str]:
        suffix = path.suffix.lower()
        if suffix == ".md":
            return "text", "markdown"
        if suffix == ".txt":
            return "text", "plain"
        return "application", "octet-stream"

    for attachment in paths:
        path = Path(attachment)
        data = path.read_bytes()
        maintype, subtype = attachment_mime(path)
        msg.add_attachment(
            data,
            maintype=maintype,
            subtype=subtype,
            filename=path.name,
        )

    smtp_timeout = float(settings.get("SMTP_TIMEOUT", "60"))
    with smtplib.SMTP(smtp_host, smtp_port, timeout=smtp_timeout) as smtp:
        smtp.starttls()
        smtp.login(mail_from, app_password)
        smtp.send_message(msg)


if __name__ == "__main__":
    send_mail(
        subject="Termux Workflow Test",
        body="This is a test email from the Android Termux workflow.",
    )
