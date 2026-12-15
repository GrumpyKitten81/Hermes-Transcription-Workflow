import os
import socket
import sys

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "posix_only: requires Unix shell stubs or process groups")
    config.addinivalue_line("markers", "linux_only: runs only on Linux (Ubuntu scripts)")


def pytest_collection_modifyitems(items):
    if sys.platform == "win32":
        windows_skip = pytest.mark.skip(reason="Requires POSIX shell stubs or process groups")
        for item in items:
            if "posix_only" in item.keywords:
                item.add_marker(windows_skip)
    if sys.platform.startswith("linux"):
        return
    skip = pytest.mark.skip(reason=f"Linux-only test, platform is {sys.platform}")
    for item in items:
        if "linux_only" in item.keywords:
            item.add_marker(skip)


# Environment-loading tests restore their process inputs after each case.
@pytest.fixture(autouse=True)
def _restore_environ():
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)


@pytest.fixture(autouse=True)
def _isolated_model_locks(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIOANALYSIS_LOCK_DIR", str(tmp_path / "model-locks"))


@pytest.fixture(autouse=True)
def _deny_unexpected_http(monkeypatch):
    from audioanalysis.infrastructure import http

    def reject(*args, **kwargs):
        raise AssertionError("Unexpected HTTP request in synthetic tests; inject a backend")

    monkeypatch.setattr(http, "urlopen", reject)


@pytest.fixture(autouse=True)
def _deny_live_socket_connections(monkeypatch):
    def reject(_socket, address):
        pytest.fail(f"Synthetic tests must mock network connections: {address}")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
