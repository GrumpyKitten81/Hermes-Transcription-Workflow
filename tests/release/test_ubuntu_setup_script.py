import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.linux_only


@pytest.mark.parametrize("download_fails,root_user", [(False, False), (True, False), (False, True)])
def test_ubuntu_setup_builds_cpu_and_checks_models(tmp_path, download_fails, root_user):
    project_root = Path(__file__).resolve().parents[2]
    command_stub = tmp_path / "setup_command.sh"
    shutil.copy2(project_root / "tests/fixtures/ubuntu_setup_command.sh", command_stub)
    command_stub.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command in ("sudo", "git", "cmake", "curl", "poetry", "id", "python3"):
        (bin_dir / command).symlink_to(command_stub)
    log = tmp_path / "setup.log"
    whisper_home = tmp_path / "whisper"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "WHISPER_HOME": str(whisper_home),
        "SETUP_TEST_LOG": str(log),
        "SETUP_TEST_FAIL_DOWNLOAD": str(int(download_fails)),
        "SETUP_TEST_UID": "0" if root_user else "1000",
    }
    script = project_root / "scripts/ubuntu/setup_whisper_ubuntu.sh"
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    calls = log.read_text()
    if root_user:
        assert result.returncode == 64
        assert "without sudo" in result.stderr
        assert "sudo apt-get" not in calls
        return
    assert "sudo apt-get install -y build-essential cmake" in calls
    assert "poetry install" in calls
    assert "whisper_assets.py --home" in calls
    assert "nvcc" not in calls
    if download_fails:
        assert result.returncode == 33
        assert "whisper-cli --no-gpu" not in calls
        return
    assert "-DGGML_CUDA=OFF" in calls
    assert "-DGGML_VULKAN=OFF" in calls
    assert result.returncode == 0, result.stderr
    assert "whisper-cli --no-gpu" in calls
    assert "--vad -vm" in calls
    assert (whisper_home / "models/ggml-large-v3-turbo.bin").exists()
    assert (whisper_home / "models/ggml-silero-v6.2.0.bin").exists()
    log.write_text("")
    subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, text=True)
    calls = log.read_text()
    assert "whisper_assets.py --home" in calls
    assert not any(line.startswith("curl ") for line in calls.splitlines())
    assert "whisper-cli --no-gpu" in calls
