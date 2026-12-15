import os
import subprocess
import sys
import time

import pytest

from audioanalysis.config.environment import capture_settings
from audioanalysis.infrastructure.model_locks import model_lock_path

WORKER = """
import sys
from pathlib import Path
from audioanalysis.adapters.llm import completion as local_llm, routing as model_manager
from audioanalysis.config.environment import capture_settings
from audioanalysis.config.profiles import parse_run_profile

name, events = sys.argv[1:]
profile = parse_run_profile({'models': {name: {
    'model': 'synthetic', 'base_url': 'http://localhost:1234/v1'}},
    'steps': {'correct_transcript': name}})
model_manager.ensure_lm_studio_ready_for_config = lambda config, **kwargs: 125000
model_manager.should_run_worker_probe = lambda **kwargs: False

def request(**kwargs):
    with Path(events).open('a') as handle:
        handle.write(name + '\\n')
    print('REQUEST', flush=True)
    if name == 'first':
        sys.stdin.readline()
    return {'choices': [{'message': {'content': 'ok'}, 'finish_reason': 'stop'}]}

local_llm.create_chat_completion = request
print('READY', flush=True)
manager = model_manager.ProfileModelRouter(profile, settings=capture_settings())
model = manager.model_for_step('correct_transcript')
assert local_llm.complete_text('system', 'text', model=model) == 'ok'
"""


def test_resource_identity_ignores_slot_names_and_localhost_alias():
    path = model_lock_path("http://localhost:1234/v1/", "model", settings=capture_settings())
    assert path == model_lock_path("http://127.0.0.1:1234/v1", "model", settings=capture_settings())
    assert path != model_lock_path("http://127.0.0.1:1234/v1", "other", settings=capture_settings())
    assert path != model_lock_path("http://127.0.0.1:8080/v1", "model", settings=capture_settings())


@pytest.mark.parametrize("kill_owner", [False, True])
def test_independent_processes_serialize_requests_and_release_on_exit(tmp_path, kill_owner):
    events = tmp_path / "requests.txt"
    processes = []
    try:
        for name in ("first", "second"):
            child = subprocess.Popen(
                [sys.executable, "-u", "-c", WORKER, name, str(events)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=os.environ.copy(),
            )
            processes.append(child)
            assert child.stdout.readline().strip() == "READY"
            if name == "first":
                assert child.stdout.readline().strip() == "REQUEST"
        first, second = processes
        time.sleep(0.2)
        assert second.poll() is None
        assert events.read_text().splitlines() == ["first"]
        if kill_owner:
            first.kill()
            first.communicate(timeout=10)
        else:
            first.communicate(input="continue\n", timeout=10)
            assert first.returncode == 0
        stdout, stderr = second.communicate(timeout=15)
        assert second.returncode == 0, stderr
        assert "REQUEST" in stdout
        assert events.read_text().splitlines() == ["first", "second"]
    finally:
        for child in processes:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=10)


def test_different_models_can_request_while_another_model_is_locked(tmp_path):
    events = tmp_path / "requests.txt"
    first = subprocess.Popen(
        [sys.executable, "-u", "-c", WORKER, "first", str(events)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=os.environ.copy(),
    )
    try:
        assert first.stdout.readline().strip() == "READY"
        assert first.stdout.readline().strip() == "REQUEST"
        other_model = WORKER.replace("'model': 'synthetic'", "'model': 'independent'")
        second = subprocess.run(
            [sys.executable, "-u", "-c", other_model, "second", str(events)],
            capture_output=True,
            text=True,
            timeout=15,
            env=os.environ.copy(),
        )
        assert second.returncode == 0, second.stderr
        assert "REQUEST" in second.stdout
        assert first.poll() is None
        assert events.read_text().splitlines() == ["first", "second"]
    finally:
        if first.poll() is None:
            first.kill()
        first.communicate(timeout=10)
