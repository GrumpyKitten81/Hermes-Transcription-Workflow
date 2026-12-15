"""Detached job supervisor shared by users and agent integrations."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from audioanalysis.config.workflow import resolve_config
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

TERMINAL = {"completed", "partial", "failed", "rejected", "timed_out", "cancelled"}


def status(
    path: Path,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or not isinstance(state.get("status"), str):
            raise ValueError("Invalid state")
    except (OSError, ValueError):
        return {"status": "unknown", "message": "Job state cannot be verified"}
    if state.get("status") in {"starting", "running"}:
        if state.get("pid"):
            if (
                not state.get("identity")
                or services.processes.identity(state["pid"], settings=settings) != state["identity"]
            ):
                state["status"] = "unknown"
        elif time.time() - state.get("created", 0) > 30:
            state["status"] = "unknown"
    elif state["status"] not in TERMINAL | {"unknown"}:
        state["status"] = "unknown"
    return {key: value for key, value in state.items() if key != "command"}


def start(
    args, *, settings: RuntimeSettings = DEFAULT_SETTINGS, services: Services = DEFAULT_SERVICES
):
    config = resolve_config(args, settings=settings)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("Job timeout must be a positive finite number")
    sources = [Path(p).expanduser().resolve() for p in args.audio_paths]
    for source in sources:
        if not source.exists():
            raise FileNotFoundError(f"Input missing: {source}")
    output = config.output_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("A background job requires a new empty output directory; inspect old jobs")
    output.mkdir(parents=True, exist_ok=True)
    directory = output / ".job"
    directory.mkdir()  # Atomic claim: a second start cannot overwrite the first job.
    path = directory / "state.json"
    command = [sys.executable, "-m", "audioanalysis.cli", "run"]
    for key, value in asdict(config).items():
        option = key.replace("_", "-")
        if isinstance(value, bool):
            command.append("--" + ("" if value else "no-") + option)
        elif value is not None:
            command.extend(["--" + option, str(value)])
        elif key in {"archive_dir", "delivery_dir", "evaluations_config"}:
            command.extend(["--" + option, "false"])
    for override in args.model_slot:
        command.extend(["--model-slot", override])
    if args.input_root:
        command.extend(["--input-root", str(Path(args.input_root).resolve())])
    command.append("--")
    command.extend(str(p) for p in sources)
    state = {
        "job_id": uuid.uuid4().hex,
        "status": "starting",
        "created": time.time(),
        "timeout": args.timeout,
        "output": str(output),
        "state_file": str(path),
        "log": str(directory / "run.log"),
        "command": command,
        "cwd": str(Path.cwd()),
    }
    services.storage.write_json(path, state)
    try:
        with Path(state["log"]).open("ab") as log:
            kwargs = (
                {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
                if os.name == "nt"
                else {"start_new_session": True}
            )
            subprocess.Popen(
                [sys.executable, "-m", "audioanalysis.cli.worker", str(path)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                shell=False,
                env=dict(settings),
                **kwargs,
            )
    except OSError as exc:
        state.update(status="failed", message=str(exc))
        services.storage.write_json(path, state)
    return status(path, settings=settings, services=services)


def result_for(output: Path, code: int) -> tuple[str, list[str], str]:
    operations = list((output / ".operations").glob("*.json"))
    if len(operations) != 1:
        return "failed", [], "Expected exactly one operation report"
    report = json.loads(operations[0].read_text(encoding="utf-8"))
    value = report.get("status")
    if not isinstance(value, str) or value not in {"completed", "partial", "failed"}:
        return "failed", [], "Invalid operation report"
    artifacts = [str(operations[0])]
    for entry in report.get("files", []):
        if entry.get("run_dir"):
            run = Path(entry["run_dir"])
            if not run.resolve().is_relative_to(output.resolve()):
                return "failed", [], "Run location is outside job output"
            if value == "completed" and not (run / "execution_report.json").is_file():
                return "failed", [], "Missing execution report"
            if entry["status"] in {"ok", "partial"}:
                execution = json.loads((run / "execution_report.json").read_text(encoding="utf-8"))
                if (
                    execution.get("status") != entry["status"]
                    or execution.get("version") != 1
                    or not isinstance(execution.get("steps"), list)
                    or not isinstance(execution.get("errors"), list)
                    or not isinstance(execution.get("artifacts"), dict)
                ):
                    return "failed", [], "Invalid or contradictory execution report"
                if not (run / "transcript_bereinigt.txt").is_file():
                    return "failed", [], "Missing corrected transcript"
            # Failed runs can still contain useful transcripts; status remains unsuccessful.
            artifacts.extend(str(p) for p in run.iterdir() if p.is_file())
    if value == "completed" and code != 0:
        return "failed", artifacts, "Exit code contradicts operation report"
    if report.get("files") and all(e.get("status") == "rejected" for e in report["files"]):
        value = "rejected"
    return value, sorted(artifacts), "; ".join(report.get("errors", []))


def run_worker(
    path: Path,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
):
    with services.storage.file_lock(path.parent / ".supervisor.lock"):
        state = json.loads(path.read_text(encoding="utf-8"))
        state.update(
            pid=os.getpid(),
            identity=services.processes.identity(os.getpid(), settings=settings),
            status="running",
        )
        if not state["identity"]:
            state.update(status="unknown", message="Cannot verify supervisor identity")
            services.storage.write_json(path, state)
            return
        services.storage.write_json(path, state)
        tree = None
        inhibitor = None
        child = None
        try:
            with Path(state["log"]).open("ab") as log:
                options = (
                    {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                    if os.name == "nt"
                    else {"start_new_session": True}
                )
                child = subprocess.Popen(
                    state["command"],
                    env=dict(settings),
                    cwd=state["cwd"],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    shell=False,
                    **options,
                )
                tree = services.processes.process_tree(child)
                state.update(
                    child_pid=child.pid,
                    child_identity=services.processes.identity(child.pid, settings=settings),
                )
                services.storage.write_json(path, state)
                if sys.platform == "darwin":
                    inhibitor = subprocess.Popen(
                        ["/usr/bin/caffeinate", "-i", "-w", str(child.pid)]
                    )
                deadline = time.monotonic() + state["timeout"]
                while child.poll() is None:
                    cancel = (path.parent / "cancel.json").exists()
                    if cancel or time.monotonic() >= deadline:
                        state["status"] = (
                            ("cancelled" if cancel else "timed_out") if tree.stop() else "unknown"
                        )
                        break
                    time.sleep(0.2)
                else:
                    state["exit_code"] = child.returncode
                    state["status"], state["artifacts"], state["message"] = result_for(
                        Path(state["output"]), child.returncode
                    )
                    if tree.alive() and not tree.stop():
                        state.update(status="unknown", message="Child processes remain alive")
        except Exception as exc:
            stopped = tree.stop() if tree else child is None
            if child is not None and tree is None:
                child.kill()
                child.wait()
            state.update(status="failed" if stopped else "unknown", message=str(exc))
        finally:
            if tree:
                tree.close()
            if inhibitor:
                inhibitor.terminate()
                inhibitor.wait()
            services.storage.write_json(path, state)


def cancel(
    path: Path,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
):
    state = status(path, settings=settings, services=services)
    if state["status"] in TERMINAL:
        return state
    if state["status"] == "unknown":
        raise ValueError("Job identity is unknown; inspect before taking action")
    services.storage.write_json(path.parent / "cancel.json", {"requested": time.time()})
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        state = status(path, settings=settings, services=services)
        if state["status"] not in {"starting", "running"}:
            break
        time.sleep(0.2)
    return state
