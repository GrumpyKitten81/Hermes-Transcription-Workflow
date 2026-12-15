"""Owned process trees and stable process identities on desktop platforms."""

from __future__ import annotations

import os
import signal
import subprocess
import time

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def identity(pid: int, *, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str | None:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(
                wintypes.HANDLE(handle), *[ctypes.byref(t) for t in times]
            ):
                return None
            return str(times[0].dwHighDateTime << 32 | times[0].dwLowDateTime)
        finally:
            kernel.CloseHandle(wintypes.HANDLE(handle))
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "lstart="],
            capture_output=True,
            text=True,
            timeout=5,
            env={**settings, "LC_ALL": "C", "TZ": "UTC"},
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


class ProcessTree:
    """An owned POSIX session or Windows Job Object; never kill a looked-up PID."""

    def __init__(self, process):
        self.process = process
        self.handle = None
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
            self.handle = self.kernel.CreateJobObjectW(None, None)

            class BasicLimit(ctypes.Structure):
                _fields_ = [
                    ("user", ctypes.c_longlong),
                    ("job", ctypes.c_longlong),
                    ("flags", wintypes.DWORD),
                    ("minimum", ctypes.c_size_t),
                    ("maximum", ctypes.c_size_t),
                    ("active", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t),
                    ("priority", wintypes.DWORD),
                    ("scheduling", wintypes.DWORD),
                ]

            class ExtendedLimit(ctypes.Structure):
                _fields_ = [
                    ("basic", BasicLimit),
                    ("io", ctypes.c_ulonglong * 6),
                    ("process_memory", ctypes.c_size_t),
                    ("job_memory", ctypes.c_size_t),
                    ("peak_process", ctypes.c_size_t),
                    ("peak_job", ctypes.c_size_t),
                ]

            limits = ExtendedLimit()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            configured = self.handle and self.kernel.SetInformationJobObject(
                wintypes.HANDLE(self.handle), 9, ctypes.byref(limits), ctypes.sizeof(limits)
            )
            if not configured or not self.kernel.AssignProcessToJobObject(
                wintypes.HANDLE(self.handle), wintypes.HANDLE(int(process._handle))
            ):
                if self.handle:
                    self.kernel.CloseHandle(wintypes.HANDLE(self.handle))
                raise OSError("Cannot establish owned Windows process job")

    def alive(self):
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class Accounting(ctypes.Structure):
                _fields_ = [
                    (name, ctypes.c_longlong)
                    for name in ("user", "kernel", "period_user", "period_kernel")
                ] + [(name, wintypes.DWORD) for name in ("faults", "total", "active", "terminated")]

            info = Accounting()
            if not self.kernel.QueryInformationJobObject(
                wintypes.HANDLE(self.handle), 1, ctypes.byref(info), ctypes.sizeof(info), None
            ):
                return True
            return bool(info.active)
        try:
            os.killpg(self.process.pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def stop(self):
        if os.name == "nt":
            from ctypes import wintypes

            if not self.kernel.TerminateJobObject(wintypes.HANDLE(self.handle), 1):
                return False
        else:
            for sig, duration in ((signal.SIGTERM, 3), (signal.SIGKILL, 3)):
                if not self.alive():
                    break
                try:
                    os.killpg(self.process.pid, sig)
                except ProcessLookupError:
                    break
                deadline = time.monotonic() + duration
                while self.alive() and time.monotonic() < deadline:
                    self.process.poll()
                    time.sleep(0.1)
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return False
        deadline = time.monotonic() + 3
        while self.alive() and time.monotonic() < deadline:
            time.sleep(0.1)
        return not self.alive()

    def close(self):
        if self.handle:
            from ctypes import wintypes

            self.kernel.CloseHandle(wintypes.HANDLE(self.handle))
            self.handle = None
