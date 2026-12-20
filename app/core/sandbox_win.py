"""Windows Job Object resource-capped subprocess execution (memory, process count, kill-on-close)."""

from __future__ import annotations

import ctypes
import os
import subprocess
from ctypes import wintypes
from pathlib import Path
from typing import Dict, List, Optional

JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JobObjectExtendedLimitInformation = 9


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def run_in_windows_job(
    cmd: List[str],
    *,
    cwd: Path,
    env: Dict[str, str],
    timeout_sec: int = 30,
    max_memory_mb: int = 512,
    max_processes: int = 4,
) -> Dict[str, object]:
    """Run an approved command inside a Windows Job Object enforcing memory, process-count, and lifetime limits.

    NOTE: Job Objects provide OS resource containment & orphan cleanup — NOT full VM/container isolation.
    Untrusted third-party projects still require manual review or Windows Sandbox.
    """
    if os.name != "nt":
        p = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout_sec)
        return {"ok": p.returncode == 0, "exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr, "sandbox": "basic_subprocess"}

    kernel32 = ctypes.windll.kernel32
    job = kernel32.CreateJobObjectW(None, None)
    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = (
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        | JOB_OBJECT_LIMIT_PROCESS_MEMORY
    )
    info.BasicLimitInformation.ActiveProcessLimit = max(1, int(max_processes))
    info.ProcessMemoryLimit = max(64, int(max_memory_mb)) * 1024 * 1024

    job_active = False
    if job:
        ok_set = kernel32.SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info))
        job_active = bool(ok_set)

    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if job_active:
            h_proc = int(proc._handle)
            kernel32.AssignProcessToJobObject(job, h_proc)
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "sandbox": f"windows_job_object(mem<={max_memory_mb}MB,procs<={max_processes})" if job_active else "subprocess_only",
        }
    except subprocess.TimeoutExpired:
        if proc:
            proc.kill()
            proc.communicate()
        return {"ok": False, "exit_code": -2, "stdout": "", "stderr": f"Timed out after {timeout_sec}s (process tree terminated).", "sandbox": "windows_job_object"}
    finally:
        if job:
            kernel32.CloseHandle(job)
