"""Background processes started by Studio (runs and benchmark setup).

Each job runs in its own process group with stdout/stderr in a log file. A
reaper thread collects exit codes so finished jobs never linger as zombies,
and the exit code is persisted next to the job record.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evoab.records.artifacts.run import write_json_atomic

_lock = threading.Lock()
_children: dict[int, tuple[subprocess.Popen, Path]] = {}
_reaper_started = False

# A job must have a durable launch record before its command can run.
_WAIT_FOR_RECORD = """
import os
import sys
with os.fdopen(int(sys.argv[1]), "rb") as gate:
    if not gate.read(1):
        sys.exit(1)
os.execvp(sys.argv[2], sys.argv[2:])
"""


def _reap_forever() -> None:
    while True:
        time.sleep(1.0)
        with _lock:
            items = list(_children.items())
        for pid, (process, record_path) in items:
            code = process.poll()
            if code is None:
                continue
            with _lock:
                _children.pop(pid, None)
            update_record(record_path, exit_code=code, finished_at=time.time())


def _ensure_reaper() -> None:
    global _reaper_started
    with _lock:
        if _reaper_started:
            return
        _reaper_started = True
    threading.Thread(target=_reap_forever, name="evoab-studio-reaper", daemon=True).start()


def _start_ticks(pid: int) -> str | None:
    """Kernel start time of a process, to tell it apart from a later process reusing its PID."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # Field 22 (starttime); the command name in field 2 may contain spaces, so split after ')'.
    return stat.rsplit(")", 1)[-1].split()[19]


def read_record(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def update_record(path: Path, **fields: Any) -> None:
    record = read_record(path) or {}
    record.update(fields)
    write_json_atomic(path, record)


def start(command: list[str], record_path: Path, env: dict[str, str] | None = None, *,
          pass_fds: tuple[int, ...] = (), before_release: Callable[[], None] | None = None, **fields: Any) -> int:
    """Start ``command`` in a new process group and write its record."""
    _ensure_reaper()
    record_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = record_path.with_suffix(".log")
    with log_path.open("w", encoding="utf-8") as log:
        reader, writer = os.pipe()
        with os.fdopen(reader, "rb") as gate, os.fdopen(writer, "wb", buffering=0) as ready:
            process = subprocess.Popen(
                [sys.executable, "-IS", "-c", _WAIT_FOR_RECORD, str(reader), *command],
                stdout=log, stderr=subprocess.STDOUT, env=env,
                pass_fds=(*pass_fds, reader), start_new_session=True,
            )
            gate.close()
            recorded = False
            admitted = False
            try:
                record = {"pid": process.pid, "pid_start": _start_ticks(process.pid), "started_at": time.time(),
                          "exit_code": None, **fields}
                write_json_atomic(record_path, record)
                recorded = True
                if before_release is not None:
                    before_release()
                    admitted = True
                ready.write(b"1")
            except BaseException as error:
                ready.close()
                code = process.wait()
                if recorded:
                    try:
                        update_record(record_path, exit_code=code, finished_at=time.time(), worker_released=False,
                                      admission_completed=admitted, error=f"Worker was not released: {error}")
                    except OSError:
                        logging.getLogger(__name__).exception("Could not update failed launch %s", record_path)
                raise
    with _lock:
        _children[process.pid] = (process, record_path)
    return process.pid


def is_running(record: dict[str, Any]) -> bool:
    """True while the job's process exists and has not reported an exit code."""
    if record.get("exit_code") is not None:
        return False
    try:
        pid = int(record["pid"])
        os.kill(pid, 0)
    except (OSError, KeyError, TypeError, ValueError):
        return False
    # After a restart the PID may belong to an unrelated process.
    expected = record.get("pid_start")
    return expected is None or _start_ticks(pid) == expected


def interrupt(record: dict[str, Any]) -> None:
    """Ask the job's process group to stop; SIGINT lets the CLI clean up services."""
    if not is_running(record):
        raise ProcessLookupError("job is no longer running")
    os.killpg(int(record["pid"]), signal.SIGINT)


def log_tail(record_path: Path, lines: int = 40) -> str:
    try:
        text = record_path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])
