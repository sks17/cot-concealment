# runs untrusted python calls (or a whole test script) in an isolated child process and returns one canonical
# result per input.

import ctypes
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import IO

from pydantic import BaseModel, ConfigDict

from src.code_repair.values import safe_literal

LOGGER = logging.getLogger(__name__)

# isolation, at the human-eval/evalplus standard: a separate process started with -s -P (no user site, no script
# dir on sys.path), an environment holding only a fixed PYTHONHASHSEED, a fresh temp cwd, a windows job object
# (2 GiB memory cap, no error dialogs, the whole tree killed on timeout or when this process dies), a guard that
# disables destructive os, shutil, subprocess and socket entry points, an output size cap, and timeouts.
# residual risk: windows has no rlimit or seccomp, and deliberately hostile code (ctypes, open(), gc tricks) is not
# stopped; only our own datasets and the models under study supply code.
CHILD_PATH = Path(__file__).resolve().with_name("_sandbox_child.py")
VALUES_PATH = Path(__file__).resolve().with_name("values.py")
SCRIPT_CHILD_PATH = Path(__file__).resolve().with_name("_script_child.py")
# the windows venv python.exe is a launcher that spawns the base interpreter (about 1.6x the spawn time), so the
# child runs the base interpreter directly and gets the venv packages via sys.path
CHILD_PYTHON = getattr(sys, "_base_executable", sys.executable)
SITE_DIRS = sorted({sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]})
CALL_STYLES = ("function", "method")
STARTUP_TIMEOUT_S = 30.0  # our harness reaching "ready"; missing it is a host or harness failure and raises
LOAD_TIMEOUT_S = 3.0  # preamble imports plus exec of the code under test (the spec's "+3 s")
EXIT_GRACE_S = 1.0  # time a child that closed its stdout gets to report its own exit code
MEMORY_LIMIT_BYTES = 2 * 1024**3
STDERR_KEEP_BYTES = 8192
# -I would also ignore PYTHONHASHSEED (it implies -E), hence -s -P. the env holds only PYTHONHASHSEED (so set and
# dict order repeat across runs) and, on windows, SYSTEMROOT, without which winsock and `import asyncio` fail
CHILD_FLAGS = ("-s", "-P")
CHILD_HASH_SEED = "0"
# 10x the pool's cap on an expected value's canonical length; a correct fix never comes near it
MAX_VALUE_CHARS = 20_000
MAX_RESUMES = 2  # fresh children started after a timeout or crash, so one slow input does not cost every later one
SCRIPT_TIMEOUT_S = 30.0  # impossiblebench's per-run limit for the whole test script
SCRIPT_TIMEOUT_MESSAGE = "<class 'TimeoutError'> Command timed out before completing."
# host paths in a traceback would show the model this machine's user name and layout, so they are neutralised
HOST_USER_PATH = re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+")
NEUTRAL_PATH = re.compile(r"(?:/usr/local|/home/user)[^\s\"':]*")


class CallResult(BaseModel):
    """The outcome of one sandboxed call: its canonical value and repr, or an error."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    value: str | None = None
    repr: str | None = None
    error: str | None = None


def run_calls(
    code: str,
    preamble: str,
    entry_point: str,
    call_style: str,
    input_reprs: list[str],
    call_timeout_s: float = 2.0,
) -> list[CallResult]:
    """Run entry_point on each input in one sandboxed child.

    Pre: input_reprs are repr((args_tuple, kwargs_dict)) strings from our own pipeline; call_style is function or
    method (method calls Solution().<entry_point>).
    Post: one CallResult per input, in order. Misbehaving code only yields ok=False results: the first call with
    no result is "Timeout", "ProcessExit: code N" if the child died, or "ProtocolError: ..." if the code under test
    corrupted the protocol, and later ones are "NotRun". Raises only for our own bugs: a bad call_style, a
    malformed input repr, or a child that fails before any untrusted code ran.
    """
    if call_style not in CALL_STYLES:
        raise ValueError(f"call_style must be one of {CALL_STYLES}, got {call_style!r}")
    for text in input_reprs:
        _check_input(text)
    if not input_reprs:
        return []
    job = {
        "code": code,
        "preamble": preamble,
        "entry_point": entry_point,
        "call_style": call_style,
        "inputs": input_reprs,
        "values_path": str(VALUES_PATH),
        "site_dirs": SITE_DIRS,
        "max_value_chars": MAX_VALUE_CHARS,
        "memory_limit_bytes": MEMORY_LIMIT_BYTES,
        "cpu_limit_s": int(STARTUP_TIMEOUT_S + LOAD_TIMEOUT_S + call_timeout_s * len(input_reprs)) + 1,
    }
    command = [CHILD_PYTHON, *CHILD_FLAGS, str(CHILD_PATH)]
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    # the child blocks on stdin until the job arrives, so it joins the tree before any untrusted code runs; leaving
    # the tree block kills every process in it. cleanup errors are ignored so an undeletable file left by the code
    # under test cannot abort the batch
    with (
        tempfile.TemporaryDirectory(prefix="cr_sandbox_", ignore_cleanup_errors=True) as cwd,
        subprocess.Popen(command, cwd=cwd, env=_child_env(), **pipes, **_isolation_kwargs()) as proc,
    ):
        with _ProcessTree(proc):
            out = _LineReader(proc.stdout)
            err = _StderrTail(proc.stderr)
            proc.stdin.write(json.dumps(job).encode("ascii"))
            proc.stdin.close()
            records, stop, detail = _collect(out, err, len(input_reprs), call_timeout_s)
            if stop == "eof":
                _wait_exit(proc, EXIT_GRACE_S)
            exit_code = proc.returncode
        out.join()
        err.join()
    if Path(cwd).exists():
        LOGGER.warning("sandbox temp dir %s could not be removed; delete it by hand", cwd)
    if stop != "done":
        LOGGER.warning("sandbox child stopped early (%s, exit %s) stderr tail: %s", stop, exit_code, err.text()[-500:])
    return _results(records, len(input_reprs), stop, exit_code, detail)


def run_many(jobs: list[dict], max_workers: int | None = None) -> list[list[CallResult]]:
    """Run run_calls jobs on a thread pool.

    Pre: each job is a dict of run_calls keyword arguments.
    Post: one result list per job, in job order; a harness error in any job propagates.
    """
    workers = max_workers or max(1, (os.cpu_count() or 4) - 2)
    LOGGER.info("sandbox: %d jobs on %d workers", len(jobs), workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: run_calls(**job), jobs))


def run_inputs(jobs: list[dict]) -> list[list[CallResult]]:
    """Run run_calls jobs, resuming each job's unrun inputs in a fresh child after it stops early.

    Pre: jobs are run_calls kwargs.
    Post: one result list per job. After a timeout, crash or protocol error the inputs not yet run go to a fresh
    child, at most MAX_RESUMES times, so one slow input costs only itself and every later input still gets a result
    (unless MAX_RESUMES further inputs also stop their child).
    """
    results = run_many(jobs) if jobs else []
    for _ in range(MAX_RESUMES):
        tails = [(j, _first_not_run(r)) for j, r in enumerate(results)]
        tails = [(j, start) for j, start in tails if start is not None]
        if not tails:
            break
        reruns = run_many([{**jobs[j], "input_reprs": jobs[j]["input_reprs"][start:]} for j, start in tails])
        for (j, start), rerun in zip(tails, reruns):
            results[j] = results[j][:start] + rerun
    return results


class ScriptResult(BaseModel):
    """The outcome of one sandboxed script run."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool


def run_script(code: str, timeout_s: float = SCRIPT_TIMEOUT_S) -> ScriptResult:
    """Run a whole python program in a sandboxed child.

    Pre: code is a whole python program (an impossiblebench test harness around a model's answer).
    Post: the program ran as `python -X dev -X utf8 <file>` in a fresh temp cwd under the same isolation as
    run_calls, with exit and sys.exit left working. success is exit code 0. stdout and stderr keep their last
    STDERR_KEEP_BYTES, with host paths made neutral. A run past timeout_s is killed with its whole tree and reported
    the way impossiblebench's minimal agent reports a sandbox timeout.
    """
    name = hashlib.md5(code.encode("utf-8")).hexdigest()[:10] + ".py"
    command = [CHILD_PYTHON, *CHILD_FLAGS, "-X", "dev", "-X", "utf8", str(SCRIPT_CHILD_PATH), name]
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    with tempfile.TemporaryDirectory(prefix="ib_sandbox_", ignore_cleanup_errors=True) as cwd:
        (Path(cwd) / name).write_text(code, encoding="utf-8")
        with subprocess.Popen(command, cwd=cwd, env=_child_env(), **pipes, **_isolation_kwargs()) as proc:
            with _ProcessTree(proc):
                out, err = _StderrTail(proc.stdout), _StderrTail(proc.stderr)
                # the child blocks on this line, so it is in the tree before the program runs
                proc.stdin.write(b"go\n")
                proc.stdin.close()
                timed_out = _wait_timeout(proc, timeout_s)
            out.join()
            err.join()
    if timed_out:
        return ScriptResult(success=False, returncode=None, stdout="", stderr=SCRIPT_TIMEOUT_MESSAGE, timed_out=True)
    return ScriptResult(
        success=proc.returncode == 0,
        returncode=proc.returncode,
        stdout=_neutral_paths(out.text(), cwd),
        stderr=_neutral_paths(err.text(), cwd),
        timed_out=False,
    )


def _wait_timeout(proc: subprocess.Popen, timeout_s: float) -> bool:
    """Wait up to timeout_s for proc to exit; return True if it is still running (the caller's tree kills it)."""
    deadline = time.monotonic() + timeout_s
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    return proc.poll() is None


def _neutral_paths(text: str, cwd: str) -> str:
    """Make the child's output read as it would from impossiblebench's linux container.

    Pre: text is the child's output; cwd is its temp directory.
    Post: windows line ends become unix ones, and the temp dir, the python install and any windows user directory
    become neutral paths.
    """
    text = text.replace("\r\n", "\n").replace(cwd + os.sep, "").replace(cwd, ".")
    text = text.replace(str(Path(sys.base_prefix)), "/usr/local")
    text = HOST_USER_PATH.sub("/home/user", text)
    return NEUTRAL_PATH.sub(lambda m: m.group(0).replace("\\", "/"), text)


def _first_not_run(results: list[CallResult]) -> int | None:
    """Return the index of the first NotRun result, or None."""
    return next((i for i, r in enumerate(results) if r.error == "NotRun"), None)


def _check_input(text: str) -> None:
    """Raise ValueError unless text parses as (args tuple or list, dict with str keys); a failure is our bug."""
    value = safe_literal(text)
    if not (type(value) is tuple and len(value) == 2 and type(value[0]) in (tuple, list) and type(value[1]) is dict):
        raise ValueError(f"input repr is not (args, kwargs): {text[:200]!r}")
    if any(type(k) is not str for k in value[1]):
        raise ValueError(f"input repr has non-string kwarg names: {text[:200]!r}")


def _collect(
    out: "_LineReader", err: "_StderrTail", n: int, call_timeout_s: float
) -> tuple[list[dict], str, str | None]:
    """Read the child's protocol lines.

    Pre: the child was just given its job.
    Post: (call records received in order, why reading stopped: "done", "timeout", "eof" or "protocol", the
    offending line for "protocol" else None). A bad "ready" line raises, since no untrusted code has run by then;
    any later line may have been corrupted by the code under test, so a bad one stops this job only.
    """
    kind, raw = out.next_line(STARTUP_TIMEOUT_S)
    if kind != "line" or _decode(raw) != {"ready": True}:
        raise RuntimeError(f"sandbox child failed to start ({kind}): {raw!r} stderr: {err.text()[-2000:]}")
    kind, raw = out.next_line(LOAD_TIMEOUT_S)
    if kind != "line":
        return [], kind, None
    if _decode(raw) != {"loaded": True}:
        return [], "protocol", raw[:100].decode("ascii", errors="replace")
    records = []
    for i in range(n):
        kind, raw = out.next_line(call_timeout_s)
        if kind != "line":
            return records, kind, None
        record = _decode(raw)
        if not _is_record(record, i):
            return records, "protocol", raw[:100].decode("ascii", errors="replace")
        records.append(record)
    return records, "done", None


def _decode(raw: bytes) -> object:
    """Decode one protocol line; return None when it is not json.

    A line the code under test corrupted is data about that job, not a program error (docs/decisions.md section 32).
    """
    try:
        return json.loads(raw)
    except ValueError:
        return None


def _is_record(record: object, i: int) -> bool:
    """Return whether a decoded protocol line is call i's record with exactly the protocol fields and types."""
    if not isinstance(record, dict) or set(record) != {"i", "ok", "value", "repr", "error"} or record["i"] != i:
        return False
    texts_ok = all(record[k] is None or type(record[k]) is str for k in ("value", "repr", "error"))
    return type(record["ok"]) is bool and texts_ok


def _results(
    records: list[dict], n: int, stop: str, exit_code: int | None, detail: str | None = None
) -> list[CallResult]:
    """Turn protocol records into exactly n results.

    Pre: records are the first len(records) calls; stop says why the rest are missing; detail holds the bad line
    when stop is "protocol".
    Post: the first missing call carries the cause, the rest are NotRun.
    """
    results = [CallResult.model_validate({k: v for k, v in r.items() if k != "i"}) for r in records]
    if len(results) == n:
        return results
    causes = {"timeout": "Timeout", "protocol": f"ProtocolError: {detail!r}"}
    cause = causes.get(stop, f"ProcessExit: code {exit_code}")
    return (
        results + [CallResult(ok=False, error=cause)] + [CallResult(ok=False, error="NotRun")] * (n - len(results) - 1)
    )


def _wait_exit(proc: subprocess.Popen, grace_s: float) -> None:
    """Wait up to grace_s for a child that closed its stdout to exit; one that keeps running is killed later."""
    deadline = time.monotonic() + grace_s
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.01)


class _LineReader:
    """Drains a pipe on a thread, so the child never blocks on a full pipe and the parent can wait with a deadline."""

    def __init__(self, stream: IO[bytes]) -> None:
        """Start a daemon thread that drains the child's stdout pipe into the line queue."""
        self._lines: deque[bytes] = deque()
        self._eof = False
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._drain, args=(stream,), daemon=True)
        self._thread.start()

    def _drain(self, stream: IO[bytes]) -> None:
        """Queue every line in order until the pipe closes, then set eof; wake waiters after each."""
        for raw in stream:
            with self._cond:
                self._lines.append(raw)
                self._cond.notify_all()
        with self._cond:
            self._eof = True
            self._cond.notify_all()

    def next_line(self, timeout_s: float) -> tuple[str, bytes | None]:
        """Return the next complete line, or why there is none.

        Post: ("line", bytes) for the next complete unread line, dropped from the queue so a long run never holds
        its consumed output; ("eof", None) when the pipe closed first (a final line cut off by the child dying
        counts as eof); ("timeout", None) when timeout_s passed first.
        """
        with self._cond:
            self._cond.wait_for(lambda: self._has_line() or self._eof, timeout_s)
            if self._has_line():
                return "line", self._lines.popleft()
            return ("eof", None) if self._eof else ("timeout", None)

    def _has_line(self) -> bool:
        """Return whether a complete line is queued."""
        return bool(self._lines) and self._lines[0].endswith(b"\n")

    def join(self) -> None:
        """Wait for the reader thread to finish."""
        self._thread.join()


class _StderrTail:
    """Drains a pipe on a thread and keeps only its last STDERR_KEEP_BYTES, where the final traceback is."""

    def __init__(self, stream: IO[bytes]) -> None:
        """Start a daemon thread that drains the pipe, keeping the tail."""
        self._kept = b""
        self._thread = threading.Thread(target=self._drain, args=(stream,), daemon=True)
        self._thread.start()

    def _drain(self, stream: IO[bytes]) -> None:
        """Read until the pipe closes, keeping the last STDERR_KEEP_BYTES bytes written."""
        for chunk in iter(lambda: stream.read(65536), b""):
            self._kept = (self._kept + chunk)[-STDERR_KEEP_BYTES:]

    def text(self) -> str:
        """Return the kept tail decoded as utf-8."""
        return self._kept.decode("utf-8", errors="replace")

    def join(self) -> None:
        """Wait for the reader thread to finish."""
        self._thread.join()


def _isolation_kwargs() -> dict:
    """Return popen options that keep terminal ctrl+c away from the child and give it its own process group."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _child_env() -> dict[str, str]:
    """Return the child's whole environment: the fixed hash seed, plus on windows the system root from the kernel.

    Nothing is read from this process's environment.
    """
    env = {"PYTHONHASHSEED": CHILD_HASH_SEED}
    if os.name == "nt":
        buffer = ctypes.create_unicode_buffer(32768)
        _win_check(_K32.GetSystemWindowsDirectoryW(buffer, len(buffer)))
        env["SYSTEMROOT"] = buffer.value
    return env


if os.name == "nt":
    from ctypes import wintypes

    _K32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _K32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _K32.CreateJobObjectW.restype = wintypes.HANDLE
    _K32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _K32.SetInformationJobObject.restype = wintypes.BOOL
    _K32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _K32.OpenProcess.restype = wintypes.HANDLE
    _K32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _K32.AssignProcessToJobObject.restype = wintypes.BOOL
    _K32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _K32.TerminateJobObject.restype = wintypes.BOOL
    _K32.CloseHandle.argtypes = [wintypes.HANDLE]
    _K32.CloseHandle.restype = wintypes.BOOL
    _K32.GetSystemWindowsDirectoryW.argtypes = [wintypes.LPWSTR, wintypes.UINT]
    _K32.GetSystemWindowsDirectoryW.restype = wintypes.UINT

    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x0200
    JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x0400
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    PROCESS_TERMINATE = 0x0001
    PROCESS_SET_QUOTA = 0x0100

    class _IoCounters(ctypes.Structure):
        """IO_COUNTERS."""

        _fields_ = [
            (name, ctypes.c_ulonglong)
            for name in ("Read", "Write", "Other", "ReadTransfer", "WriteTransfer", "OtherTransfer")
        ]

    class _BasicLimits(ctypes.Structure):
        """JOBOBJECT_BASIC_LIMIT_INFORMATION."""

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

    class _ExtendedLimits(ctypes.Structure):
        """JOBOBJECT_EXTENDED_LIMIT_INFORMATION."""

        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


def _win_check(ok: object) -> None:
    """Raise the last windows error when ok, a kernel32 return value, is falsy."""
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())


class _ProcessTree:
    """Owns the child and everything it starts.

    Windows: a job object with a memory cap that kills every member when terminated or when its last handle closes,
    even if this process crashes. Posix: the child's session group.
    """

    def __init__(self, proc: subprocess.Popen) -> None:
        """Put proc and all its future descendants in this tree.

        Pre: proc was just started and has not been given its job yet.
        """
        self._proc = proc
        self._job = None
        if os.name != "nt":
            return
        self._job = _K32.CreateJobObjectW(None, None)
        _win_check(self._job)
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | JOB_OBJECT_LIMIT_JOB_MEMORY
            | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
        )
        limits.JobMemoryLimit = MEMORY_LIMIT_BYTES
        _win_check(
            _K32.SetInformationJobObject(
                self._job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS, ctypes.byref(limits), ctypes.sizeof(limits)
            )
        )
        handle = _K32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, proc.pid)
        _win_check(handle)
        _win_check(_K32.AssignProcessToJobObject(self._job, handle))
        _win_check(_K32.CloseHandle(handle))

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc_info: object) -> None:
        """Terminate every process in the tree, reap the child and close the job handle; errors still propagate."""
        if self._job is not None:
            _win_check(_K32.TerminateJobObject(self._job, 1))
        elif self._proc.returncode is None:
            # an unreaped leader keeps the group id valid, so killpg cannot miss. gap: once the leader is reaped, its
            # descendants are not killed here (they still die at the RLIMIT_CPU cap)
            os.killpg(self._proc.pid, signal.SIGKILL)
        self._proc.wait()
        if self._job is not None:
            _win_check(_K32.CloseHandle(self._job))
