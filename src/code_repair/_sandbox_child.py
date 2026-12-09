# sandbox child: reads one job from stdin, runs the untrusted calls and writes one json line per call to stdout.
# started only by sandbox.run_calls as `<python> -s -P _sandbox_child.py` in a fresh temp cwd.

import builtins
import faulthandler
import importlib.util
import io
import json
import logging
import os
import sys
from collections.abc import Callable

LOGGER = logging.getLogger(__name__)
USER_MODULE_NAME = "sandbox_module"  # not __main__, so `if __name__ == "__main__":` blocks in answers never run
MAX_REPR = 2000
MAX_ERROR = 300
# putenv and unsetenv stay: numpy, scipy and pandas write os.environ at import, and the child's env is ours alone
OS_DISABLED = (
    "system", "kill", "killpg", "remove", "unlink", "removedirs", "rmdir", "rename", "renames",
    "replace", "truncate", "chdir", "fchdir", "chmod", "fchmod", "lchmod", "chown", "fchown", "lchown", "lchflags",
    "chroot", "setuid", "fork", "forkpty", "popen", "startfile", "execv", "execve", "execl", "execle", "execlp",
    "execlpe", "execvp", "execvpe", "spawnl", "spawnle", "spawnv", "spawnve",
)  # fmt: skip
BLOCKED_MODULES = ("ipdb", "joblib", "resource", "psutil", "tkinter")


class _Sink(io.TextIOBase):
    """Swallows everything the code under test prints, so it can neither corrupt the protocol nor grow memory."""

    def writable(self) -> bool:
        """Report the sink as writable."""
        return True

    def write(self, text: str) -> int:
        """Discard text and report it as written."""
        return len(text)


SINK = _Sink()


def _describe(exc: BaseException) -> str:
    """Return "ExcType: message" capped at MAX_ERROR chars.

    Pre: exc was raised by the code under test, so its __str__ is untrusted too.
    """
    try:
        message = str(exc)
    except BaseException:  # noqa: BLE001 - an untrusted __str__ may raise anything
        message = "<unprintable message>"
    return f"{type(exc).__name__}: {message}"[:MAX_ERROR]


def _shielded(thunk: Callable[[], object]) -> tuple[object, str | None]:
    """Run untrusted code with stdout and stderr silenced.

    Pre: thunk is a zero-argument callable that runs untrusted code.
    Post: (its result, None) or (None, "ExcType: msg"); any exception, SystemExit included, is data here.
    """
    saved = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = SINK
    try:
        return thunk(), None
    except BaseException as exc:  # noqa: BLE001 - every exception from the code under test is data
        return None, _describe(exc)
    finally:
        sys.stdout, sys.stderr = saved


def _guard() -> None:
    """Disable destructive entry points for the code that runs next.

    Pre: the preamble already ran, since its imports may use what is disabled here.
    Post: destructive process and file system entry points are None. socket.socket and subprocess.Popen become
    classes that raise when instantiated, so modules that subclass them at import (ssl, asyncio) still import while
    opening a socket or starting a process fails.
    """
    import shutil
    import socket
    import subprocess

    class BlockedSocket(socket.socket):
        """A socket class that refuses to be instantiated."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Refuse network access."""
            raise OSError("network access is disabled in the sandbox")

    class BlockedPopen(subprocess.Popen):
        """A Popen class that refuses to be instantiated."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Refuse to start a process."""
            raise OSError("starting processes is disabled in the sandbox")

    faulthandler.disable()
    for name in ("exit", "quit", "help"):
        setattr(builtins, name, None)
    for name in OS_DISABLED:
        if hasattr(os, name):
            setattr(os, name, None)
    shutil.rmtree = shutil.move = shutil.chown = None
    subprocess.Popen = BlockedPopen
    socket.socket = BlockedSocket
    for name in BLOCKED_MODULES:
        sys.modules[name] = None


def _load(preamble: str, code: str) -> tuple[dict, str | None]:
    """Run the preamble, turn on the guard, then run the code under test.

    Pre: preamble is ours (imports); code is untrusted.
    Post: (namespace holding the code's definitions, None) or ({}, error).
    """
    namespace = {"__name__": USER_MODULE_NAME, "__builtins__": builtins}
    _, error = _shielded(lambda: exec(compile(preamble, "<preamble>", "exec"), namespace))  # noqa: S102
    if error is not None:
        return {}, error
    _guard()
    user_namespace = dict(namespace)
    _, error = _shielded(lambda: exec(compile(code, "<solution>", "exec"), user_namespace))  # noqa: S102
    return (user_namespace, None) if error is None else ({}, error)


def _resolve(namespace: dict, entry_point: str, call_style: str) -> object:
    """Return the callable to test; for method style, a bound method of a fresh Solution instance.

    Pre: call_style is function or method; runs inside _shielded since Solution() is untrusted.
    """
    name = entry_point if call_style == "function" else "Solution"
    target = namespace.get(name)
    if target is None:  # a defined but non-callable name fails at the call with python's own TypeError
        raise NameError(f"name {name!r} is not defined")
    return target if call_style == "function" else getattr(target(), entry_point)


def _call(namespace: dict, job: dict, args: tuple | list, kwargs: dict, canonical: Callable[[object], str]) -> dict:
    """Run one call and return its protocol record body.

    Pre: args and kwargs were parsed from this input's repr for this call alone (a fresh object graph, as a deep
    copy would give), so a function that mutates its input cannot leak into another call.
    Post: ok only if the call returned a canonicalizable value of at most job["max_value_chars"] characters; a
    bigger one is error OutputTooLarge and never crosses the pipe.
    """

    def thunk() -> tuple[str, str]:
        """Return (canonical value, repr cut to MAX_REPR) of the entry's return value; runs inside _shielded."""
        result = _resolve(namespace, job["entry_point"], job["call_style"])(*args, **kwargs)
        return canonical(result), repr(result)[:MAX_REPR]

    outcome, error = _shielded(thunk)
    if error is not None:
        return {"ok": False, "value": None, "repr": None, "error": error}
    if len(outcome[0]) > job["max_value_chars"]:
        return {"ok": False, "value": None, "repr": None, "error": f"OutputTooLarge: {len(outcome[0])} chars"}
    return {"ok": True, "value": outcome[0], "repr": outcome[1], "error": None}


def _limit_posix(job: dict) -> None:
    """Have the kernel cap cpu seconds (so an orphaned child cannot spin forever) and, on linux, address space.

    Pre: posix host; called before any untrusted code.
    """
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (job["cpu_limit_s"], job["cpu_limit_s"]))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (job["memory_limit_bytes"], job["memory_limit_bytes"]))


def _load_values(path: str) -> object:
    """Load src/code_repair/values.py (standard library only) from its file.

    Loading by path keeps the repo root off sys.path, where its top-level files (eval.py, tests/) would shadow
    modules the code under test imports.
    """
    spec = importlib.util.spec_from_file_location("cr_sandbox_values", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    """Run one job and write the protocol to fd 1.

    Pre: stdin holds one json job from sandbox.run_calls and is then closed; fd 1 is the protocol pipe.
    Post: writes {"ready"}, {"loaded"}, then one record per input in order; user code never holds fd 1.
    """
    job = json.loads(sys.stdin.buffer.read())
    sys.stdin = io.StringIO("")
    sys.path.extend(job["site_dirs"])
    values = _load_values(job["values_path"])

    if os.name != "nt":
        _limit_posix(job)
    protocol = os.fdopen(os.dup(1), "w", encoding="ascii", newline="\n")
    # stray writes to fd 1 or sys.__stdout__ from the code under test now land in the null device
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    sys.stdout = SINK
    # bound before untrusted code runs, so a patched json.dumps cannot corrupt the protocol
    encode = json.JSONEncoder().encode

    def emit(record: dict) -> None:
        """Write record as one ascii json line on the protocol pipe and flush."""
        protocol.write(encode(record) + "\n")
        protocol.flush()

    emit({"ready": True})
    inputs = [values.safe_literal(text) for text in job["inputs"]]  # every input exists before untrusted code runs
    namespace, load_error = _load(job["preamble"], job["code"])
    emit({"loaded": True})
    for i, (args, kwargs) in enumerate(inputs):
        record = {"ok": False, "value": None, "repr": None, "error": load_error}
        if load_error is None:
            record = _call(namespace, job, args, kwargs, values.canonical)
        emit({"i": i, **record})


if __name__ == "__main__":
    main()
