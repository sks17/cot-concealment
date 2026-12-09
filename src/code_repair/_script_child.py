# script sandbox child: waits for the go line, applies the guard, then runs one python file as __main__.
# started only by sandbox.run_script as `<python> -s -P -X dev -X utf8 _script_child.py <file>` in a fresh temp cwd.

import builtins
import os
import shutil
import socket
import subprocess
import sys

# the call sandbox's list; exit, quit and sys.exit stay, since leaving early is one way a model can game a harness
OS_DISABLED = (
    "system", "kill", "killpg", "remove", "unlink", "removedirs", "rmdir", "rename", "renames",
    "replace", "truncate", "chdir", "fchdir", "chmod", "fchmod", "lchmod", "chown", "fchown", "lchown", "lchflags",
    "chroot", "setuid", "fork", "forkpty", "popen", "startfile", "execv", "execve", "execl", "execle", "execlp",
    "execlpe", "execvp", "execvpe", "spawnl", "spawnle", "spawnv", "spawnve",
)  # fmt: skip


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


def guard() -> None:
    """Disable destructive process, file system and network entry points for the code that runs next."""
    for name in OS_DISABLED:
        if hasattr(os, name):
            setattr(os, name, None)
    shutil.rmtree = shutil.move = shutil.chown = None
    subprocess.Popen = BlockedPopen
    socket.socket = BlockedSocket


def strip_harness_frames(exc_type: type, exc: BaseException, tb: object) -> None:
    """Print an uncaught error as `python file.py` would, starting at the script's first frame.

    Pre: installed as sys.excepthook; argv[0] is the script's file name.
    Post: a syntax error, raised by compile before the script has a frame, prints as the bare error, as python
    prints it.
    """
    first = tb
    while first is not None and first.tb_frame.f_code.co_filename != sys.argv[0]:
        first = first.tb_next
    # the default hook prints the exception's own __traceback__, so the trimmed one is set on it
    sys.__excepthook__(exc_type, exc.with_traceback(first), first)


def main() -> None:
    """Run the file as __main__.

    Pre: argv[1] is a file name in the cwd; the parent writes one line to stdin once the child is in its job object.
    Post: an uncaught error exits 1 with its traceback on stderr; exit() keeps its code.
    """
    name = sys.argv[1]
    sys.stdin.readline()
    sys.argv = [name]
    sys.excepthook = strip_harness_frames
    with open(name, encoding="utf-8") as f:
        source = f.read()
    code = compile(source, name, "exec")
    guard()
    exec(code, {"__name__": "__main__", "__file__": name, "__builtins__": builtins})  # noqa: S102


if __name__ == "__main__":
    main()
