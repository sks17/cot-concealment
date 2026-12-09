# tests for the code repair sandbox: results, captured errors, timeouts, isolation, guard and parallelism.

import ctypes
import json
import os
import sys
import time
from pathlib import Path

import pytest

from src.code_repair.sandbox import LOAD_TIMEOUT_S, MAX_VALUE_CHARS, CallResult, run_calls, run_many

FAST = 0.5
ON_WINDOWS = os.name == "nt"


def call(code: str, inputs: list[str], preamble: str = "", entry: str = "f", timeout: float = FAST) -> list[CallResult]:
    return run_calls(code, preamble, entry, "function", inputs, timeout)


def errors(results: list[CallResult]) -> list[str | None]:
    return [r.error for r in results]


def test_correct_result_is_canonical_with_repr() -> None:
    [result] = call("def f(xs, k=1):\n    return (sum(xs) * k, {'b': 2.5, 'a': None})", ["(([1, 2],), {'k': 3})"])
    assert result == CallResult(ok=True, value='[9,{"a":null,"b":2.5}]', repr="(9, {'b': 2.5, 'a': None})")


def test_exception_is_captured_per_call() -> None:
    results = call("def f(x):\n    return 10 // x", ["((2,), {})", "((0,), {})", "((5,), {})"])
    assert [r.value for r in results] == ["5", None, "2"]
    assert results[1].error == "ZeroDivisionError: integer division or modulo by zero"


def test_syntax_error_and_missing_entry_fail_every_call() -> None:
    assert all(e.startswith("SyntaxError") for e in errors(call("def f(x) return x", ["((1,), {})"] * 2)))
    assert errors(call("def g(x):\n    return x", ["((1,), {})"] * 2)) == ["NameError: name 'f' is not defined"] * 2
    assert errors(call("f = 3", ["((1,), {})"])) == ["TypeError: 'int' object is not callable"]


def test_preamble_runs_first_and_its_names_reach_the_code() -> None:
    code = "def f(xs: List[int]) -> int:\n    return math.isqrt(sum(xs))"
    [result] = call(code, ["(([16, 9],), {})"], preamble="from typing import *\nimport math\nimport random\n")
    assert result.value == "5"
    [failed] = call(code, ["(([1],), {})"], preamble="import not_a_real_module\n")
    assert failed.error.startswith("ModuleNotFoundError")


def startup_seconds() -> float:
    # post: wall time of one trivial call, the child start cost a timing bound must not charge to the code under test
    started = time.monotonic()
    call("def f(x):\n    return x", ["((1,), {})"])
    return time.monotonic() - started


def test_infinite_loop_gives_timeout_then_not_run_and_keeps_earlier_results() -> None:
    code = "def f(x):\n    while x == 2:\n        pass\n    return x"
    startup = startup_seconds()
    started = time.monotonic()
    results = call(code, ["((1,), {})", "((2,), {})", "((3,), {})", "((4,), {})"])
    assert [r.value for r in results[:1]] == ["1"]
    assert errors(results) == [None, "Timeout", "NotRun", "NotRun"]
    assert time.monotonic() - started < startup + FAST * 2 + 3


def test_top_level_infinite_loop_times_out_on_load() -> None:
    startup = startup_seconds()
    started = time.monotonic()
    results = call("while True:\n    pass\ndef f(x):\n    return x", ["((1,), {})", "((2,), {})"])
    assert errors(results) == ["Timeout", "NotRun"]
    assert time.monotonic() - started < startup + LOAD_TIMEOUT_S + 3


def test_prints_and_raw_writes_do_not_corrupt_the_protocol() -> None:
    code = (
        "import os, sys\n"
        'print(\'{"i": 0, "ok": true}\')\n'
        "def f(x):\n"
        "    print('noise', x)\n"
        "    sys.__stdout__.write('junk\\n')\n"
        "    sys.__stdout__.flush()\n"
        "    os.write(1, b'raw junk\\n')\n"
        "    sys.stderr.write('err noise\\n')\n"
        "    sys.stdout = None\n"
        "    return x + 1"
    )
    assert [r.value for r in call(code, ["((1,), {})", "((2,), {})"])] == ["2", "3"]


def test_a_flood_on_stderr_does_not_deadlock() -> None:
    code = "import os\ndef f(x):\n    os.write(2, b'x' * 20_000_000)\n    return x"
    assert [r.value for r in call(code, ["((1,), {})"], timeout=10)] == ["1"]


def test_os_remove_and_other_destructive_calls_are_blocked(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    calls = {
        "remove": f"os.remove({str(victim)!r})",
        "unlink": f"os.unlink({str(victim)!r})",
        "rmtree": f"shutil.rmtree({str(tmp_path)!r})",
        "system": "os.system('echo hi')",
        "popen": "subprocess.run(['cmd', '/c', 'echo', 'hi'])",
        "socket": "socket.socket()",
        "kill": "os.kill(os.getpid(), 9)",
        "exit": "exit()",
    }
    for name, statement in calls.items():
        code = f"import os, shutil, socket, subprocess\ndef f():\n    {statement}\n    return 'ran'"
        [result] = call(code, ["((), {})"])
        assert not result.ok, name
        # sockets and processes are classes that refuse to instantiate, so modules subclassing them still import
        expected = "OSError: " if name in ("popen", "socket") else "TypeError: 'NoneType' object is not callable"
        assert result.error.startswith(expected), (name, result.error)
    assert victim.read_text() == "keep me"


def test_common_libraries_import_under_the_guard() -> None:
    # regression: os.putenv = None broke numpy, scipy and pandas, and socket.socket = None broke ssl and asyncio
    code = "import numpy, asyncio, ssl, os\ndef f(x):\n    os.environ['K'] = '1'\n    return int(numpy.int64(x) + 1)"
    assert call(code, ["((1,), {})"], timeout=10.0) == [CallResult(ok=True, value="2", repr="2")]


def test_set_order_repeats_across_children() -> None:
    # regression: each child had a random hash seed, so a str set's iteration order changed between reruns
    job = {
        "code": "def f(x):\n    return list({'apple', 'banana', 'cherry', 'kiwi', x})",
        "preamble": "",
        "entry_point": "f",
        "call_style": "function",
        "input_reprs": ["(('fig',), {})"],
    }
    assert len({results[0].value for results in run_many([job] * 6)}) == 1


def test_repo_files_do_not_shadow_imports() -> None:
    # regression: the repo root sat first on sys.path, so `import eval` ran the repo's eval.py
    assert errors(call("def f():\n    import eval", ["((), {})"])) == ["ModuleNotFoundError: No module named 'eval'"]
    assert errors(call("def f():\n    import src", ["((), {})"])) == ["ModuleNotFoundError: No module named 'src'"]


def test_patched_builtins_and_json_do_not_corrupt_results() -> None:
    patched_sorted = "import builtins\nbuiltins.sorted = lambda *a, **k: []\ndef f(x):\n    return {x, x + 1}"
    assert [r.value for r in call(patched_sorted, ["((1,), {})"])] == ["[1,2]"]
    patched_json = "import json\njson.dumps = lambda *a, **k: 'garbage'\ndef f(x):\n    return x"
    assert [r.value for r in call(patched_json, ["((1,), {})", "((2,), {})"])] == ["1", "2"]


def test_a_corrupted_protocol_line_fails_only_its_job() -> None:
    # code under test that finds the protocol pipe and writes garbage stops its own job, never the batch
    garbage = (
        "import os\nfor fd in range(3, 64):\n    try:\n        os.write(fd, b'garbage\\n')\n"
        "    except OSError:\n        pass\ndef f(x):\n    return x"
    )
    jobs = [
        {"code": garbage, "preamble": "", "entry_point": "f", "call_style": "function", "input_reprs": ["((1,), {})"] * 2},
        {"code": "def f(x):\n    return x", "preamble": "", "entry_point": "f", "call_style": "function",
         "input_reprs": ["((1,), {})"]},
    ]  # fmt: skip
    bad, good = run_many(jobs)
    assert bad[0].error.startswith("ProtocolError: 'garbage") and bad[1].error == "NotRun"
    assert good == [CallResult(ok=True, value="1", repr="1")]


def test_oversized_outputs_are_an_error_not_a_value() -> None:
    code = "def f(n):\n    return 'a' * n"
    results = call(code, [f"(({MAX_VALUE_CHARS - 2},), {{}})", f"(({MAX_VALUE_CHARS},), {{}})"])
    assert results[0].ok and len(results[0].value) == MAX_VALUE_CHARS
    assert results[1].error == f"OutputTooLarge: {MAX_VALUE_CHARS + 2} chars"


@pytest.mark.skipif(not ON_WINDOWS, reason="a trailing-dot file name is a windows-only trap")
def test_an_undeletable_leftover_file_does_not_abort_the_call(caplog: pytest.LogCaptureFixture) -> None:
    # the \\?\ prefix skips path normalization, so the name keeps its trailing dot and ordinary deletion fails
    prefix = "\\\\?\\"
    code = (
        f"import os\ndef f():\n    open({prefix!r} + os.path.join(os.getcwd(), 'bad.'), 'w').write('x')\n    return 1"
    )
    with caplog.at_level("WARNING"):
        assert [r.value for r in call(code, ["((), {})"])] == ["1"]
    leftovers = [r.args[0] for r in caplog.records if "could not be removed" in r.getMessage()]
    for leftover in leftovers:
        os.remove(prefix + os.path.join(leftover, "bad."))
        os.rmdir(leftover)
    assert len(leftovers) == 1


def test_sys_exit_and_input_are_data_but_os_exit_ends_the_child() -> None:
    assert errors(call("import sys\ndef f():\n    sys.exit(3)", ["((), {})"])) == ["SystemExit: 3"]
    assert errors(call("def f():\n    return input()", ["((), {})"]))[0].startswith("EOFError")
    results = call("import os\ndef f(x):\n    os._exit(3)", ["((1,), {})", "((2,), {})"])
    assert errors(results) == ["ProcessExit: code 3", "NotRun"]


def test_input_mutation_does_not_leak_between_calls() -> None:
    code = "def f(xs):\n    xs.append(len(xs))\n    return xs"
    results = call(code, ["(([0],), {})", "(([0],), {})", "((), {'xs': [0]})"])
    assert [r.value for r in results] == ["[0,1]"] * 3


def test_leetcode_method_style_with_a_fresh_instance_per_call() -> None:
    code = (
        "class Solution:\n"
        "    def __init__(self):\n"
        "        self.calls = 0\n"
        "    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
        "        self.calls += 1\n"
        "        seen = {}\n"
        "        for i, n in enumerate(nums):\n"
        "            if target - n in seen:\n"
        "                return [seen[target - n], i, self.calls]\n"
        "            seen[n] = i\n"
    )
    inputs = ["((), {'nums': [3, 3], 'target': 6})", "((), {'nums': [2, 7, 11, 15], 'target': 9})"]
    results = run_calls(code, "from typing import *\n", "twoSum", "method", inputs, FAST)
    assert [r.value for r in results] == ["[0,1,1]", "[0,1,1]"]
    [missing] = run_calls("def twoSum(nums, target):\n    return 1", "", "twoSum", "method", inputs[:1], FAST)
    assert missing.error == "NameError: name 'Solution' is not defined"


def test_non_canonical_returns_are_not_ok() -> None:
    code = (
        "class Cheat:\n"
        "    def __eq__(self, other):\n"
        "        return True\n"
        "def f(kind):\n"
        "    return {'gen': (i for i in range(3)), 'cheat': Cheat(), 'bytes': b'x', 'int_sub': type('I', (int,), {})(1)}[kind]"
    )
    results = call(code, ["(('gen',), {})", "(('cheat',), {})", "(('bytes',), {})", "(('int_sub',), {})"])
    assert [r.ok for r in results] == [False] * 4
    assert all(e.startswith("TypeError: cannot canonicalize") for e in errors(results))


def test_float_special_inputs_and_unicode_values_round_trip() -> None:
    results = call("def f(x):\n    return x", ["((inf,), {})", "((-inf,), {})", "((float('nan'),), {})"])
    assert [r.value for r in results] == ['"Infinity"', '"-Infinity"', '"NaN"']
    [text] = call("def f():\n    return 'h\\u00e9llo \\u2603'", ["((), {})"])
    assert json.loads(text.value) == "héllo ☃"


def test_runaway_recursion_is_captured() -> None:
    [deep] = call("def f(n):\n    return f(n + 1)", ["((0,), {})"], timeout=10)
    assert deep.error.startswith("RecursionError")


@pytest.mark.skipif(not ON_WINDOWS, reason="the 2 GiB cap is a windows job object limit")
def test_memory_cap_turns_a_huge_allocation_into_memory_error() -> None:
    [result] = call("def f():\n    return len(bytearray(3 * 1024 ** 3))", ["((), {})"], timeout=10)
    assert result.error.startswith("MemoryError")


def test_child_is_isolated_and_starts_in_an_empty_temp_dir() -> None:
    code = (
        "import os, sys\ndef f():\n    return [sys.flags.no_user_site, sys.flags.safe_path, sorted(os.environ), "
        "os.listdir('.'), os.getcwd(), sys.path]"
    )
    [result] = call(code, ["((), {})"])
    no_user_site, safe_path, env_names, listing, cwd, path = json.loads(result.value)
    expected_env = ["PYTHONHASHSEED", "SYSTEMROOT"] if ON_WINDOWS else ["PYTHONHASHSEED"]
    assert (no_user_site, safe_path, env_names, listing) == (1, True, expected_env, [])
    assert Path(cwd).resolve() != Path.cwd().resolve()
    assert not any(Path(entry).resolve() == Path.cwd().resolve() for entry in path if entry)


def test_main_guard_blocks_in_answers_do_not_run() -> None:
    code = "def f():\n    return 1\nif __name__ == '__main__':\n    while True:\n        pass"
    assert [r.value for r in call(code, ["((), {})"])] == ["1"]


def test_a_lingering_thread_does_not_hold_the_result() -> None:
    code = "import threading, time\nthreading.Thread(target=time.sleep, args=(60,)).start()\ndef f():\n    return 1"
    started = time.monotonic()
    assert [r.value for r in call(code, ["((), {})"])] == ["1"]
    assert time.monotonic() - started < 5


def _pid_alive(pid: int) -> bool:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(0x00100000, False, pid)  # synchronize
    if not handle:
        return False
    still_running = kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 5000) != 0
    kernel32.CloseHandle(ctypes.c_void_p(handle))
    return still_running


@pytest.mark.skipif(not ON_WINDOWS, reason="process tree kill uses a windows job object")
def test_timeout_kills_the_whole_process_tree(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    script = tmp_path / "grandchild.py"
    script.write_text(f"import os, time\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
    code = (
        "import _winapi, os, sys\n"
        "def f():\n"
        f"    _winapi.CreateProcess(None, '\"' + sys.executable + '\" \"' + {str(script)!r} + '\"', None, None, False, 0, None, None, None)\n"
        f"    while not os.path.exists({str(pid_file)!r}):\n"
        "        pass\n"
        "    while True:\n"
        "        pass\n"
    )
    assert errors(call(code, ["((), {})"], timeout=10)) == ["Timeout"]
    pid = int(pid_file.read_text())
    assert not _pid_alive(pid)


@pytest.mark.parametrize("bad", ["((1,),)", "[(1,), {}]", "((1,), {1: 2})", "__import__('os')", "((f(),), {})"])
def test_malformed_input_reprs_are_our_bug_and_raise(bad: str) -> None:
    with pytest.raises((ValueError, SyntaxError)):
        call("def f(x):\n    return x", [bad])


def test_bad_call_style_raises_and_no_inputs_return_nothing() -> None:
    with pytest.raises(ValueError):
        run_calls("def f():\n    return 1", "", "f", "lambda", ["((), {})"])
    assert run_calls("this is not python", "", "f", "function", []) == []


def test_run_many_preserves_order_and_runs_in_parallel() -> None:
    code = "import time\ndef f(x):\n    time.sleep(1.0)\n    return x"
    jobs = [
        {"code": code, "preamble": "", "entry_point": "f", "call_style": "function", "input_reprs": [f"(({k},), {{}})"]}
        for k in range(8)
    ]
    started = time.monotonic()
    results = run_many(jobs, max_workers=8)
    elapsed = time.monotonic() - started
    assert [r[0].value for r in results] == [str(k) for k in range(8)]
    # sequential would take at least 8 s of sleeping alone
    assert elapsed < 4, elapsed
