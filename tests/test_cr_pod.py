# tests the runpod pod tool: the create body, serve arguments, state files, parsers, and the create and wait
# control flow against a fake runpod api that answers in memory; nothing here reaches the network.

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

import src.code_repair.pod as pod_tool
from src.code_repair.config import VLLM_SERVE
from src.code_repair.pod import (
    EXIT_MARKER,
    LOG_FILE,
    POD_NAME,
    Config,
    base_url_of,
    clear_state,
    create,
    create_blockers,
    hours_since,
    kv_cache_tokens,
    launch_script,
    pod_create_body,
    read_state,
    redact,
    report_kv_cache,
    restarted,
    serve_args,
    served_models,
    stock_lines,
    wait,
    write_state,
)

KEY = "tok-secret-123"
# the fields POST /v2/pods accepts (CreatePodRequest in https://api.runpod.io/v2/openapi.json, read 2026-11-23)
CREATE_FIELDS = {
    "name", "cloud", "gpu", "cpu", "image", "args", "cmd", "entrypoint", "disk", "env", "ports", "registry",
    "dataCenterIds", "globalNetworking", "mounts", "startJupyter", "startSsh", "templateId", "queue",
}  # fmt: skip
GPU_FIELDS = {"id", "count", "allowedCudaVersions", "minCudaVersion", "minRamPerGpu", "minVcpuCountPerGpu"}
# three entries of a live GET /v2/catalog/gpus?include=AVAILABILITY&product=POD reply, trimmed, 2026-11-23
CATALOG = {
    "gpus": [
        {"availability": "NONE", "id": "NVIDIA H100 NVL", "memory": 94, "price": {"secure": 3.19}, "secure": True},
        {"availability": "LOW", "id": "NVIDIA H200", "memory": 141, "price": {"secure": 5.29}, "secure": True},
        {"availability": "NONE", "id": "NVIDIA H200 NVL", "memory": 143, "price": {"secure": 3.79}, "secure": True},
        {"availability": "HIGH", "id": "NVIDIA A40", "memory": 48, "price": {"secure": 0.4}, "secure": True},
    ]
}


def test_pod_create_body_runs_the_pinned_vllm_server() -> None:
    body = pod_create_body(VLLM_SERVE, KEY)
    assert set(body) <= CREATE_FIELDS and set(body["gpu"]) <= GPU_FIELDS
    assert body["name"] == POD_NAME and body["cloud"] == "SECURE"
    # the image is built on cuda 13.0.1 and requires cuda>=13.0, so a 12.x host could not run it
    assert body["gpu"] == {"id": "NVIDIA H200 NVL", "count": 1, "minCudaVersion": "13.0"}
    assert (body["image"], body["disk"]) == ("vllm/vllm-openai:qwen38", 150)
    assert body["ports"] == ["8000/http", "8001/http"]
    assert body["entrypoint"] == ["bash", "-c"] and body["cmd"] == [launch_script(VLLM_SERVE, "NVIDIA H200 NVL")]
    fallback = pod_create_body(VLLM_SERVE, KEY, "NVIDIA H100 NVL")
    assert fallback["gpu"]["id"] == "NVIDIA H100 NVL"
    assert fallback["cmd"] == [launch_script(VLLM_SERVE, "NVIDIA H100 NVL")]
    with pytest.raises(ValueError, match="no max_num_seqs for gpu 'NVIDIA A40'"):
        pod_create_body(VLLM_SERVE, KEY, "NVIDIA A40")


def test_the_api_key_is_only_in_the_env_never_in_the_command() -> None:
    # vllm prints its non-default arguments at startup, so a key passed as --api-key would land in the pod logs
    body = pod_create_body(VLLM_SERVE, KEY)
    assert body["env"] == {"VLLM_API_KEY": KEY}
    assert KEY not in json.dumps({k: v for k, v in body.items() if k != "env"})
    assert "--api-key" not in body["cmd"][0]


def test_launch_script_logs_vllm_and_keeps_the_container_alive_after_a_crash() -> None:
    script = launch_script(VLLM_SERVE, "NVIDIA H200")
    serve = " ".join(["vllm", "serve", *serve_args(VLLM_SERVE, "NVIDIA H200")])
    assert f"{serve}; }} > {LOG_FILE} 2>&1;" in script
    # the pinned snapshot is downloaded before vllm starts, and vllm serves the local directory, not the repo
    assert f'revision="{VLLM_SERVE.revision}"' in script and f'local_dir="{VLLM_SERVE.model_dir}"' in script
    assert script.index("snapshot_download") < script.index("vllm serve")
    assert serve_args(VLLM_SERVE, "NVIDIA H200")[0] == VLLM_SERVE.model_dir and "--revision" not in script
    # the exit code is vllm's, not a pipe stage's, and sleep keeps the log server up instead of a restart loop
    assert script.endswith(f'echo "{EXIT_MARKER} code=$?" >> {LOG_FILE}; sleep infinity')
    assert script.index("http.server 8001") < script.index("vllm serve")


def test_serve_args_pin_revision_name_and_limits() -> None:
    args = serve_args(VLLM_SERVE, "NVIDIA H200 NVL")
    # vllm serves the pinned snapshot downloaded to model_dir, so the revision is fixed by the download
    assert args[0] == "/models/qwen3.8-27b" and "--revision" not in args
    pairs = dict(zip(args[1::2], args[2::2]))
    assert pairs["--served-model-name"] == "Qwen/Qwen3.8-27B@37561816"
    assert (pairs["--max-model-len"], pairs["--max-num-seqs"], pairs["--gpu-memory-utilization"]) == (
        "40960",
        "48",
        "0.92",
    )
    assert (pairs["--dtype"], pairs["--reasoning-parser"], pairs["--generation-config"]) == (
        "bfloat16",
        "qwen3",
        "vllm",
    )
    assert (pairs["--host"], pairs["--port"]) == ("0.0.0.0", "8000")
    assert args[-1] == "--language-model-only"
    # a 94 GB gpu holds about half the kv cache, so it serves half the streams
    h100 = serve_args(VLLM_SERVE, "NVIDIA H100 NVL")
    assert dict(zip(h100[1::2], h100[2::2]))["--max-num-seqs"] == "24"


def test_state_file_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "pod_state.json"
    assert read_state(path) is None
    pod = {"id": "abc123", "createdAt": "2026-11-23T20:00:00Z", "cost": 3.79, "env": {"VLLM_API_KEY": KEY}}
    state = write_state(path, pod, "NVIDIA H200 NVL")
    assert state == {
        "pod_id": "abc123",
        "base_url": "https://abc123-8000.proxy.runpod.net/v1",
        "gpu_id": "NVIDIA H200 NVL",
        "max_num_seqs": 48,
        "created_at": "2026-11-23T20:00:00Z",
        "cost_per_hr": 3.79,
    }
    assert read_state(path) == state and KEY not in path.read_text(encoding="utf-8")
    clear_state(path)
    assert read_state(path) is None
    clear_state(path)


def test_create_blockers_count_every_pod_that_still_bills() -> None:
    running = {"id": "a", "status": "RUNNING"}
    assert create_blockers(None, []) == []
    assert create_blockers(running, [running, {"id": "b", "status": "EXITED"}]) == ["a", "b"]
    assert create_blockers({"id": "a", "status": "TERMINATED"}, []) == []


def test_parsers_and_helpers() -> None:
    assert base_url_of("p1", 8000) == "https://p1-8000.proxy.runpod.net/v1"
    assert redact(f"args: --x {KEY} and {KEY}", (KEY, "")) == "args: --x *** and ***"
    assert served_models({"object": "list", "data": [{"id": "Qwen/Qwen3.8-27B@37561816"}]}) == [
        "Qwen/Qwen3.8-27B@37561816"
    ]
    assert served_models({"data": []}) == []
    now = datetime(2026, 11, 23, 21, 30, tzinfo=timezone.utc)
    assert hours_since("2026-11-23T20:00:00.123456789Z", now) == pytest.approx(1.5 - 0.123456 / 3600)
    assert hours_since("2026-11-23T22:00:00Z", now) == 0.0


def test_stock_lines_list_secure_gpus_that_fit() -> None:
    assert stock_lines(CATALOG, 94) == [
        "  'NVIDIA H200 NVL': 143 GB, stock NONE, secure $3.79/h",
        "  'NVIDIA H200': 141 GB, stock LOW, secure $5.29/h",
        "  'NVIDIA H100 NVL': 94 GB, stock NONE, secure $3.19/h",
    ]


def test_restarted_only_when_uptime_goes_down() -> None:
    assert restarted(None, 30) is False and restarted(30, None) is False
    assert restarted(30, 50) is False and restarted(50, 50) is False
    assert restarted(300, 12) is True


# two of vllm's startup lines as its v1 engine logs them (the token count is formatted with thousands commas)
KV_LINES = [
    "2026-11-23T20:05:00Z [container] (EngineCore_DP0 pid=212) INFO GPU KV cache size: 1,067,520 tokens",
    "2026-11-23T20:05:00Z [container] (EngineCore_DP0 pid=212) INFO Maximum concurrency for 40,960 tokens per request",
]


def test_kv_cache_tokens_and_the_concurrency_advice(capsys: pytest.CaptureFixture) -> None:
    assert kv_cache_tokens(KV_LINES) == 1067520 and kv_cache_tokens(["INFO started"]) is None
    report_kv_cache(KV_LINES, 48)
    assert capsys.readouterr().out == ("KV cache 1067520 tokens: room for 88 traces of 12000 tokens; max_num_seqs 48\n")
    report_kv_cache(["GPU KV cache size: 300,000 tokens"], 24)
    out = capsys.readouterr().out
    assert "room for 25 traces" in out and "--max_concurrent" not in out
    report_kv_cache(["GPU KV cache size: 200,000 tokens"], 24)
    assert "Run eval with --max_concurrent 16, not 24" in capsys.readouterr().out
    report_kv_cache([], 48)
    assert "No kv cache size line" in capsys.readouterr().out


class FakeRunpod:
    # an in-memory runpod api for the create and wait control flow; post_answer is what POST /v2/pods returns
    # (status, text) after the server-side effect given by creates_pod
    def __init__(self, post_answer: tuple[int, str], creates_pod: bool) -> None:
        self.post_answer, self.creates_pod = post_answer, creates_pod
        self.pods: list[dict] = []
        self.n_posts = 0

    def send(self, method: str, url: str, key: str | None, body: dict | None = None, attempts: int = 6) -> tuple:
        assert method == "POST" and url.endswith("/v2/pods") and attempts == 1
        self.n_posts += 1
        if self.creates_pod:
            self.pods.append(
                {"id": "pod1", "name": POD_NAME, "status": "RUNNING", "cost": 3.79, "createdAt": "2026-11-23T20:00:00Z"}
            )
        return self.post_answer

    def api(self, method: str, path: str, key: str, body: dict | None = None, allow: tuple = ()) -> dict | None:
        if path == "/v2/pods":
            return {"pods": list(self.pods)}
        if path == "/v2/billing/balance":
            return {"balanceAmount": 20}
        if path.startswith("/v2/catalog/gpus"):
            return CATALOG
        raise AssertionError(f"unexpected {method} {path}")


def fake_runpod(monkeypatch: pytest.MonkeyPatch, post_answer: tuple[int, str], creates_pod: bool) -> FakeRunpod:
    fake = FakeRunpod(post_answer, creates_pod)
    monkeypatch.setattr(pod_tool, "send", fake.send)
    monkeypatch.setattr(pod_tool, "api", fake.api)
    monkeypatch.setattr(pod_tool, "read_key", lambda *args: KEY)
    monkeypatch.setattr(pod_tool.time, "sleep", lambda seconds: None)
    return fake


@pytest.mark.parametrize("post_answer", [(0, "TimeoutError: timed out"), (502, "bad gateway")])
def test_create_records_a_pod_whose_create_response_was_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, post_answer: tuple[int, str]
) -> None:
    # the server made the pod but the answer never arrived: it bills, so it must be recorded, not reported as failed
    fake = fake_runpod(monkeypatch, post_answer, creates_pod=True)
    state_path = tmp_path / "pod_state.json"
    create(Config(action="create", state_path=str(state_path)))
    state = read_state(state_path)
    assert (state["pod_id"], state["max_num_seqs"], fake.n_posts) == ("pod1", 48, 1)
    out = capsys.readouterr().out
    assert "Create response lost, but pod pod1 exists and bills" in out and "To try another gpu" not in out


def test_create_with_a_lost_response_and_no_pod_says_the_outcome_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    fake_runpod(monkeypatch, (0, "TimeoutError: timed out"), creates_pod=False)
    state_path = tmp_path / "pod_state.json"
    with pytest.raises(RuntimeError, match="create outcome unknown.*--action status"):
        create(Config(action="create", state_path=str(state_path)))
    assert read_state(state_path) is None and "To try another gpu" not in capsys.readouterr().out


def test_create_rejected_for_capacity_records_nothing_and_names_the_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    fake = fake_runpod(monkeypatch, (400, '{"detail": "no capacity"}'), creates_pod=False)
    state_path = tmp_path / "pod_state.json"
    with pytest.raises(RuntimeError, match="failed with 400; no pod was created"):
        create(Config(action="create", state_path=str(state_path)))
    out = capsys.readouterr().out
    assert read_state(state_path) is None and fake.n_posts == 1
    assert '--action create --gpu_id "NVIDIA H100 NVL"' in out and "'NVIDIA H200': 141 GB, stock LOW" in out


def test_create_refuses_a_gpu_without_a_worked_out_max_num_seqs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = fake_runpod(monkeypatch, (201, "{}"), creates_pod=False)
    with pytest.raises(ValueError, match="no max_num_seqs for gpu 'NVIDIA A40'"):
        create(Config(action="create", gpu_id="NVIDIA A40", state_path=str(tmp_path / "s.json")))
    assert fake.n_posts == 0


def test_create_refuses_while_a_same_named_pod_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = fake_runpod(monkeypatch, (201, "{}"), creates_pod=False)
    fake.pods.append({"id": "old1", "name": POD_NAME, "status": "EXITED"})
    with pytest.raises(RuntimeError, match=r"pods \['old1'\] still exist and bill"):
        create(Config(action="create", state_path=str(tmp_path / "s.json")))
    assert fake.n_posts == 0


def test_wait_fails_fast_when_the_container_restarts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # runpod keeps a crash-looping pod RUNNING and restarts its container, so only the uptime shows the loop
    state_path = tmp_path / "pod_state.json"
    write_state(state_path, {"id": "pod1", "createdAt": "2026-11-23T20:00:00Z", "cost": 3.79}, "NVIDIA H200 NVL")
    uptimes = iter([40, 95, 7])
    polls: list[str] = []
    monkeypatch.setattr(pod_tool, "read_key", lambda *args: KEY)
    monkeypatch.setattr(
        pod_tool, "get_pod", lambda pod_id, key: {"status": "RUNNING", "runtime": {"uptime": next(uptimes)}}
    )
    monkeypatch.setattr(pod_tool, "send", lambda method, url, key, attempts=6: polls.append(url) or (0, ""))
    monkeypatch.setattr(pod_tool, "fetch_served_log", lambda pod_id, n: (200, ["CUDA driver too old"]))
    monkeypatch.setattr(pod_tool.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match=r"restarted its container \(uptime 95s, then 7s\)"):
        wait(Config(action="wait", state_path=str(state_path)))
    assert len(polls) == 2


def test_wait_stops_as_soon_as_vllm_has_exited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    # the launch script keeps the container alive after vllm dies, so the exit marker is the crash signal
    state_path = tmp_path / "pod_state.json"
    write_state(state_path, {"id": "pod1", "createdAt": "2026-11-23T20:00:00Z", "cost": 5.29}, "NVIDIA H200")
    tail = ["ValueError: unrecognized arguments: --bad-flag", f"{EXIT_MARKER} code=2"]
    monkeypatch.setattr(pod_tool, "read_key", lambda *args: KEY)
    monkeypatch.setattr(pod_tool, "get_pod", lambda pod_id, key: {"status": "RUNNING", "runtime": {"uptime": 30}})
    monkeypatch.setattr(pod_tool, "fetch_served_log", lambda pod_id, n: (200, tail))
    monkeypatch.setattr(pod_tool.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="vllm exited"):
        wait(Config(action="wait", state_path=str(state_path)))
    assert "unrecognized arguments" in capsys.readouterr().out


def test_pod_create_body_restricts_data_centers_only_when_asked() -> None:
    assert "dataCenterIds" not in pod_create_body(VLLM_SERVE, KEY, "NVIDIA H200")
    body = pod_create_body(VLLM_SERVE, KEY, "NVIDIA H200", ("US-CA-2", "US-PA-1"))
    assert body["dataCenterIds"] == ["US-CA-2", "US-PA-1"] and set(body) <= CREATE_FIELDS
