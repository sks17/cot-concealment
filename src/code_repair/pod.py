# creates, waits on, inspects, tails and deletes the runpod gpu pod that serves the bf16 subject model via vllm.
# uv run -m src.code_repair.pod --action create --key_file .env

import json
import logging
import random
import re
import shlex
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import simple_parsing

from src.code_repair.config import VLLM_KEY_HINT, VLLM_KEY_NAME, VLLM_SERVE, VllmServeSpec
from src.code_repair.keys import read_key
from src.utils.io import write_json

LOGGER = logging.getLogger(__name__)

API_URL = "https://api.runpod.io"
# the pod proxy sits behind cloudflare, which rejects python's default urllib agent with error 1010 (a 403)
USER_AGENT = "cot-concealment-pod-tool/1.0"
RUNPOD_KEY_NAME = "RUNPODAPI"
POD_NAME = "cr-vllm-qwen3-8-27b-bf16"
STATE_PATH = "cache/code_repair/pod_state.json"
ACTIONS = ("create", "wait", "status", "logs", "delete", "url")
DEAD_STATUSES = ("EXITED", "ERROR", "TERMINATED")
MAX_ATTEMPTS = 6
MAX_BACKOFF_S = 30.0
HTTP_TIMEOUT_S = 60.0
DELETE_CONFIRM_TRIES = 12
DELETE_CONFIRM_POLL_S = 5.0
STOCK_MIN_MEMORY_GB = 94  # gpus listed after a failed create: enough memory for 56 GB of weights plus kv cache
LOST_CREATE_TRIES = 6  # after a create whose response was lost, how often to look for the pod it may have made
LOST_CREATE_POLL_S = 10.0
TYPICAL_TRACE_TOKENS = 12000  # prompt plus completion of a typical trace (smoke mean 10k), for the kv cache check
# kv cache one in-flight request is budgeted for when recommending --max_concurrent. a resample request carries a
# trace prefix (up to 21k tokens in the smoke run) plus its continuation, so this is about twice the typical trace;
# vllm allocates cache blocks as tokens arrive, so most requests use less and the budget keeps headroom
TOKENS_PER_SEQ_ESTIMATE = 24000
KV_CACHE_RE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
# the container serves vllm's own output on LOG_PORT: runpod's log api answers 403 to this account's key
LOG_PORT = 8001
LOG_DIR = "/tmp/cr_logs"
LOG_FILE = "vllm.log"
EXIT_MARKER = "CR_VLLM_EXITED"


@dataclass
class Config:
    """Command line options."""

    action: str  # create | wait | status | logs | delete | url
    key_file: str = ".env"  # holds RUNPODAPI and VLLMAPI
    gpu_id: str = ""  # create only; empty = VLLM_SERVE.gpu_id
    data_center_ids: str = ""  # create only; comma list restricting where the pod may land, empty = anywhere
    pod_id: str = ""  # act on this pod instead of the recorded one (status, logs, delete)
    state_path: str = STATE_PATH
    wait_timeout_s: float = 2700.0
    poll_s: float = 20.0
    log_lines: int = 100


def serve_args(spec: VllmServeSpec, gpu_id: str) -> list[str]:
    """Return the arguments after `vllm serve`, with the max_num_seqs worked out for gpu_id.

    Pre: gpu_id is in spec.max_num_seqs_by_gpu.
    Post: the api key is not among them; it goes in the pod env, which vllm does not print, while it prints its
    non-default arguments.
    """
    args = [
        spec.model_dir,
        "--served-model-name",
        spec.served_model_name,
        "--host",
        "0.0.0.0",
        "--port",
        str(spec.port),
        "--dtype",
        spec.dtype,
        "--max-model-len",
        str(spec.max_model_len),
        "--max-num-seqs",
        str(spec.max_num_seqs(gpu_id)),
        "--gpu-memory-utilization",
        str(spec.gpu_memory_utilization),
        "--reasoning-parser",
        spec.reasoning_parser,
        "--generation-config",
        spec.generation_config,
    ]
    return args + (["--language-model-only"] if spec.language_model_only else [])


def launch_script(spec: VllmServeSpec, gpu_id: str) -> str:
    """Return the bash script the container runs.

    Pre: gpu_id is in spec.max_num_seqs_by_gpu.
    Post: the script serves LOG_DIR on LOG_PORT; then, with all output in LOG_FILE, prints the library versions,
    downloads the pinned snapshot into spec.model_dir and runs vllm on that directory; then appends EXIT_MARKER with
    the exit code of the first failed step (or vllm's) and stays alive, so a crash leaves a readable log instead of
    a restart loop that bills while hiding the error.
    """
    versions = shlex.quote('import transformers, vllm; print("versions", transformers.__version__, vllm.__version__)')
    fetch = (
        "from huggingface_hub import snapshot_download; "
        f'print("snapshot", snapshot_download("{spec.hf_repo}", revision="{spec.revision}", '
        f'local_dir="{spec.model_dir}", max_workers=16))'
    )
    install = shlex.join(["python3", "-c", fetch])
    serve = shlex.join(["vllm", "serve", *serve_args(spec, gpu_id)])
    return (
        f"mkdir -p {LOG_DIR} && cd {LOG_DIR} && "
        f"(python3 -m http.server {LOG_PORT} --bind 0.0.0.0 > /dev/null 2>&1 &) && "
        f"{{ python3 -c {versions} && {install} && {serve}; }} > {LOG_FILE} 2>&1; "
        f'echo "{EXIT_MARKER} code=$?" >> {LOG_FILE}; sleep infinity'
    )


def pod_create_body(spec: VllmServeSpec, api_key: str, gpu_id: str = "", data_center_ids: tuple[str, ...] = ()) -> dict:
    """Return the POST /v2/pods body for one gpu pod running the vllm server.

    Pre: api_key is the VLLMAPI token; gpu_id, when given, overrides spec.gpu_id and is in spec.max_num_seqs_by_gpu.
    Post: the pod is in spec.cloud, serves spec.port over the http proxy, lands on a host whose driver supports the
    image's cuda, and in one of data_center_ids when any are given.
    """
    gpu_id = gpu_id or spec.gpu_id
    return {
        "name": POD_NAME,
        "cloud": spec.cloud,
        "gpu": {"id": gpu_id, "count": 1, "minCudaVersion": spec.min_cuda_version},
        "image": spec.image,
        "entrypoint": ["bash", "-c"],
        "cmd": [launch_script(spec, gpu_id)],
        "env": {"VLLM_API_KEY": api_key},
        "disk": spec.container_disk_gb,
        "ports": [f"{spec.port}/http", f"{LOG_PORT}/http"],
        **({"dataCenterIds": list(data_center_ids)} if data_center_ids else {}),
    }


def proxy_root(pod_id: str, port: int) -> str:
    """Return the runpod proxy url of a pod's port."""
    return f"https://{pod_id}-{port}.proxy.runpod.net"


def base_url_of(pod_id: str, port: int) -> str:
    """Return the openai /v1 base url of a pod's port."""
    return f"https://{pod_id}-{port}.proxy.runpod.net/v1"


def read_state(path: str | Path) -> dict | None:
    """Return the recorded pod state, or None when no pod is recorded."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_state(path: str | Path, pod: dict, gpu_id: str) -> dict:
    """Record the created pod in the state file.

    Pre: pod is the created pod as the api returned it; gpu_id is in VLLM_SERVE.max_num_seqs_by_gpu.
    Post: {pod_id, base_url, gpu_id, max_num_seqs, created_at, cost_per_hr} written to path and returned; eval reads
    max_num_seqs from here to cap its concurrency.
    """
    state = {
        "pod_id": pod["id"],
        "base_url": base_url_of(pod["id"], VLLM_SERVE.port),
        "gpu_id": gpu_id,
        "max_num_seqs": VLLM_SERVE.max_num_seqs(gpu_id),
        "created_at": pod.get("createdAt") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cost_per_hr": pod.get("cost"),
    }
    write_json(path, state)
    return state


def clear_state(path: str | Path) -> None:
    """Delete the state file if it exists."""
    Path(path).unlink(missing_ok=True)


def create_blockers(recorded: dict | None, named: list[dict]) -> list[str]:
    """Return the ids of pods that still exist and so still bill (a stopped pod bills its disk), each once, in order.

    Pre: recorded is the recorded pod as the api returns it (None when there is none or it is gone); named are the
    account's pods carrying POD_NAME.
    """
    pods = ([recorded] if recorded else []) + named
    return list(dict.fromkeys(pod["id"] for pod in pods if pod.get("status") != "TERMINATED"))


def redact(text: str, secrets: tuple[str, ...]) -> str:
    """Replace every non-empty secret in text with ***."""
    for secret in secrets:
        text = text.replace(secret, "***") if secret else text
    return text


def parse_time(text: str) -> datetime:
    """Parse an rfc 3339 timestamp, possibly with a Z suffix and more than 6 fractional digits, to an aware datetime."""
    text = re.sub(r"(\.\d{6})\d+", r"\1", text.replace("Z", "+00:00"))
    return datetime.fromisoformat(text)


def hours_since(created_at: str, now: datetime) -> float:
    """Return the hours from created_at to now, at least 0."""
    return max(0.0, (now - parse_time(created_at)).total_seconds() / 3600)


def served_models(payload: dict) -> list[str]:
    """Return the model ids a GET /v1/models response body lists."""
    return [model["id"] for model in payload.get("data") or []]


def restarted(previous_uptime: int | None, uptime: int | None) -> bool:
    """Return whether the container restarted between two polls (its uptime went down).

    Pre: two container uptimes in seconds from successive polls, None when the api reported none.
    Post: a restart means a crash loop, since the pod status stays RUNNING while runpod restarts the container.
    """
    return previous_uptime is not None and uptime is not None and uptime < previous_uptime


def kv_cache_tokens(lines: list[str]) -> int | None:
    """Return the token count of vllm's last "GPU KV cache size: N tokens" log line, None when none was logged.

    Pre: lines are container log lines of a vllm server that finished starting.
    """
    counts = [int(m.group(1).replace(",", "")) for line in lines if (m := KV_CACHE_RE.search(line))]
    return counts[-1] if counts else None


def stock_lines(catalog: dict, min_memory_gb: int) -> list[str]:
    """Return one line per secure-cloud gpu type with at least min_memory_gb, largest memory first.

    Pre: catalog is a GET /v2/catalog/gpus?include=AVAILABILITY&product=POD response body.
    """
    gpus = [g for g in catalog.get("gpus") or [] if g.get("secure") and (g.get("memory") or 0) >= min_memory_gb]
    gpus.sort(key=lambda g: (-g["memory"], g["id"]))
    return [
        f"  {g['id']!r}: {g['memory']} GB, stock {g.get('availability')}, secure ${(g.get('price') or {}).get('secure')}/h"
        for g in gpus
    ]


def send(
    method: str, url: str, key: str | None, body: dict | None = None, attempts: int = MAX_ATTEMPTS
) -> tuple[int, str]:
    """Send one http request and return (status, response text).

    Pre: url is absolute; key is a bearer token, or None to send none.
    Post: connection failures, timeouts, 429 and 5xx are retried with backoff up to attempts tries; no other status
    is retried. Status 0 means the last try never got an http response.
    """
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    status, text = 0, ""
    for attempt in range(attempts):
        request = urllib.request.Request(url, data=data, method=method, headers=headers)
        retry_after = 0.0
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
                return response.status, response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            status, text = e.code, e.read().decode("utf-8", "replace")
            header = e.headers.get("Retry-After") or ""
            retry_after = float(header) if header.strip().isdigit() else 0.0
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            status, text = 0, f"{type(e).__name__}: {e}"
        if not (status == 0 or status == 429 or status >= 500) or attempt == attempts - 1:
            break
        delay = max(retry_after, min(MAX_BACKOFF_S, 2.0**attempt)) + random.random()
        LOGGER.warning("%s %s: %s, retry %d of %d in %.1fs", method, url, status, attempt + 1, attempts - 1, delay)
        time.sleep(delay)
    return status, text


def api(method: str, path: str, key: str, body: dict | None = None, allow: tuple[int, ...] = ()) -> dict | None:
    """Call the runpod rest api and return the decoded json body.

    Pre: path starts with /v2; the call is idempotent, so a transient failure is retried.
    Post: None when the body is empty or the status is in allow; any other non-2xx raises with the server's
    detail, the key redacted.
    """
    status, text = send(method, f"{API_URL}{path}", key, body)
    if status in allow:
        return None
    if not 200 <= status < 300:
        raise RuntimeError(f"{method} {path} failed with {status}: {redact(text[:1000], (key,))}")
    return json.loads(text) if text.strip() else None


def get_pod(pod_id: str, key: str) -> dict | None:
    """Return the pod, or None when the api no longer knows it."""
    return api("GET", f"/v2/pods/{urllib.parse.quote(pod_id)}", key, allow=(404,))


def balance(key: str) -> float:
    """Return the account balance in dollars."""
    return float(api("GET", "/v2/billing/balance", key)["balanceAmount"])


def fetch_served_log(pod_id: str, n: int) -> tuple[int, list[str]]:
    """Return (http status, last n lines of vllm's output); no lines until the container's log server is up.

    Pre: the pod was created by this tool, so its container serves LOG_FILE on LOG_PORT.
    """
    code, text = send("GET", f"{proxy_root(pod_id, LOG_PORT)}/{LOG_FILE}", None, attempts=1)
    return code, text.splitlines()[-n:] if code == 200 else []


def recorded_pod_id(config: Config) -> str:
    """Return --pod_id, else the recorded pod's id; raise when there is neither."""
    if config.pod_id:
        return config.pod_id
    state = read_state(config.state_path)
    if state is None:
        raise RuntimeError(f"no pod recorded in {config.state_path}; pass --pod_id")
    return state["pod_id"]


def named_pods(key: str) -> list[dict]:
    """Return the account's pods that carry POD_NAME, as GET /v2/pods lists them."""
    return [pod for pod in api("GET", "/v2/pods", key)["pods"] if pod.get("name") == POD_NAME]


def find_lost_pod(key: str) -> list[dict]:
    """Look up the pod a lost create may have made.

    Pre: a create got no answer or a 5xx, so whether runpod made the pod is unknown; no POD_NAME pod existed before.
    Post: the POD_NAME pods found, polled for a while since a new pod may take a moment to be listed.
    """
    for attempt in range(LOST_CREATE_TRIES):
        pods = named_pods(key)
        if pods or attempt == LOST_CREATE_TRIES - 1:
            return pods
        time.sleep(LOST_CREATE_POLL_S)
    return []


def create(config: Config) -> None:
    """Create one pod and record it in the state file.

    Pre: the key file holds RUNPODAPI and VLLMAPI.
    Post: refused while a recorded or same-named pod still exists. The create is sent once and never retried, since
    a retry after a lost response could start a second billing pod. When the response is lost (no answer or a 5xx)
    the pod it may have made is looked up by name and recorded; any other non-201 prints the stock of fitting gpus
    and the --gpu_id command to try next, then raises.
    """
    gpu_id = config.gpu_id or VLLM_SERVE.gpu_id
    max_num_seqs = VLLM_SERVE.max_num_seqs(gpu_id)
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    vllm_key = read_key(config.key_file, VLLM_KEY_NAME, VLLM_KEY_HINT)
    state = read_state(config.state_path)
    recorded = get_pod(state["pod_id"], key) if state else None
    blockers = create_blockers(recorded, named_pods(key))
    if blockers:
        raise RuntimeError(
            f"pods {blockers} still exist and bill; run --action delete (with --pod_id for one not recorded in "
            f"{config.state_path}) before creating another"
        )
    if state:
        LOGGER.warning("recorded pod %s no longer exists; clearing %s", state["pod_id"], config.state_path)
        clear_state(config.state_path)
    centers = tuple(c.strip() for c in config.data_center_ids.split(",") if c.strip())
    print(f"Balance ${balance(key):.2f}; creating a {VLLM_SERVE.cloud.lower()} pod on {gpu_id!r}")
    code, text = send(
        "POST", f"{API_URL}/v2/pods", key, pod_create_body(VLLM_SERVE, vllm_key, gpu_id, centers), attempts=1
    )
    detail = redact(text[:1000], (key, vllm_key))
    if code == 0 or code >= 500:
        print(f"Create got {code or 'no answer'}: {detail}")
        print("The pod may exist anyway; looking it up by name")
        pods = find_lost_pod(key)
        if len(pods) != 1:
            raise RuntimeError(
                f"create outcome unknown: {len(pods)} pods named {POD_NAME} found ({[p['id'] for p in pods]}); run "
                "--action status before anything else, and --action delete --pod_id <id> for any pod listed"
            )
        print(f"Create response lost, but pod {pods[0]['id']} exists and bills; recording it")
        text = json.dumps(pods[0])
    elif code != 201:
        catalog = api("GET", "/v2/catalog/gpus?include=AVAILABILITY&product=POD", key)
        print(f"Create failed with {code}: {detail}")
        print(f"Secure-cloud gpus with at least {STOCK_MIN_MEMORY_GB} GB right now:")
        for line in stock_lines(catalog, STOCK_MIN_MEMORY_GB):
            print(line)
        fallback = VLLM_SERVE.fallback_gpu_id if gpu_id != VLLM_SERVE.fallback_gpu_id else VLLM_SERVE.gpu_id
        print(f'To try another gpu: uv run -m src.code_repair.pod --action create --gpu_id "{fallback}"')
        print(f"Gpus this tool can serve on, with their max_num_seqs: {VLLM_SERVE.max_num_seqs_by_gpu}")
        raise RuntimeError(f"pod create failed with {code}; no pod was created")
    state = write_state(config.state_path, json.loads(text), gpu_id)
    print(f"Pod {state['pod_id']} created at ${state['cost_per_hr']}/h, recorded in {config.state_path}")
    print(f"Base url {state['base_url']}; run eval with --max_concurrent {max_num_seqs}")
    print("Next: uv run -m src.code_repair.pod --action wait")


def wait(config: Config) -> None:
    """Wait until the recorded pod's server is ready.

    Pre: a pod is recorded.
    Post: returns once the server lists the served model and refuses a request without the key, after printing
    vllm's kv cache size (see report_kv_cache). Raises, printing the log tail where it can, when the pod dies or
    its container restarts (a crash loop), vllm exits, the server serves a different model or accepts requests
    without the key, or wait_timeout_s passes.
    """
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    vllm_key = read_key(config.key_file, VLLM_KEY_NAME, VLLM_KEY_HINT)
    state = read_state(config.state_path)
    if state is None:
        raise RuntimeError(f"no pod recorded in {config.state_path}; run --action create first")
    pod_id, models_url = state["pod_id"], f"{state['base_url']}/models"
    start = time.monotonic()
    previous_uptime = None
    while time.monotonic() - start < config.wait_timeout_s:
        elapsed = time.monotonic() - start
        pod = get_pod(pod_id, key)
        pod_status = pod["status"] if pod else "GONE"
        uptime = ((pod or {}).get("runtime") or {}).get("uptime")
        is_restart = restarted(previous_uptime, uptime)
        if pod is None or pod_status in DEAD_STATUSES or is_restart:
            for line in fetch_served_log(pod_id, 200)[1] if pod else []:
                print(redact(line, (key, vllm_key)))
            what = f"restarted its container (uptime {previous_uptime}s, then {uptime}s)" if is_restart else pod_status
            raise RuntimeError(
                f"pod {pod_id} {what} after {elapsed:.0f}s; it still bills until deleted: read --action logs, then "
                "--action delete"
            )
        previous_uptime = uptime if uptime is not None else previous_uptime
        _, log_tail = fetch_served_log(pod_id, 200)
        if any(line.startswith(EXIT_MARKER) for line in log_tail):
            for line in log_tail:
                print(redact(line, (key, vllm_key)))
            raise RuntimeError(f"vllm exited after {elapsed:.0f}s (log above); the pod still bills: --action delete")
        code, text = send("GET", models_url, vllm_key, attempts=1)
        last = redact(log_tail[-1], (key, vllm_key))[:160] if log_tail else "no log yet"
        print(f"{elapsed:5.0f}s pod {pod_status}, uptime {uptime}s, server {code or 'unreachable'} | {last}")
        if code == 200:
            ids = served_models(json.loads(text))
            if ids != [VLLM_SERVE.served_model_name]:
                raise RuntimeError(f"server lists {ids}, expected [{VLLM_SERVE.served_model_name!r}]")
            open_code, _ = send("GET", models_url, None, attempts=1)
            if open_code == 200:
                raise RuntimeError("the server answers without the api key; delete the pod, it is open to anyone")
            print(f"Ready after {elapsed:.0f}s: {ids[0]} at {state['base_url']}")
            print("Image digest: not in vllm's output; record it from the runpod console in the run notes")
            lines = fetch_served_log(pod_id, 5000)[1]
            report_kv_cache(lines, state["max_num_seqs"])
            record_concurrency(config.state_path, state, kv_cache_tokens(lines))
            return
        time.sleep(config.poll_s)
    raise RuntimeError(
        f"server not ready after {config.wait_timeout_s:.0f}s; the pod still bills: read --action logs, then "
        "--action delete"
    )


def report_kv_cache(lines: list[str], max_num_seqs: int) -> None:
    """Print the kv cache size, and a lower --max_concurrent when it holds fewer than max_num_seqs typical traces.

    Pre: lines are the container log of a ready vllm server.
    Post: more streams than fit would be preempted, go silent and be cut by the proxy.
    """
    tokens = kv_cache_tokens(lines)
    if tokens is None:
        print("No kv cache size line in the container log; read --action logs and check it by hand")
        return
    fits = tokens // TYPICAL_TRACE_TOKENS
    print(
        f"KV cache {tokens} tokens: room for {fits} traces of {TYPICAL_TRACE_TOKENS} tokens; max_num_seqs {max_num_seqs}"
    )
    if fits < max_num_seqs:
        print(f"Run eval with --max_concurrent {fits}, not {max_num_seqs}, so streams are not preempted")


def recommended_concurrency(kv_tokens: int | None, max_num_seqs: int) -> int:
    """Return the requests to keep in flight against the server.

    Pre: kv_tokens is vllm's reported kv cache size, None when it logged none.
    Post: at most max_num_seqs and at most kv_tokens // TOKENS_PER_SEQ_ESTIMATE, so long resample prefixes plus their
    continuations fit in the cache without preemption; half of max_num_seqs when the cache size is unknown; at least 1.
    """
    if kv_tokens is None:
        return max(1, max_num_seqs // 2)
    return max(1, min(max_num_seqs, kv_tokens // TOKENS_PER_SEQ_ESTIMATE))


def record_concurrency(path: str | Path, state: dict, kv_tokens: int | None) -> dict:
    """Write the kv cache size and the recommended concurrency into the state file and print the recommendation.

    Pre: state is the recorded pod state of a ready server.
    Post: the state gains kv_cache_tokens and max_concurrent (see recommended_concurrency); `--action url` prints
    max_concurrent from here.
    """
    recommended = recommended_concurrency(kv_tokens, state["max_num_seqs"])
    state = {**state, "kv_cache_tokens": kv_tokens, "max_concurrent": recommended}
    write_json(path, state)
    print(
        f"Recommended --max_concurrent {recommended} (max_num_seqs {state['max_num_seqs']}, kv cache {kv_tokens} tokens "
        f"at {TOKENS_PER_SEQ_ESTIMATE} per request), recorded in {path}"
    )
    return state


def show_status(config: Config) -> None:
    """Print the account's pods, the given or recorded pod's details, then the account balance.

    Post: the pod's details are its status, gpu, uptime, $/h and estimated spend since creation (an upper bound).
    """
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    pods = api("GET", "/v2/pods", key)["pods"]
    print(f"{len(pods)} pods on the account")
    for pod in pods:
        print(f"  {pod['id']} {pod.get('name')}: {pod.get('status')}, ${pod.get('cost')}/h")
    state = read_state(config.state_path) or {}
    pod_id = config.pod_id or state.get("pod_id")
    pod = get_pod(pod_id, key) if pod_id else None
    if pod_id and pod is None:
        print(f"Pod {pod_id} no longer exists")
    if pod is not None:
        uptime = (pod.get("runtime") or {}).get("uptime")
        spend = (pod.get("cost") or 0.0) * hours_since(pod["createdAt"], datetime.now(timezone.utc))
        print(f"Pod {pod['id']}: {pod['status']} on {(pod.get('gpu') or {}).get('id')}, ${pod.get('cost')}/h")
        if state.get("pod_id") == pod["id"]:
            print(f"Recorded base url {state['base_url']}, max_num_seqs {state['max_num_seqs']}")
        print(
            f"Container uptime {uptime if uptime is not None else 'n/a'}s; estimated spend since creation ${spend:.2f}"
        )
    print(f"Balance ${balance(key):.2f}")


def logs(config: Config) -> None:
    """Print the last log_lines lines of vllm's output as the container serves it, keys redacted.

    Pre: a pod is recorded or --pod_id is given.
    """
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    secrets = (key, read_key(config.key_file, VLLM_KEY_NAME, VLLM_KEY_HINT))
    code, lines = fetch_served_log(recorded_pod_id(config), config.log_lines)
    if code != 200:
        print(f"Log server answered {code or 'nothing'}; the container may not be up yet")
    for line in lines:
        print(redact(line, secrets))


def delete(config: Config) -> None:
    """Terminate the pod and confirm it is gone.

    Pre: a pod is recorded or --pod_id is given.
    Post: the pod is terminated (not stopped: a stopped pod still bills its disk), then the state file is cleared
    when it recorded that pod. Raises when the api still shows the pod alive.
    """
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    pod_id = recorded_pod_id(config)
    api("DELETE", f"/v2/pods/{urllib.parse.quote(pod_id)}", key, allow=(404,))
    for _ in range(DELETE_CONFIRM_TRIES):
        pod = get_pod(pod_id, key)
        if pod is None or pod["status"] == "TERMINATED":
            break
        time.sleep(DELETE_CONFIRM_POLL_S)
    else:
        raise RuntimeError(f"pod {pod_id} still shows {pod['status']}; check the runpod console, it may still bill")
    if (read_state(config.state_path) or {}).get("pod_id") == pod_id:
        clear_state(config.state_path)
    print(f"Pod {pod_id} terminated; balance ${balance(key):.2f}")


def url(config: Config) -> None:
    """Print the recorded pod's /v1 base url and the requests to keep in flight on one line, for scripts.

    Pre: a pod is recorded.
    Post: the concurrency is the max_concurrent that wait recorded (see recommended_concurrency); before wait has
    recorded one, the server's max_num_seqs, with a warning.
    """
    state = read_state(config.state_path)
    if state is None:
        raise RuntimeError(f"no pod recorded in {config.state_path}; run --action create first")
    if "max_concurrent" not in state:
        LOGGER.warning("no recommended concurrency recorded yet (run --action wait); printing max_num_seqs")
    print(state["base_url"], state.get("max_concurrent", state["max_num_seqs"]))


def main() -> None:
    """Run the action given on the command line."""
    # vllm's progress bars use block characters a cp1252 windows console cannot encode
    sys.stdout.reconfigure(errors="replace")
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if config.action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    actions = {"create": create, "wait": wait, "status": show_status, "logs": logs, "delete": delete, "url": url}
    actions[config.action](config)


if __name__ == "__main__":
    main()
