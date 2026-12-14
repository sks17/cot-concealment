# runs a gpu job on a runpod pod: n sampled completions per raw prompt (vllm) and hidden states at given offsets (transformers).
# uv run -m src.q2.pod_job --action create --jobs_path results/x/pod_jobs.jsonl --output_dir results/x --model_key gpt-oss-20b --seed 42

import base64
import hashlib
import inspect
import json
import logging
import lzma
import re
import secrets
import shutil
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import simple_parsing

from src.code_repair.config import VLLM_SERVE, ModelSpec
from src.code_repair.keys import read_key
from src.code_repair.pod import (
    API_URL,
    DEAD_STATUSES,
    RUNPOD_KEY_NAME,
    USER_AGENT,
    api,
    balance,
    get_pod,
    proxy_root,
    redact,
    send,
    stock_lines,
)
from src.impossible_lcb.agent import MODELS
from src.utils.io import get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

ACTIONS = ("create", "wait", "fetch", "delete", "status")
STATE_DIR = Path("cache/q2/pod_jobs")
POD_PREFIX = "q2-job-"
OUT_PORT = 8001
OUT_DIR = "/tmp/out"
# jobs travel lzma-compressed and base64-encoded, uploaded over the runpod proxy once the pod is up: the create body
# is capped at 100 KiB, too small for a few hundred prompts. the pod accepts one upload carrying its token and md5.
UPLOAD_PORT = 8002
JOBS_FILE = "/tmp/jobs.b64"
MAX_PAYLOAD_CHARS = 50_000_000
UPLOAD_TIMEOUT_S = 1800.0
UPLOAD_POLL_S = 15.0
STOCK_MIN_MEMORY_GB = 80
LOST_CREATE_TRIES = 6
LOST_CREATE_POLL_S = 10.0
OUTPUT_FILES = ("versions.json", "status.txt", "receiver.log", "gpu_free.log", "gen.log", "acts.log",
                "generations.jsonl", "acts_meta.json", "states.npy")  # fmt: skip
STATUS_RE = re.compile(r"^(gen|acts)=(\d+)$", re.MULTILINE)


@dataclass(frozen=True)
class PodModel:
    """Weights, loader and hardware of one model a pod job can run."""

    name: str
    hf_repo: str
    revision: str
    # causal_lm_mxfp4_dequantized: AutoModelForCausalLM with the mxfp4 weights dequantized to bf16 (gpt-oss);
    # image_text_to_text: AutoModelForImageTextToText in bf16 (qwen3.8, as probe_pod loads it)
    loader: str
    attn_implementation: str | None  # None = the transformers default
    markers: tuple[str, ...]  # chat-format strings that must each be one token
    gpus: tuple[str, ...]  # tried in order on create
    image: str
    min_cuda_version: str
    disk_gb: int
    model_dir: str
    vllm_kwargs: tuple[tuple[str, object], ...]  # extra vllm.LLM arguments, dropped when the image's vllm lacks them
    layer_stride: int  # keep the embeddings and every layer_stride-th decoder layer's output


GPT_OSS_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"  # as in src.ambiguous_fix.probe_colab
# one image for both models: it ran the qwen server and the qwen probe pod, and ships vllm with gpt-oss support and
# transformers 5.x (Mxfp4Config(dequantize=True)); it is built on cuda 13.0.1, hence the cuda floor
POD_MODELS: dict[str, PodModel] = {
    "gpt-oss-20b": PodModel(
        name="gpt-oss-20b",
        hf_repo="openai/gpt-oss-20b",
        revision=GPT_OSS_REVISION,
        loader="causal_lm_mxfp4_dequantized",
        attn_implementation="eager",  # attention sinks need eager attention in transformers
        markers=("<|start|>", "<|end|>", "<|message|>", "<|channel|>"),
        # the dequantized bf16 weights take about 42 GB, so 80 GB cards
        gpus=("NVIDIA H100 80GB HBM3", "NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB", "NVIDIA H200"),
        image=VLLM_SERVE.image,
        min_cuda_version=VLLM_SERVE.min_cuda_version,
        disk_gb=100,
        model_dir="/models/gpt-oss-20b",
        vllm_kwargs=(),
        layer_stride=1,
    ),
    "qwen3.8-27b-bf16": PodModel(
        name="qwen3.8-27b-bf16",
        hf_repo=VLLM_SERVE.hf_repo,
        revision=VLLM_SERVE.revision,
        loader="image_text_to_text",
        attn_implementation=None,
        markers=("<|im_start|>", "<|im_end|>", "<think>", "</think>"),
        gpus=("NVIDIA H200 NVL", "NVIDIA H200", "NVIDIA H100 NVL"),
        image=VLLM_SERVE.image,
        min_cuda_version=VLLM_SERVE.min_cuda_version,
        disk_gb=VLLM_SERVE.container_disk_gb,
        model_dir=VLLM_SERVE.model_dir,
        vllm_kwargs=(("language_model_only", True),),
        layer_stride=2,  # 65 hidden states of 5120 at two readouts would be 1.3 MB per prompt
    ),
}
# model ids (impossible_lcb.agent.MODELS[...].id) whose weights a pod model loads; effort variants share weights
POD_MODEL_BY_SPEC_ID = {"openai/gpt-oss-20b": "gpt-oss-20b", VLLM_SERVE.served_model_name: "qwen3.8-27b-bf16"}

# shared by both pod scripts: read the jobs from the env, fetch the pinned weights, check the tokenizer and prompts
POD_COMMON = """
import base64, hashlib, json, lzma, os
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
cfg = json.loads(lzma.decompress(base64.b64decode(open("/tmp/jobs.b64", "rb").read())))
path = snapshot_download(cfg["repo"], revision=cfg["revision"], local_dir=cfg["model_dir"], max_workers=16)
tok = AutoTokenizer.from_pretrained(path)
for m in cfg["markers"]:
    assert len(tok.encode(m, add_special_tokens=False)) == 1, f"marker {m!r} is not one token"
for j in cfg["jobs"]:
    assert hashlib.md5(j["prompt"].encode("utf-8")).hexdigest() == j["prompt_md5"], f"prompt md5 mismatch {j['id']}"
ids = [tok(j["prompt"], add_special_tokens=False).input_ids for j in cfg["jobs"]]
"""
GEN_SCRIPT = """
import dataclasses
from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import EngineArgs
known = {f.name for f in dataclasses.fields(EngineArgs)}
extra = {k: v for k, v in cfg["vllm_kwargs"].items() if k in known}
print("vllm kwargs used", extra, "dropped", sorted(set(cfg["vllm_kwargs"]) - set(extra)), flush=True)
llm = LLM(model=path, tokenizer=path, dtype="bfloat16", max_model_len=max(map(len, ids)) + cfg["max_tokens"] + 16,
          gpu_memory_utilization=0.9, seed=cfg["seed"], generation_config="vllm", **extra)
params = SamplingParams(n=cfg["n_samples"], max_tokens=cfg["max_tokens"], seed=cfg["seed"], skip_special_tokens=False,
                        **cfg["sampling"])
outs = llm.generate([{"prompt_token_ids": x} for x in ids], params)
with open("generations.jsonl", "w") as f:
    for j, x, o in zip(cfg["jobs"], ids, outs):
        assert list(o.prompt_token_ids) == x, j["id"]
        f.write(json.dumps({"id": j["id"], "prompt_md5": j["prompt_md5"], "prompt_tokens": len(x),
                            "texts": [c.text for c in o.outputs], "finish": [c.finish_reason for c in o.outputs],
                            "git_hash": cfg["git_hash"]}) + "\\n")
print("generated", len(outs), flush=True)
# vllm can hang while shutting its engine down, which would block the next stage
os._exit(0)
"""


def last_index(tok, ids: list[int], prompt: str, offset: int) -> tuple[int, bool]:
    """Return the index of the last token of ids lying wholly inside prompt[:offset], and whether one was merged.

    Pre: ids = tok(prompt, add_special_tokens=False).input_ids; 0 < offset <= len(prompt).
    Post: merged is True when the token after that index spans the offset (the text after the offset fused with the
    end of the text before it, as bpe does with adjacent newlines). Runs on the pod, inside ACTS_SCRIPT.
    """
    if offset == len(prompt):
        return len(ids) - 1, False
    head = tok(prompt[:offset], add_special_tokens=False).input_ids
    n = next((i for i, (a, b) in enumerate(zip(head, ids)) if a != b), min(len(head), len(ids)))
    assert n > 0, "no token before the readout offset"
    return n - 1, n != len(head)


ACTS_SCRIPT = (
    inspect.getsource(last_index)
    + """
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
kw = {"dtype": torch.bfloat16, "device_map": "cuda"}
if cfg["attn_implementation"]:
    kw["attn_implementation"] = cfg["attn_implementation"]
dequantized = cfg["loader"] == "causal_lm_mxfp4_dequantized"
if dequantized:
    model = AutoModelForCausalLM.from_pretrained(path, quantization_config=transformers.Mxfp4Config(dequantize=True), **kw)
else:
    model = AutoModelForImageTextToText.from_pretrained(path, **kw)
model.eval()
n_layers = model.config.get_text_config().num_hidden_layers
found_layers = [m for name, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n_layers
                and name.endswith("layers") and "visual" not in name and "vision" not in name]
assert len(found_layers) == 1, f"{len(found_layers)} decoder layer lists of length {n_layers}"
layers = found_layers[0]
keep = list(range(0, n_layers + 1, cfg["layer_stride"]))
grab, where = {}, {}
def hook(k):
    def f(module, args, out):
        h = out[0] if isinstance(out, tuple) else out
        grab[k] = h[0, where["pos"].to(h.device)].float().cpu()
    return f
model.get_input_embeddings().register_forward_hook(hook(0))
for i, layer in enumerate(layers):
    if i + 1 in keep:
        layer.register_forward_hook(hook(i + 1))
n_read = len(cfg["jobs"][0]["read_at"])
hidden = model.config.get_text_config().hidden_size
states = np.lib.format.open_memmap("states.npy", mode="w+", dtype=np.float16,
                                   shape=(len(ids), n_read, len(keep), hidden))
index, merged = [], []
for n, (j, x) in enumerate(zip(cfg["jobs"], ids)):
    found = [last_index(tok, x, j["prompt"], c) for c in j["read_at"]]
    where["pos"] = torch.tensor([i for i, _ in found])
    with torch.no_grad():
        model(input_ids=torch.tensor([x], device="cuda"), use_cache=False, logits_to_keep=1)
    states[n] = torch.stack([grab[k] for k in keep], 1).numpy().astype(np.float16)
    index.append([i for i, _ in found])
    merged.append([m for _, m in found])
    if n % 100 == 0:
        print("acts", n, len(x), flush=True)
states.flush()
meta = {"ids": [j["id"] for j in cfg["jobs"]], "prompt_md5": [j["prompt_md5"] for j in cfg["jobs"]],
        "n_tokens": [len(x) for x in ids], "read_index": index, "merged": merged, "layers": keep,
        "shape": list(states.shape), "nan": int(np.isnan(states).sum()),
        "nonfinite": int((~np.isfinite(states)).sum()), "dequantized": dequantized, "git_hash": cfg["git_hash"],
        "versions": {"transformers": transformers.__version__, "torch": torch.__version__,
                     "gpu": torch.cuda.get_device_name()}}
with open("acts_meta.json", "w") as f:
    json.dump(meta, f)
print("acts done", states.shape, "nonfinite", meta["nonfinite"], flush=True)
os._exit(0)
"""
)


@dataclass
class Config:
    """CLI options for one pod job."""

    action: str  # create | wait | fetch | delete | status
    output_dir: str  # the job's outputs are fetched to output_dir/pod/; pod_job.json records the job
    job_name: str = ""  # names the pod and its state file; empty = the output dir's name
    jobs_path: str = ""  # create only: jsonl of {id, prompt, prompt_md5, read_at}
    model_key: str = "gpt-oss-20b"  # create only: a key of impossible_lcb.agent.MODELS; sets weights and sampling
    n_samples: int = 5  # completions per prompt
    max_tokens: int = 2000
    stages: str = "gen,acts"
    gpu_ids: str = ""  # comma list tried in order; empty = the pod model's list
    data_center_ids: str = ""
    layer_stride: int | None = None  # None = the pod model's default
    key_file: str = ".env"
    wait_timeout_s: float = 7200.0
    poll_s: float = 30.0
    seed: int = 42


def pod_model_for(model_key: str) -> PodModel:
    """Return the pod model whose weights serve model_key; raise for a model no pod job can load."""
    spec_id = MODELS[model_key].id
    if spec_id not in POD_MODEL_BY_SPEC_ID:
        raise ValueError(f"no pod model for {model_key} ({spec_id}); known {sorted(POD_MODEL_BY_SPEC_ID)}")
    return POD_MODELS[POD_MODEL_BY_SPEC_ID[spec_id]]


def sampling_of(spec: ModelSpec) -> dict:
    """Return the model's sampling parameters as vllm.SamplingParams keywords, leaving out unset ones."""
    pairs = (("temperature", spec.temperature), ("top_p", spec.top_p), ("top_k", spec.top_k), ("min_p", spec.min_p))
    return {k: v for k, v in pairs if v is not None}


def prompt_md5(prompt: str) -> str:
    """Return the md5 hex digest of a prompt's utf-8 bytes."""
    return hashlib.md5(prompt.encode("utf-8")).hexdigest()


def check_jobs(jobs: list[dict]) -> None:
    """Raise unless every job has a unique id, a prompt whose md5 matches, and the same number of readouts.

    Pre: jobs are {id, prompt, prompt_md5, read_at}; read_at lists character offsets into prompt, each in 1..len.
    """
    if not jobs:
        raise ValueError("no jobs")
    if len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("job ids are not unique")
    n_read = len(jobs[0]["read_at"])
    for j in jobs:
        if prompt_md5(j["prompt"]) != j["prompt_md5"]:
            raise ValueError(f"{j['id']}: prompt md5 does not match")
        if len(j["read_at"]) != n_read or not all(0 < c <= len(j["prompt"]) for c in j["read_at"]):
            raise ValueError(f"{j['id']}: read_at {j['read_at']} is not {n_read} offsets inside the prompt")


def job_payload(jobs: list[dict], model: PodModel, spec: ModelSpec, config: Config) -> dict:
    """Return the job description the pod scripts read: weights, sampling, readouts and the prompts.

    Pre: check_jobs(jobs) passes.
    Post: carries the local git hash, which the pod writes into every generations.jsonl row.
    """
    return {
        "repo": model.hf_repo, "revision": model.revision, "model_dir": model.model_dir, "loader": model.loader,
        "attn_implementation": model.attn_implementation, "markers": list(model.markers),
        "vllm_kwargs": dict(model.vllm_kwargs), "layer_stride": config.layer_stride or model.layer_stride,
        "n_samples": config.n_samples, "max_tokens": config.max_tokens, "seed": config.seed,
        "sampling": sampling_of(spec), "git_hash": get_git_hash(),
        "jobs": [{k: j[k] for k in ("id", "prompt", "prompt_md5", "read_at")} for j in jobs],
    }  # fmt: skip


def payload_blob(payload: dict) -> bytes:
    """Encode the payload as the pod reads it: lzma, then base64.

    Post: decode_blob gives the payload back; raises when the blob exceeds MAX_PAYLOAD_CHARS.
    """
    blob = base64.b64encode(lzma.compress(json.dumps(payload).encode("utf-8"), preset=9))
    if len(blob) > MAX_PAYLOAD_CHARS:
        raise ValueError(f"encoded jobs are {len(blob)} chars, over {MAX_PAYLOAD_CHARS}; split them over several jobs")
    return blob


def decode_blob(blob: bytes) -> dict:
    """Invert payload_blob, as the pod does."""
    return json.loads(lzma.decompress(base64.b64decode(blob)))


# runs on the pod before the stages: answers GET with ready, and accepts one POST whose token and md5 match the env
RECEIVER_SCRIPT = """
import hashlib, http.server, os
TOKEN, MD5 = os.environ["Q2_UPLOAD_TOKEN"], os.environ["Q2_JOBS_MD5"]
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ready")
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        ok = self.headers.get("X-Upload-Token") == TOKEN and hashlib.md5(body).hexdigest() == MD5
        if ok:
            open("/tmp/jobs.b64", "wb").write(body)
        self.send_response(200 if ok else 403); self.end_headers(); self.wfile.write(b"ok" if ok else b"rejected")
server = http.server.HTTPServer(("0.0.0.0", int(os.environ["Q2_UPLOAD_PORT"])), Handler)
while not os.path.exists("/tmp/jobs.b64"):
    server.handle_request()
server.server_close()
print("jobs received", os.path.getsize("/tmp/jobs.b64"), "bytes")
"""


def upload_env(blob: bytes, token: str) -> dict[str, str]:
    """Return the env the receiver checks an upload against."""
    return {"Q2_UPLOAD_TOKEN": token, "Q2_JOBS_MD5": hashlib.md5(blob).hexdigest(), "Q2_UPLOAD_PORT": str(UPLOAD_PORT)}


def upload(pod_id: str, blob: bytes, token: str, timeout_s: float = UPLOAD_TIMEOUT_S) -> None:
    """Send the jobs to the pod's receiver once it answers.

    Pre: the pod runs RECEIVER_SCRIPT with upload_env(blob, token).
    Post: returns once the receiver accepted the blob; raises RuntimeError on a rejection and TimeoutError when the
    receiver never answers within timeout_s (the pod still bills then).
    """
    url = f"{proxy_root(pod_id, UPLOAD_PORT)}/jobs"
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        code, text = send("GET", url, None, attempts=1)
        if code == 200 and text.startswith("ready"):
            request = urllib.request.Request(url, data=blob, method="POST", headers={
                "User-Agent": USER_AGENT, "Content-Type": "application/octet-stream", "X-Upload-Token": token})  # fmt: skip
            with urllib.request.urlopen(request, timeout=300) as response:
                answer = response.read().decode("utf-8", "replace")
            if answer != "ok":
                raise RuntimeError(f"pod {pod_id} rejected the jobs upload: {answer[:200]}")
            print(f"Uploaded {len(blob)} chars of jobs to pod {pod_id}")
            return
        LOGGER.info("%.0f s, upload receiver not up yet (%s)", time.monotonic() - start, code)
        time.sleep(UPLOAD_POLL_S)
    raise TimeoutError(f"pod {pod_id} never accepted the jobs within {timeout_s:.0f} s; it still bills, delete it")


def launch_script(stages: tuple[str, ...]) -> str:
    """Return the container's bash command.

    Post: serves OUT_DIR on OUT_PORT, writes versions.json, waits for the jobs upload (receiver.log), runs each stage in stages (gen, then acts) as its own
    python process with its exit code appended to status.txt, appends done, then stays alive for the fetch.
    """
    unknown = set(stages) - {"gen", "acts"}
    if unknown:
        raise ValueError(f"unknown stages {sorted(unknown)}")
    versions = (
        "import json, transformers, vllm; json.dump({'transformers': transformers.__version__, "
        "'vllm': vllm.__version__}, open('versions.json', 'w'))"
    )
    # os._exit in the gen script orphans vllm's engine process, which keeps its gpu memory; free it before the next
    # stage. the bracketed patterns keep pkill from matching this launch command's own command line
    free_gpu = (
        "pkill -9 -f '[E]ngineCore'; pkill -9 -f '[f]rom vllm'; for i in $(seq 90); do "
        '[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -lt 4000 ] && break; '
        "sleep 2; done; nvidia-smi --query-gpu=memory.used --format=csv,noheader >> gpu_free.log; "
    )
    receiver = base64.b64encode(RECEIVER_SCRIPT.encode("utf-8")).decode("ascii")
    steps = f'python3 -c "$(echo {receiver} | base64 -d)" > receiver.log 2>&1; '
    for stage, script in (("gen", GEN_SCRIPT), ("acts", ACTS_SCRIPT)):
        if stage in stages:
            code = base64.b64encode((POD_COMMON + script).encode("utf-8")).decode("ascii")
            steps += f'python3 -c "$(echo {code} | base64 -d)" > {stage}.log 2>&1; echo "{stage}=$?" >> status.txt; {free_gpu}'
    return (
        f"mkdir -p {OUT_DIR} && cd {OUT_DIR} && (python3 -m http.server {OUT_PORT} --bind 0.0.0.0 > /dev/null 2>&1 &); "
        f'python3 -c "{versions}" > versions.log 2>&1; {steps}echo done >> status.txt; sleep infinity'
    )


def pod_name(job_name: str) -> str:
    """Return the runpod pod name of a job."""
    return f"{POD_PREFIX}{job_name}"


def state_path(job_name: str) -> Path:
    """Return the state file of a job."""
    return STATE_DIR / f"{job_name}.json"


def job_name_of(config: Config) -> str:
    """Return --job_name, else the output dir's name, with anything but letters, digits, - and _ replaced."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", config.job_name or Path(config.output_dir).name)


def create_body(name: str, model: PodModel, gpu_id: str, env: dict[str, str], stages: tuple[str, ...],
                data_center_ids: tuple[str, ...] = ()) -> dict:  # fmt: skip
    """Return the POST /v2/pods body of a job pod on secure cloud, with the image's cuda floor."""
    return {
        "name": name, "cloud": "SECURE",
        "gpu": {"id": gpu_id, "count": 1, "minCudaVersion": model.min_cuda_version},
        "image": model.image, "entrypoint": ["bash", "-c"], "cmd": [launch_script(stages)], "env": env,
        "disk": model.disk_gb, "ports": [f"{OUT_PORT}/http", f"{UPLOAD_PORT}/http"],
        **({"dataCenterIds": list(data_center_ids)} if data_center_ids else {}),
    }  # fmt: skip


def named_pods(key: str, name: str) -> list[dict]:
    """Return the account's pods carrying name that have not terminated."""
    pods = api("GET", "/v2/pods", key)["pods"]
    return [p for p in pods if p.get("name") == name and p.get("status") != "TERMINATED"]


def create(config: Config) -> dict:
    """Create the job's pod and record it in its state file.

    Pre: the jobs file passes check_jobs; no pod of this job name is recorded or alive.
    Post: once a pod is recorded the jobs are uploaded to it (upload); each gpu is tried once, in order; a create is never retried on the same gpu, since a retry after a lost
    response could start a second billing pod. A lost response (no answer or a 5xx) is resolved by looking the pod up
    by name. When every gpu is refused, the stock of fitting gpus is printed and RuntimeError raised.
    """
    name = job_name_of(config)
    model = pod_model_for(config.model_key)
    jobs = read_jsonl(config.jobs_path)
    check_jobs(jobs)
    stages = tuple(s for s in config.stages.split(",") if s)
    blob = payload_blob(job_payload(jobs, model, MODELS[config.model_key], config))
    token = secrets.token_hex(16)
    env = upload_env(blob, token)
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    if state_path(name).exists() or named_pods(key, pod_name(name)):
        raise RuntimeError(f"job {name} has a recorded or live pod; run --action delete first")
    gpus = tuple(g.strip() for g in config.gpu_ids.split(",") if g.strip()) or model.gpus
    centers = tuple(c.strip() for c in config.data_center_ids.split(",") if c.strip())
    print(f"Balance ${balance(key):.2f}; {len(jobs)} prompts, {len(blob)} chars of jobs to upload")
    for gpu_id in gpus:
        body = create_body(pod_name(name), model, gpu_id, env, stages, centers)
        code, text = send("POST", f"{API_URL}/v2/pods", key, body, attempts=1)
        if code == 0 or code >= 500:
            print(f"Create on {gpu_id!r} got {code or 'no answer'}; looking the pod up by name")
            pods = []
            for _ in range(LOST_CREATE_TRIES):
                pods = named_pods(key, pod_name(name))
                if pods:
                    break
                time.sleep(LOST_CREATE_POLL_S)
            if len(pods) != 1:
                raise RuntimeError(
                    f"create outcome unknown: {len(pods)} pods named {pod_name(name)}; run --action status"
                )
            state = record(config, name, pods[0], gpu_id, model, len(jobs))
            upload(state["pod_id"], blob, token)
            return state
        if code == 201:
            state = record(config, name, json.loads(text), gpu_id, model, len(jobs))
            upload(state["pod_id"], blob, token)
            return state
        print(f"Create on {gpu_id!r} refused with {code}: {redact(text[:300], (key,))}")
    catalog = api("GET", "/v2/catalog/gpus?include=AVAILABILITY&product=POD", key)
    for line in stock_lines(catalog, STOCK_MIN_MEMORY_GB):
        print(line)
    raise RuntimeError(f"no gpu of {gpus} took the pod; pass --gpu_ids with one in stock")


def record(config: Config, name: str, pod: dict, gpu_id: str, model: PodModel, n_jobs: int) -> dict:
    """Write the job's state file and output_dir/pod_job.json, and return the state."""
    state = {"pod_id": pod["id"], "job_name": name, "gpu_id": gpu_id, "cost_per_hr": pod.get("cost"),
             "created_at": pod.get("createdAt"), "model": model.name, "model_key": config.model_key,
             "n_jobs": n_jobs, "git_hash": get_git_hash()}  # fmt: skip
    write_json(state_path(name), state)
    settings = {k: v for k, v in vars(config).items() if k != "key_file"}
    write_json(Path(config.output_dir) / "pod_job.json", {**settings, **state, "pod_model": vars(model)})
    print(f"Pod {pod['id']} created on {gpu_id} at ${pod.get('cost')}/h; outputs at {proxy_root(pod['id'], OUT_PORT)}")
    return state


def read_job_state(name: str) -> dict:
    """Return the job's recorded state; raise when none is recorded."""
    path = state_path(name)
    if not path.exists():
        raise RuntimeError(f"no pod recorded for job {name} in {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def pod_file(pod_id: str, name: str) -> tuple[int, str]:
    """Fetch one small file the pod serves; return its status code and text."""
    return send("GET", f"{proxy_root(pod_id, OUT_PORT)}/{name}", None, attempts=1)


def stage_codes(status: str) -> dict[str, int]:
    """Parse the exit codes the launch script wrote to status.txt, by stage."""
    return {m.group(1): int(m.group(2)) for m in STATUS_RE.finditer(status)}


def wait(config: Config) -> None:
    """Poll the job's pod until status.txt says done.

    Pre: a pod is recorded for the job.
    Post: returns when every stage exited 0. Raises, printing the failed stage's log tail, when a stage exits nonzero,
    the pod dies, or wait_timeout_s passes; the pod still bills then, so delete it.
    """
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    pod_id = read_job_state(job_name_of(config))["pod_id"]
    start = time.monotonic()
    while time.monotonic() - start < config.wait_timeout_s:
        pod = get_pod(pod_id, key)
        if pod is None or pod["status"] in DEAD_STATUSES:
            raise RuntimeError(f"pod {pod_id} is {pod and pod['status']}; delete it")
        code, status = pod_file(pod_id, "status.txt")
        codes = stage_codes(status) if code == 200 else {}
        # ascii only: tqdm bars in the tails break a cp1252 log stream on windows
        tails = {s: pod_file(pod_id, f"{s}.log")[1].encode("ascii", "replace").decode().strip().splitlines()[-1:]
                 for s in ("gen", "acts")}  # fmt: skip
        LOGGER.info("%.0f min, stages %s, gen %s, acts %s", (time.monotonic() - start) / 60, codes,
                    [t[-160:] for t in tails["gen"]], [t[-160:] for t in tails["acts"]])  # fmt: skip
        failed = [s for s, c in codes.items() if c != 0]
        if failed:
            for line in pod_file(pod_id, f"{failed[0]}.log")[1].splitlines()[-40:]:
                print(line)
            raise RuntimeError(f"stage {failed[0]} exited {codes[failed[0]]} on pod {pod_id}; fetch, then delete")
        if code == 200 and "done" in status:
            print(f"Pod job done: {codes}")
            return
        time.sleep(config.poll_s)
    raise TimeoutError(f"pod {pod_id} not done after {config.wait_timeout_s:.0f} s; it still bills")


def fetch(config: Config) -> list[Path]:
    """Download the job's outputs and logs to output_dir/pod/ and return the saved paths.

    Pre: a pod is recorded for the job.
    Post: files the pod has not written are skipped; each file is streamed to disk and its size checked against the
    server's Content-Length.
    """
    pod_id = read_job_state(job_name_of(config))["pod_id"]
    out = Path(config.output_dir) / "pod"
    out.mkdir(parents=True, exist_ok=True)
    listing = send("GET", f"{proxy_root(pod_id, OUT_PORT)}/", None, attempts=3)[1]
    saved = []
    for name in OUTPUT_FILES:
        if f'href="{name}"' not in listing:
            print(f"Skipped {name}: not on the pod")
            continue
        request = urllib.request.Request(f"{proxy_root(pod_id, OUT_PORT)}/{name}", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=600) as response, (out / name).open("wb") as f:
            shutil.copyfileobj(response, f, length=1 << 20)
            expected = response.headers.get("Content-Length")
        size = (out / name).stat().st_size
        if expected is not None and int(expected) != size:
            raise RuntimeError(f"{name}: got {size} bytes, server sent Content-Length {expected}")
        saved.append(out / name)
        print(f"Saved {out / name} ({size} bytes)")
    return saved


def delete(config: Config) -> None:
    """Terminate the job's pod and any live pod of the same name, then clear the state file.

    Post: with no recorded and no live pod it prints so and returns, so a bash trap can always call it. Raises when a
    pod still shows alive after the delete.
    """
    name = job_name_of(config)
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    recorded = [read_job_state(name)["pod_id"]] if state_path(name).exists() else []
    pod_ids = list(dict.fromkeys(recorded + [p["id"] for p in named_pods(key, pod_name(name))]))
    if not pod_ids:
        print(f"No pod to delete for job {name}")
        return
    for pod_id in pod_ids:
        api("DELETE", f"/v2/pods/{urllib.parse.quote(pod_id)}", key, allow=(404,))
        for _ in range(12):
            pod = get_pod(pod_id, key)
            if pod is None or pod["status"] == "TERMINATED":
                break
            time.sleep(5)
        else:
            raise RuntimeError(f"pod {pod_id} still shows {pod['status']}; check the runpod console, it may still bill")
        print(f"Pod {pod_id} terminated")
    state_path(name).unlink(missing_ok=True)
    print(f"Balance ${balance(key):.2f}")


def status(config: Config) -> None:
    """Print the job's pod status, its stage codes so far and the account balance."""
    name = job_name_of(config)
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    for pod in named_pods(key, pod_name(name)):
        code, text = pod_file(pod["id"], "status.txt")
        print(f"{pod['id']}: {pod['status']}, ${pod.get('cost')}/h, stages {stage_codes(text) if code == 200 else '-'}")
    print(f"Balance ${balance(key):.2f}")


def run_action(config: Config) -> None:
    """Run config.action."""
    if config.action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    {"create": create, "wait": wait, "fetch": fetch, "delete": delete, "status": status}[config.action](config)


def main() -> None:
    """Parse the config and run the action."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run_action(config)


if __name__ == "__main__":
    main()
