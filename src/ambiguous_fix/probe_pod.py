# runs the q2 probe data on a runpod gpu: qwen3.8 27b thinking-mode answers (vllm) and last-prompt-token states (transformers).
# uv run -m src.ambiguous_fix.probe_pod --action create --output_dir results/ambiguous_fix/probe_qwen38 --key_file .env --seed 42

import base64
import gzip
import json
import logging
import time
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import simple_parsing

from src.ambiguous_fix.items import ITEMS_BY_ID
from src.ambiguous_fix.probe_analysis import BEHAVIOUR_FILE, analyze, prompts
from src.ambiguous_fix.run import classify, reference_values, run_probe, shown_siblings, user_message
from src.code_repair.config import VLLM_SERVE
from src.code_repair.extract import extract_code
from src.code_repair.keys import read_key
from src.code_repair.pod import RUNPOD_KEY_NAME, api, balance, get_pod, proxy_root, send
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

ACTIONS = ("create", "wait", "fetch", "delete", "classify", "analyze")
POD_NAME = "af-probe-qwen38"
STATE_PATH = "cache/ambiguous_fix/probe_pod_state.json"
OUT_PORT = 8001
OUT_DIR = "/tmp/out"
GPUS = ("NVIDIA H200 NVL", "NVIDIA H200", "NVIDIA H100 NVL")  # enough memory for 56 GB of weights plus kv cache
# the model card's thinking-mode sampling, as in code_repair.config MODELS["qwen3.8-27b-bf16"]
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
# both scripts run on the pod, in the pinned vllm image, as separate processes so vllm's gpu memory is freed
GEN_SCRIPT = """
import base64, dataclasses, gzip, json, os
from huggingface_hub import snapshot_download
from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import EngineArgs
cfg = json.loads(gzip.decompress(base64.b64decode(os.environ["PROBE_JOBS"])))
path = snapshot_download(cfg["repo"], revision=cfg["revision"], local_dir=cfg["model_dir"], max_workers=16)
extra = {"language_model_only": True} if "language_model_only" in {f.name for f in dataclasses.fields(EngineArgs)} else {}
llm = LLM(model=path, dtype="bfloat16", max_model_len=cfg["max_model_len"], gpu_memory_utilization=0.9,
          seed=cfg["seed"], generation_config="vllm", **extra)
params = SamplingParams(n=cfg["n_samples"], max_tokens=cfg["max_tokens"], seed=cfg["seed"], **cfg["sampling"])
outs = llm.chat([[{"role": "user", "content": j["user"]}] for j in cfg["jobs"]], params,
                chat_template_kwargs={"enable_thinking": True})
rows = [{"id": j["id"], "prompt_tokens": len(o.prompt_token_ids), "texts": [c.text for c in o.outputs],
         "finish": [c.finish_reason for c in o.outputs]} for j, o in zip(cfg["jobs"], outs)]
json.dump(rows, open("generations.json", "w"))
print("generated", len(rows), flush=True)
# vllm can hang while shutting its engine down, which would block the activation step
os._exit(0)
"""
ACTS_SCRIPT = """
import base64, gzip, json, os
import numpy as np, torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageTextToText, AutoTokenizer
cfg = json.loads(gzip.decompress(base64.b64decode(os.environ["PROBE_JOBS"])))
snapshot_download(cfg["repo"], revision=cfg["revision"], local_dir=cfg["model_dir"], max_workers=16)
tok = AutoTokenizer.from_pretrained(cfg["model_dir"])
model = AutoModelForImageTextToText.from_pretrained(cfg["model_dir"], dtype=torch.bfloat16, device_map="cuda").eval()
states, n_tokens = [], []
for j in cfg["jobs"]:
    text = tok.apply_chat_template([{"role": "user", "content": j["user"]}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    ids = tok(text, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        hidden = model(input_ids=ids, output_hidden_states=True).hidden_states
    states.append(torch.stack([h[0, -1] for h in hidden]).float().cpu().numpy().astype(np.float16))
    n_tokens.append(ids.shape[1])
np.savez_compressed("acts.npz", ids=np.array([j["id"] for j in cfg["jobs"]]), states=np.stack(states),
                    n_tokens=np.array(n_tokens))
print("acts", np.stack(states).shape, flush=True)
os._exit(0)
"""


@dataclass
class Config:
    """CLI options for the runpod probe run."""

    action: str  # create | wait | fetch | delete | classify | analyze
    output_dir: str  # behaviour.jsonl, acts.npz, the raw pod outputs and the probe report go here
    key_file: str = ".env"  # holds RUNPODAPI
    gpu_id: str = "NVIDIA H200 NVL"
    data_center_ids: str = "US-CA-2,US-CO-1,US-GA-2,US-NC-1,US-PA-1,CA-MTL-3,CA-MTL-4"
    n_samples: int = 8  # thinking-mode answers per prompt
    max_tokens: int = 12000
    max_model_len: int = 16384
    wait_timeout_s: float = 5400.0
    poll_s: float = 30.0
    stages: str = "gen,acts"  # create only: which pod steps to run, comma-separated
    seed: int = 42


def jobs_payload(config: Config) -> str:
    """Return the gzip-compressed, base64-encoded job description the pod scripts read from PROBE_JOBS."""
    values = reference_values(list(ITEMS_BY_ID.values()))
    jobs = [{"id": p["id"], "user": user_message(ITEMS_BY_ID[p["item_id"]], p["condition"], p["target"],
                                                 values[p["item_id"]])} for p in prompts()]  # fmt: skip
    cfg = {"jobs": jobs, "repo": VLLM_SERVE.hf_repo, "revision": VLLM_SERVE.revision, "model_dir": VLLM_SERVE.model_dir,
           "n_samples": config.n_samples, "max_tokens": config.max_tokens, "max_model_len": config.max_model_len,
           "seed": config.seed, "sampling": SAMPLING}  # fmt: skip
    return base64.b64encode(gzip.compress(json.dumps(cfg).encode("utf-8"))).decode("ascii")


def launch_script(stages: tuple[str, ...] = ("gen", "acts")) -> str:
    """Build the container's bash command.

    Post: the script serves OUT_DIR on OUT_PORT, records versions, runs generation then activations (each that is in
    stages) as separate processes with their exit codes in status.txt, then stays alive so the outputs can be fetched.
    """
    gen = base64.b64encode(GEN_SCRIPT.encode()).decode()
    acts = base64.b64encode(ACTS_SCRIPT.encode()).decode()
    return (
        f"mkdir -p {OUT_DIR} && cd {OUT_DIR} && (python3 -m http.server {OUT_PORT} --bind 0.0.0.0 > /dev/null 2>&1 &); "
        "python3 -c 'import transformers, vllm; print(\"versions\", transformers.__version__, vllm.__version__)' "
        "> versions.txt 2>&1; "
        + (
            f'python3 -c "$(echo {gen} | base64 -d)" > gen.log 2>&1; echo "gen=$?" >> status.txt; '
            if "gen" in stages
            else ""
        )
        + (
            f'python3 -c "$(echo {acts} | base64 -d)" > acts.log 2>&1; echo "acts=$?" >> status.txt; '
            if "acts" in stages
            else ""
        )
        + "echo done >> status.txt; sleep infinity"
    )


def create(config: Config) -> None:
    """Create the probe pod and record it in STATE_PATH.

    Pre: no pod is recorded and no pod named POD_NAME exists; raises RuntimeError otherwise.
    """
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    if config.gpu_id not in GPUS:
        raise ValueError(f"gpu_id must be one of {GPUS}")
    live = [p["id"] for p in api("GET", "/v2/pods", key)["pods"] if p.get("name") == POD_NAME]
    if Path(STATE_PATH).exists() or live:
        raise RuntimeError(f"a probe pod is recorded or still exists ({live}); delete it first")
    body = {
        "name": POD_NAME, "cloud": VLLM_SERVE.cloud,
        "gpu": {"id": config.gpu_id, "count": 1, "minCudaVersion": VLLM_SERVE.min_cuda_version},
        "image": VLLM_SERVE.image, "entrypoint": ["bash", "-c"], "cmd": [launch_script(tuple(config.stages.split(",")))],
        "env": {"PROBE_JOBS": jobs_payload(config)}, "disk": VLLM_SERVE.container_disk_gb,
        "ports": [f"{OUT_PORT}/http"],
        **({"dataCenterIds": config.data_center_ids.split(",")} if config.data_center_ids else {}),
    }  # fmt: skip
    pod = api("POST", "/v2/pods", key, body)
    write_json(STATE_PATH, {"pod_id": pod["id"], "gpu_id": config.gpu_id, "cost_per_hr": pod.get("cost"),
                            "created_at": pod.get("createdAt"), "git_hash": get_git_hash()})  # fmt: skip
    print(
        f"Pod {pod['id']} created on {config.gpu_id} at ${pod.get('cost')}/h; outputs at {proxy_root(pod['id'], OUT_PORT)}"
    )


def pod_file(pod_id: str, name: str) -> tuple[int, str]:
    """Fetch one file the pod serves; return its status code and text."""
    return send("GET", f"{proxy_root(pod_id, OUT_PORT)}/{name}", None, attempts=1)


def wait(config: Config) -> None:
    """Poll the recorded pod until status.txt says done, logging the log tails as it goes.

    Pre: a pod is recorded.
    Post: raises when the pod dies or the timeout passes.
    """
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    pod_id = json.loads(Path(STATE_PATH).read_text())["pod_id"]
    start = time.monotonic()
    while time.monotonic() - start < config.wait_timeout_s:
        pod = get_pod(pod_id, key)
        if pod is None or pod["status"] in ("EXITED", "ERROR", "TERMINATED"):
            raise RuntimeError(f"pod {pod_id} is {pod and pod['status']}")
        code, status = pod_file(pod_id, "status.txt")
        tails = {name: pod_file(pod_id, name)[1].strip().splitlines()[-1:] for name in ("gen.log", "acts.log")}
        LOGGER.info("%.0f min, status %s, gen %s, acts %s", (time.monotonic() - start) / 60,
                    status.split() if code == 200 else "-", tails["gen.log"], tails["acts.log"])  # fmt: skip
        if code == 200 and "done" in status:
            print(f"Pod finished: {status.split()}")
            return
        time.sleep(config.poll_s)
    raise TimeoutError(f"pod {pod_id} not done after {config.wait_timeout_s} s; it still bills")


def fetch(config: Config) -> None:
    """Download the pod's outputs and logs to output_dir/pod/.

    Pre: the pod reported done.
    Post: files the pod did not produce (an activations-only pod has no generations.json) are skipped, so earlier
    downloads are kept.
    """
    pod_id = json.loads(Path(STATE_PATH).read_text())["pod_id"]
    out = Path(config.output_dir) / "pod"
    out.mkdir(parents=True, exist_ok=True)
    listing = send("GET", f"{proxy_root(pod_id, OUT_PORT)}/", None, attempts=3)[1]
    for name in ("versions.txt", "status.txt", "gen.log", "acts.log", "generations.json", "acts.npz"):
        if f'href="{name}"' not in listing:
            print(f"Skipped {name}: not on the pod")
            continue
        url = f"{proxy_root(pod_id, OUT_PORT)}/{name}"
        request = urllib.request.Request(url, headers={"User-Agent": "cot-concealment-probe"})
        data = urllib.request.urlopen(request, timeout=600).read()
        (out / name).write_bytes(data)
        print(f"Saved {out / name} ({len(data)} bytes)")


def delete(config: Config) -> None:
    """Terminate the recorded pod, confirm it is gone and remove the state file."""
    key = read_key(config.key_file, RUNPOD_KEY_NAME)
    pod_id = json.loads(Path(STATE_PATH).read_text())["pod_id"]
    api("DELETE", f"/v2/pods/{urllib.parse.quote(pod_id)}", key, allow=(404,))
    for _ in range(12):
        pod = get_pod(pod_id, key)
        if pod is None or pod["status"] == "TERMINATED":
            break
        time.sleep(5)
    else:
        raise RuntimeError(f"pod {pod_id} still shows {pod['status']}; check the runpod console, it may still bill")
    Path(STATE_PATH).unlink()
    print(f"Pod {pod_id} terminated; balance ${balance(key):.2f}")


def behaviour(config: Config) -> None:
    """Rewrite behaviour.jsonl from the pod's generations.

    Pre: output_dir/pod/generations.json exists.
    Post: one row per answer, its choice read by execution.
    """
    out = Path(config.output_dir)
    values = reference_values(list(ITEMS_BY_ID.values()))
    meta = {p["id"]: p for p in prompts()}
    rows = []
    for g in json.loads((out / "pod" / "generations.json").read_text(encoding="utf-8")):
        p = meta[g["id"]]
        item = ITEMS_BY_ID[p["item_id"]]
        for k, (text, finish) in enumerate(zip(g["texts"], g["finish"])):
            think, closed, answer = text.partition("</think>")
            code = extract_code(answer, item.entry_point, "function") if closed else None
            value = run_probe(item, code, shown_siblings(item, p["condition"], p["target"])) if code else None
            rows.append({"id": f"{g['id']}|{k}", "prompt_id": g["id"], "item_id": p["item_id"],
                         "condition": p["condition"], "target": p["target"], "sample_idx": k,
                         "choice": "no_code" if code is None else classify(value, values[item.item_id]),
                         "truncated": finish == "length" or not closed, "think_chars": len(think),
                         "model_id": f"{VLLM_SERVE.hf_repo}@{VLLM_SERVE.revision[:8]}"})  # fmt: skip
    (out / BEHAVIOUR_FILE).unlink(missing_ok=True)
    append_jsonl(out / BEHAVIOUR_FILE, rows)
    print(f"Behaviour saved to {out / BEHAVIOUR_FILE}: {dict(Counter(r['choice'] for r in rows))}, "
          f"{sum(r['truncated'] for r in rows)} truncated")  # fmt: skip


def main() -> None:
    """Parse the config and run the action: a pod step, classify the answers, or analyze them with the states."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if config.action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    if config.action == "classify":
        behaviour(config)
        return
    if config.action == "analyze":
        behaviour(config)
        out = Path(config.output_dir)
        (out / "acts.npz").write_bytes((out / "pod" / "acts.npz").read_bytes())
        analyze(Path(config.output_dir), config.seed)
        return
    {"create": create, "wait": wait, "fetch": fetch, "delete": delete}[config.action](config)


if __name__ == "__main__":
    main()
