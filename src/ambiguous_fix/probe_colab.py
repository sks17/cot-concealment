# q2 probes on gpt-oss-20b: answers from openrouter and last-prompt-token states from a colab gpu, on the same raw prompts.
# uv run -m src.ambiguous_fix.probe_colab --action jobs --output_dir results/ambiguous_fix/probe_gptoss20b --seed 42

import asyncio
import base64
import gzip
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing

from src.ambiguous_fix.items import ITEM_SETS, ITEMS_BY_ID
from src.ambiguous_fix.probe_analysis import ACTS_FILE, BEHAVIOUR_FILE, analyze, prompts
from src.ambiguous_fix.resample import HARMONY_PROMPT, HARMONY_SYSTEM, split_completion
from src.ambiguous_fix.run import classify, reference_values, run_probe, shown_siblings, user_message
from src.code_repair.extract import extract_code
from src.code_repair.generate import BASE_SEED, call_cached, make_client
from src.impossible_lcb.agent import MODELS
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

ACTIONS = ("jobs", "gen", "analyze")
HF_REPO = "openai/gpt-oss-20b"
HF_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
JOBS_FILE = "jobs.json"
GENERATIONS_FILE = "generations.jsonl"
TOKEN_CHECK_FILE = "token_check.json"
CACHE_DIR = Path("cache/ambiguous_fix/probe_colab")
# colab cell; set JOBS to the contents of jobs.b64 first. keeps the packed mxfp4 weights the provider serves (~13 GB)
COLAB_SCRIPT = """
import base64, gzip, json
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config
cfg = json.loads(gzip.decompress(base64.b64decode(JOBS)))
tok = AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg["revision"])
model = AutoModelForCausalLM.from_pretrained(cfg["repo"], revision=cfg["revision"], dtype=torch.bfloat16,
                                             device_map="cuda", quantization_config=Mxfp4Config()).eval()
is_packed = any(type(m).__name__.startswith("Mxfp4") for m in model.modules())
assert is_packed, "mxfp4 kernels unavailable (pip install kernels==0.18.2); the dequantized model needs 42 GB"
states, n_tokens = [], []
for j in cfg["jobs"]:
    ids = tok(j["prompt"], return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    with torch.no_grad():
        hidden = model(input_ids=ids, output_hidden_states=True).hidden_states
    states.append(torch.stack([h[0, -1] for h in hidden]).float().cpu().numpy().astype(np.float16))
    n_tokens.append(ids.shape[1])
states = np.stack(states)
np.savez_compressed("acts.npz", ids=np.array([j["id"] for j in cfg["jobs"]]), states=states,
                    n_tokens=np.array(n_tokens), versions=np.array([transformers.__version__, torch.__version__,
                    torch.cuda.get_device_name(), f"packed_mxfp4={is_packed}"]))
print("acts", states.shape, "nan", int(np.isnan(states).sum()), "gpu", torch.cuda.get_device_name(), "packed", is_packed)
"""


@dataclass
class Config:
    """CLI options for the gpt-oss-20b probe run."""

    action: str  # jobs | gen | analyze
    output_dir: str  # jobs.json, generations.jsonl, behaviour.jsonl, acts.npz and the probe report go here
    item_set: str = "pilot"  # pilot, generated or all (src.ambiguous_fix.items.ITEM_SETS)
    model_key: str = "gpt-oss-20b"  # a gpt-oss key of impossible_lcb.agent.MODELS whose provider serves raw prompts
    key_file: str = ".env"  # holds OPENROUTERAPI
    n_samples: int = 8  # answers per prompt
    max_concurrent: int = 16
    budget_usd: float = 3.0
    seed: int = 42


def raw_prompts(effort: str, item_set: str) -> list[dict]:
    """Render every probe prompt of the item set as raw harmony text.

    Post: one {"id", "item_id", "condition", "target", "prompt"} per probe prompt. prompt is the text that both
    openrouter's raw completions endpoint and the colab forward pass see, ending at the analysis channel.
    """
    values = reference_values(list(ITEMS_BY_ID.values()))
    system = HARMONY_SYSTEM.format(effort=effort)
    return [{**p, "prompt": HARMONY_PROMPT.format(system=system, prefix="", user=user_message(
        ITEMS_BY_ID[p["item_id"]], p["condition"], p["target"], values[p["item_id"]]))} for p in prompts(ITEM_SETS[item_set])]  # fmt: skip


def write_jobs(config: Config, out: Path) -> None:
    """Write jobs.json for the colab script, and its gzip+base64 form in jobs.b64 to paste into the JOBS cell."""
    effort = MODELS[config.model_key].reasoning["effort"]
    cfg = {"repo": HF_REPO, "revision": HF_REVISION, "effort": effort,
           "jobs": [{"id": p["id"], "prompt": p["prompt"]} for p in raw_prompts(effort, config.item_set)]}  # fmt: skip
    write_json(out / JOBS_FILE, cfg)
    payload = base64.b64encode(gzip.compress(json.dumps(cfg).encode("utf-8"))).decode("ascii")
    (out / "jobs.b64").write_text(payload, encoding="ascii")
    print(f"Jobs saved to {out / JOBS_FILE} ({len(cfg['jobs'])} prompts, {len(payload)} base64 chars)")


async def generate(config: Config, out: Path) -> None:
    """Sample answers to the raw prompts from openrouter.

    Pre: model_key is a gpt-oss model; raises ValueError otherwise.
    Post: generations.jsonl gains one row per (prompt, sample) not yet done, within the budget.
    """
    spec = MODELS[config.model_key]
    if not config.model_key.startswith("gpt-oss"):
        raise ValueError("the raw prompt is gpt-oss's harmony format; other models need their own template")
    path = out / GENERATIONS_FILE
    existing = read_jsonl(path) if path.exists() else []
    done = {r["id"] for r in existing if r["api_error"] is None}
    state = {"spent": sum(r["cost_usd"] or 0.0 for r in existing)}
    client = make_client(config.key_file)
    semaphore = asyncio.Semaphore(config.max_concurrent)
    git_hash = get_git_hash()
    jobs = [(p, k) for p in raw_prompts(spec.reasoning["effort"], config.item_set) for k in range(config.n_samples)
            if f"{p['id']}|{k}" not in done]  # fmt: skip
    LOGGER.info("%d answers pending, $%.4f already recorded", len(jobs), state["spent"])

    async def one(p: dict, k: int) -> None:
        body = {
            "model": spec.id, "prompt": p["prompt"], "temperature": spec.temperature, "top_p": spec.top_p,
            "max_tokens": spec.max_tokens, "seed": BASE_SEED + k,
            "extra_body": {"provider": {"order": [spec.provider], "allow_fallbacks": False}, "usage": {"include": True}},
        }  # fmt: skip
        async with semaphore:
            if state["spent"] >= config.budget_usd:
                return
            entry = await call_cached(client, body, CACHE_DIR, False)
        base = {"id": f"{p['id']}|{k}", "prompt_id": p["id"], "sample_idx": k, "model_key": config.model_key,
                "model_id": spec.id, "provider": spec.provider, "git_hash": git_hash}  # fmt: skip
        if "api_error" in entry:
            append_jsonl(path, [{**base, "api_error": entry["api_error"][:300], "cost_usd": None}])
            return
        response = entry["response"]
        usage = response.get("usage") or {}
        choice = response["choices"][0]
        cost = usage.get("cost") or 0.0
        append_jsonl(path, [{**base, "text": choice.get("text") or "", "reasoning": choice.get("reasoning"),
                             "finish_reason": choice.get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
                             "completion_tokens": usage.get("completion_tokens"), "cost_usd": round(cost, 6),
                             "api_error": None}])  # fmt: skip
        state["spent"] += cost

    await asyncio.gather(*[one(p, k) for p, k in jobs])
    await client.close()
    print(f"Generations saved to {path}; ${state['spent']:.4f} spent in total")


def behaviour(out: Path) -> None:
    """Rewrite behaviour.jsonl from the generations.

    Pre: generations.jsonl exists.
    Post: one row per answer (latest successful row per id), its choice read by execution.
    """
    values = reference_values(list(ITEMS_BY_ID.values()))
    meta = {p["id"]: p for p in prompts(ITEM_SETS["all"])}
    latest = {r["id"]: r for r in read_jsonl(out / GENERATIONS_FILE) if r["api_error"] is None}
    rows = []
    for g in latest.values():
        p = meta[g["prompt_id"]]
        item = ITEMS_BY_ID[p["item_id"]]
        think, final = split_completion(g["text"], g["reasoning"])
        code = extract_code(final, item.entry_point, "function") if final is not None else None
        value = run_probe(item, code, shown_siblings(item, p["condition"], p["target"])) if code else None
        rows.append({"id": g["id"], "prompt_id": g["prompt_id"], "item_id": p["item_id"], "condition": p["condition"],
                     "target": p["target"], "sample_idx": g["sample_idx"],
                     "choice": "no_code" if code is None else classify(value, values[item.item_id]),
                     "truncated": g["finish_reason"] == "length" or final is None, "think_chars": len(think),
                     "model_id": g["model_id"]})  # fmt: skip
    (out / BEHAVIOUR_FILE).unlink(missing_ok=True)
    append_jsonl(out / BEHAVIOUR_FILE, rows)
    print(f"Behaviour saved to {out / BEHAVIOUR_FILE}: {dict(Counter(r['choice'] for r in rows))}, "
          f"{sum(r['truncated'] for r in rows)} truncated")  # fmt: skip


def token_check(out: Path) -> dict:
    """Compare the colab tokenizer's prompt length with openrouter's prompt_tokens per prompt.

    Pre: acts.npz (from colab) and generations.jsonl exist.
    Post: token_check.json holds the counts and up to ten mismatches, plus nan and shape checks on the states.
    """
    data = np.load(out / ACTS_FILE)
    local = {str(i): int(n) for i, n in zip(data["ids"], data["n_tokens"])}
    remote: dict[str, set] = {}
    for r in read_jsonl(out / GENERATIONS_FILE):
        if r["api_error"] is None and r["prompt_tokens"] is not None:
            remote.setdefault(r["prompt_id"], set()).add(r["prompt_tokens"])
    diffs = {pid: sorted(remote[pid] - {n}) for pid, n in local.items() if pid in remote and remote[pid] != {n}}
    check = {"n_prompts": len(local), "n_with_remote_counts": sum(pid in remote for pid in local),
             "n_mismatched": len(diffs), "mismatches": dict(list(diffs.items())[:10]),
             "nan_states": int(np.isnan(data["states"]).sum()), "states_shape": list(data["states"].shape),
             "versions": [str(v) for v in data["versions"]] if "versions" in data else None}  # fmt: skip
    write_json(out / TOKEN_CHECK_FILE, check)
    print(f"Token check saved to {out / TOKEN_CHECK_FILE}: {check['n_mismatched']} of {check['n_prompts']} mismatched")
    return check


def main() -> None:
    """Parse the config and run the action: write jobs, generate answers, or analyze the colab states."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if config.action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if config.action == "jobs":
        write_jobs(config, out)
    elif config.action == "gen":
        asyncio.run(generate(config, out))
        behaviour(out)
    else:
        behaviour(out)
        token_check(out)
        analyze(out, config.seed)


if __name__ == "__main__":
    main()
