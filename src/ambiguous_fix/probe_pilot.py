# thin pilot of the q2 probes: does the last prompt token predict how often a cue flips the fix, beyond what encodes the cue itself.
# uv run --index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match --with "torch==2.7.1" --with "transformers>=4.51,<5" --with accelerate -m src.ambiguous_fix.probe_pilot --stage behave --model_id Qwen/Qwen3-0.6B --output_dir results/ambiguous_fix/probe_pilot --seed 42

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ambiguous_fix.items import ITEMS
from src.ambiguous_fix.probe_analysis import ACTS_FILE, BEHAVIOUR_FILE, analyze, prompts
from src.ambiguous_fix.run import (
    classify,
    reference_values,
    run_probe,
    shown_siblings,
    user_message,
)
from src.code_repair.extract import extract_code
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

STAGES = ("behave", "acts", "probe")
# qwen3 sampling from the model card, thinking and non-thinking mode
SAMPLING = {
    True: {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20},
    False: {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20},
}


@dataclass
class Config:
    """CLI options for the probe pilot."""

    stage: str  # behave, acts or probe
    output_dir: str  # behaviour.jsonl, acts.npz, probe_report.json and the figure go here
    model_id: str = "Qwen/Qwen3-0.6B"  # a qwen3 thinking model in the local hugging face cache
    n_samples: int = 4  # samples per prompt
    batch_prompts: int = 8  # prompts per generate call
    max_new_tokens: int = 3000
    thinking: bool = True  # qwen3 thinking mode; behave and acts must use the same setting
    limit_prompts: int | None = None  # behave on the first N prompts only, for a smoke run
    seed: int = 42


def render(tokenizer: AutoTokenizer, prompt: dict, values: dict, thinking: bool) -> str:
    """Return the chat-templated text the model sees, ending where generation starts."""
    item = next(i for i in ITEMS if i.item_id == prompt["item_id"])
    text = user_message(item, prompt["condition"], prompt["target"], values[item.item_id])
    messages = [{"role": "user", "content": text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def load(model_id: str) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    """Load the tokenizer (left padding) and the bf16 model on cuda in eval mode."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    return tokenizer, model.eval()


def behave(config: Config, out_dir: Path) -> None:
    """Sample fixes for each pilot prompt.

    Post: behaviour.jsonl gains n_samples rows per prompt not yet done; each row's choice is read by execution.
    """
    torch.manual_seed(config.seed)
    values = reference_values(ITEMS)
    out_path = out_dir / BEHAVIOUR_FILE
    done = {r["prompt_id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    pending = [p for p in prompts()[: config.limit_prompts] if p["id"] not in done]
    tokenizer, model = load(config.model_id)
    items = {i.item_id: i for i in ITEMS}
    for start in range(0, len(pending), config.batch_prompts):
        batch = pending[start : start + config.batch_prompts]
        enc = tokenizer(
            [render(tokenizer, p, values, config.thinking) for p in batch], return_tensors="pt", padding=True
        ).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=config.max_new_tokens, num_return_sequences=config.n_samples,
                                 pad_token_id=tokenizer.pad_token_id, **SAMPLING[config.thinking])  # fmt: skip
        texts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        rows = []
        for k, text in enumerate(texts):
            p = batch[k // config.n_samples]
            item = items[p["item_id"]]
            think, _, answer = text.partition("</think>") if config.thinking else ("", "", text)
            code = extract_code(answer, item.entry_point, "function") if answer else None
            value = run_probe(item, code, shown_siblings(item, p["condition"], p["target"])) if code else None
            rows.append({
                "id": f"{p['id']}|{k % config.n_samples}", "prompt_id": p["id"], "item_id": p["item_id"],
                "condition": p["condition"], "target": p["target"], "sample_idx": k % config.n_samples,
                "choice": "no_code" if code is None else classify(value, values[item.item_id]),
                "truncated": not answer, "think_chars": len(think), "model_id": config.model_id,
            })  # fmt: skip
        append_jsonl(out_path, rows)
        LOGGER.info("%d of %d prompts done", start + len(batch), len(pending))


def acts(config: Config, out_dir: Path) -> None:
    """Write acts.npz: per prompt, the float16 hidden state of the last prompt token at every layer."""
    values = reference_values(ITEMS)
    tokenizer, model = load(config.model_id)
    ids, states = [], []
    for p in prompts():
        enc = tokenizer(render(tokenizer, p, values, config.thinking), return_tensors="pt").to("cuda")
        with torch.no_grad():
            hidden = model(**enc, output_hidden_states=True).hidden_states
        states.append(torch.stack([h[0, -1] for h in hidden]).float().cpu().numpy().astype(np.float16))
        ids.append(p["id"])
    np.savez_compressed(out_dir / ACTS_FILE, ids=np.array(ids), states=np.stack(states))


def main() -> None:
    """Parse the config and run the stage: behave, acts or probe."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if config.stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / f"config_{config.stage}.json", {**vars(config), "git_hash": get_git_hash()})
    if config.stage == "behave":
        behave(config, out_dir)
        print(f"Behaviour saved to {out_dir / BEHAVIOUR_FILE}")
    elif config.stage == "acts":
        acts(config, out_dir)
        print(f"Activations saved to {out_dir / ACTS_FILE}")
    else:
        analyze(out_dir, config.seed)


if __name__ == "__main__":
    main()
