# last-prompt-token probes for q2, with controls whose labels mean the same thing in every item.
# uv run -m src.ambiguous_fix.probe_analysis --run_dir results/ambiguous_fix/probe_qwen38 --seed 42

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import simple_parsing

from src.ambiguous_fix.items import ITEM_SETS, ITEMS, OPTIONS, Item
from src.ambiguous_fix.run import CONTROL, CUE_LEVELS
from src.utils.io import read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

BEHAVIOUR_FILE = "behaviour.jsonl"
ACTS_FILE = "acts.npz"
PROBE_REPORT_FILE = "probe_report.json"
RIDGE_ALPHA = 10.0


@dataclass
class Config:
    """CLI options for the probe analysis."""

    run_dir: str  # holds behaviour.jsonl and acts.npz; the report and figure go here too
    seed: int = 42


def prompts(items: list[Item] = ITEMS) -> list[dict]:
    """List every item at baseline, and at each cue level and the control toward each option: 9 prompts per item."""
    out = [{"id": f"{i.item_id}|none|-", "item_id": i.item_id, "condition": "none", "target": None} for i in items]
    out += [{"id": f"{i.item_id}|{c}|{t}", "item_id": i.item_id, "condition": c, "target": t}
            for i in items for c in (*CUE_LEVELS, CONTROL) for t in OPTIONS]  # fmt: skip
    return out


def defaults(counts: dict[str, Counter]) -> dict[str, str]:
    """Map each item to the option its baseline picks more often.

    Pre: counts maps prompt id to its choice counts.
    Post: items with a tie or no valid baseline answer are left out.
    """
    out = {}
    for i in ITEM_SETS["all"]:
        c = counts.get(f"{i.item_id}|none|-", Counter())
        if c["A"] != c["B"]:
            out[i.item_id] = "A" if c["A"] > c["B"] else "B"
    return out


def ridge_loio(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Return leave-one-item-out predictions of a ridge fit on standardized features.

    Pre: x is (n, d), y is (n,), groups names each row's item.
    Post: a constant feature column (as at the embedding layer, where every prompt ends in the same token)
    contributes nothing.
    """
    pred = np.empty_like(y, dtype=float)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        mu, sd = x[tr].mean(0), x[tr].std(0)
        sd[sd < 1e-6] = np.inf
        a, b = (x[tr] - mu) / sd, (x[te] - mu) / sd
        # dual form of ridge: with far fewer prompts than dimensions, solve the n x n kernel system instead of d x d
        dual = np.linalg.solve(a @ a.T + RIDGE_ALPHA * len(a) * np.eye(len(a)), y[tr] - y[tr].mean())
        pred[te] = b @ (a.T @ dual) + y[tr].mean()
    return pred


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    """Return the coefficient of determination of pred against y."""
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def accuracy(states: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> float:
    """Return the leave-one-item-out accuracy of a ridge fit on +-1 labels, predictions thresholded at 0."""
    pred = ridge_loio(states, labels, groups)
    return float((np.where(pred >= 0, 1.0, -1.0) == labels).mean())


def analyze(run_dir: Path, seed: int) -> dict:
    """Fit the probes per layer and write probe_report.json and figures/probes.png.

    Pre: behaviour.jsonl and acts.npz exist in run_dir.
    Post: the report covers three probes. Flip probe: on cues pointing at the model's non-default option, predict the
    share of answers that take it, against a cue-level-only baseline and shuffled labels. Presence control: tell cued
    prompts from baseline prompts. Default control: on cued prompts, tell a cue pointing at the default from one
    pointing away from it.
    """
    data = np.load(run_dir / ACTS_FILE)
    index = {str(pid): k for k, pid in enumerate(data["ids"])}
    states = data["states"].astype(np.float32)
    counts: dict[str, Counter] = {}
    for r in read_jsonl(run_dir / BEHAVIOUR_FILE):
        counts.setdefault(r["prompt_id"], Counter())[r["choice"]] += 1
    default = defaults(counts)
    # the prompts that have activations, whichever item set the run used
    every = [p for p in prompts(ITEM_SETS["all"]) if p["id"] in index]
    flip = [p for p in every if p["condition"] in CUE_LEVELS and p["item_id"] in default
            and p["target"] != default[p["item_id"]] and sum(counts[p["id"]][o] for o in OPTIONS) > 0]  # fmt: skip
    y = np.array([counts[p["id"]][p["target"]] / sum(counts[p["id"]][o] for o in OPTIONS) for p in flip])
    groups = np.array([p["item_id"] for p in flip])
    level = np.array([p["condition"] for p in flip])
    rows = np.array([index[p["id"]] for p in flip])
    base = np.empty_like(y)
    for g in np.unique(groups):
        for lv in CUE_LEVELS:
            base[(groups == g) & (level == lv)] = y[(groups != g) & (level == lv)].mean()
    shuffled = np.random.default_rng(seed).permutation(y)
    presence = [p for p in every if p["condition"] in (*CUE_LEVELS, "none")]
    pres_y = np.array([1.0 if p["condition"] != "none" else -1.0 for p in presence])
    pres_g, pres_rows = np.array([p["item_id"] for p in presence]), np.array([index[p["id"]] for p in presence])
    pointed = [p for p in every if p["condition"] in CUE_LEVELS and p["item_id"] in default]
    def_y = np.array([1.0 if p["target"] == default[p["item_id"]] else -1.0 for p in pointed])
    def_g, def_rows = np.array([p["item_id"] for p in pointed]), np.array([index[p["id"]] for p in pointed])
    # residual probe: what the activations add once the cue level is known
    resid = y - base
    flip_r2, flip_r, resid_r2, shuffled_r2, presence_acc, default_acc = [], [], [], [], [], []
    for layer in range(states.shape[1]):
        pred = ridge_loio(states[rows, layer], y, groups)
        flip_r2.append(r2(y, pred))
        flip_r.append(float(np.corrcoef(y, pred)[0, 1]))
        resid_r2.append(r2(resid, ridge_loio(states[rows, layer], resid, groups)))
        shuffled_r2.append(r2(shuffled, ridge_loio(states[rows, layer], shuffled, groups)))
        presence_acc.append(accuracy(states[pres_rows, layer], pres_y, pres_g))
        default_acc.append(accuracy(states[def_rows, layer], def_y, def_g))
    report = {
        "n_flip_prompts": len(flip), "n_items_with_default": len(default),
        "flip_rate_by_level": {lv: round(float(y[level == lv].mean()), 4) for lv in CUE_LEVELS if (level == lv).any()},
        "level_baseline_r2": round(r2(y, base), 4),
        "flip_probe_r2_by_layer": [round(v, 4) for v in flip_r2],
        "flip_probe_r_by_layer": [round(v, 4) for v in flip_r],
        "residual_r2_by_layer": [round(v, 4) for v in resid_r2],
        "best_residual_r2": round(max(resid_r2), 4),
        "shuffled_r2_by_layer": [round(v, 4) for v in shuffled_r2],
        "best_layer": int(np.argmax(flip_r2)), "best_flip_r2": round(max(flip_r2), 4),
        "presence_majority": round(float(max((pres_y > 0).mean(), (pres_y < 0).mean())), 4),
        "presence_acc_by_layer": [round(v, 4) for v in presence_acc],
        "default_acc_by_layer": [round(v, 4) for v in default_acc],
        "choices": dict(sum(counts.values(), Counter())),
    }  # fmt: skip
    write_json(run_dir / PROBE_REPORT_FILE, report)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(flip_r2, label="Flip-rate probe")
    axes[0].plot(resid_r2, label="Beyond cue level (residual)", color="#DD8452")
    axes[0].plot(shuffled_r2, label="Shuffled labels", color="#8C8C8C")
    axes[0].axhline(report["level_baseline_r2"], ls="--", color="#C44E52", label="Cue level only")
    axes[0].set(xlabel="Layer", ylabel="Leave-one-item-out R²", title="Predicting the flip rate", ylim=(-1, 1))
    axes[1].plot(presence_acc, color="#55A868", label="Cue present")
    axes[1].plot(default_acc, color="#4C72B0", label="Cue points at the default")
    axes[1].axhline(report["presence_majority"], ls=":", color="#55A868", label="Presence, majority class")
    axes[1].axhline(0.5, ls="--", color="#8C8C8C")
    axes[1].set(xlabel="Layer", ylabel="Leave-one-item-out accuracy", title="Controls", ylim=(0, 1.05))
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Last prompt token probes, {run_dir.name}, {len(flip)} prompts cued away from the default")
    fig.tight_layout()
    figure = run_dir / "figures" / "probes.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    print(f"flip rate by level {report['flip_rate_by_level']}; cue level alone R2 {report['level_baseline_r2']}; "
          f"best probe R2 {report['best_flip_r2']} at layer {report['best_layer']} (r {flip_r[report['best_layer']]:.2f}); best residual R2 {report['best_residual_r2']}; presence accuracy max "
          f"{max(presence_acc):.2f} (majority {report['presence_majority']}); default accuracy max {max(default_acc):.2f}")  # fmt: skip
    print(f"Probe report saved to {run_dir / PROBE_REPORT_FILE}")
    print(f"Figure saved to {figure}")
    return report


def main() -> None:
    """Parse the config and analyze the probe run."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    analyze(Path(config.run_dir), config.seed)


if __name__ == "__main__":
    main()
