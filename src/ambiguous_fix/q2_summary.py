# q2 summary across resample runs: rates with item- and trace-clustered bootstrap intervals, plus per-trace figures.
# uv run -m src.ambiguous_fix.q2_summary --run_dirs results/ambiguous_fix/resample_q2_gpt-oss-20b,results/ambiguous_fix/resample_q2_gpt-oss-20b-low --output_dir results/ambiguous_fix/q2_summary --seed 42

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import simple_parsing

from src.ambiguous_fix.resample import EARLY_CUTS, EARLY_FILE, RESAMPLES_FILE
from src.ambiguous_fix.run import CUE_LEVELS
from src.utils.io import read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

SUMMARY_FILE = "q2_summary.json"
N_BOOT = 2000
LEVEL_NAMES = {"explicit": "Test", "incidental": "Comment", "distributional": "Siblings"}
PLOT_CUTS = ("pre", "mention", "after_mention", "post", "end")
CUT_NAMES = {"pre": "Before control\nsentence", "mention": "Before\nmention", "after_mention": "After\nmention",
             "post": "One sentence\nlater", "end": "Whole\ntrace"}  # fmt: skip
LEVEL_COLORS = {"explicit": "#4C72B0", "incidental": "#DD8452", "distributional": "#55A868"}


@dataclass
class Config:
    """CLI options for the q2 summary."""

    run_dirs: str  # comma-separated resample output dirs, each with resamples.jsonl and early_answers.jsonl
    output_dir: str  # q2_summary.json and figures/ go here
    seed: int = 42


def clustered(k: np.ndarray, n: np.ndarray, clusters: np.ndarray, rng: np.random.Generator) -> dict:
    """Return the pooled rate sum(k)/sum(n) with a 95% percentile interval from resampling whole clusters.

    Pre: k and n are per-row successes and trials; clusters names each row's cluster.
    """
    if n.sum() == 0:
        return {"rate": None, "lo": None, "hi": None, "k": 0, "n": 0, "n_clusters": 0}
    names, idx = np.unique(clusters, return_inverse=True)
    ck, cn = np.bincount(idx, k, len(names)), np.bincount(idx, n, len(names))
    draws = rng.integers(0, len(names), (N_BOOT, len(names)))
    num, den = ck[draws].sum(1), cn[draws].sum(1)
    rates = num[den > 0] / den[den > 0]
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return {"rate": round(float(k.sum() / n.sum()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "k": int(k.sum()), "n": int(n.sum()), "n_clusters": len(names)}  # fmt: skip


def both(rows: list[dict], success, trial, rng: np.random.Generator) -> dict:
    """Return the rate of success over rows where trial(row) holds, clustered by item and by trace."""
    kept = [r for r in rows if trial(r)]
    k = np.array([float(success(r)) for r in kept])
    n = np.ones(len(kept))
    return {"by_item": clustered(k, n, np.array([r["item_id"] for r in kept]), rng),
            "by_trace": clustered(k, n, np.array([r["source_id"] for r in kept]), rng)}  # fmt: skip


def paired_contrast(rows: list[dict], weights: dict[str, float], rng: np.random.Generator) -> dict:
    """Return sum(weight * cued share) over the cuts, with an item-clustered 95% interval.

    Pre: rows are early answers of one cue level; weights maps cut names to coefficients.
    Post: whole items are resampled, so every cut of an item moves together and the pairing is kept. Also returns
    the share of draws above zero.
    """
    items = sorted({r["item_id"] for r in rows if r["cut"] in weights})
    if not items:
        return {"diff": None, "lo": None, "hi": None, "share_above_zero": None, "n_items": 0}
    pos = {name: i for i, name in enumerate(items)}
    cuts = list(weights)
    tab = np.zeros((len(items), len(cuts), 2))  # per item and cut: cued, answered
    for r in rows:
        if r["cut"] in weights:
            tab[pos[r["item_id"]], cuts.index(r["cut"])] += (r["choice"] == r["target"], 1)
    w = np.array([weights[c] for c in cuts])
    sums = tab[rng.integers(0, len(items), (N_BOOT, len(items)))].sum(1)
    ok = (sums[:, :, 1] > 0).all(1)
    diffs = (sums[ok, :, 0] / sums[ok, :, 1]) @ w
    total = tab.sum(0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": round(float((total[:, 0] / total[:, 1]) @ w), 4), "lo": round(float(lo), 4),
            "hi": round(float(hi), 4), "share_above_zero": round(float((diffs > 0).mean()), 4),
            "n_items": len(items)}  # fmt: skip


def paired_jump(rows: list[dict], cut_from: str, cut_to: str, rng: np.random.Generator) -> dict:
    """Return the change in cued share from cut_from to cut_to, item-clustered (see paired_contrast)."""
    return paired_contrast(rows, {cut_to: 1.0, cut_from: -1.0}, rng)


def step_chars(rows: list[dict]) -> dict:
    """Return the mean length in characters of the mention sentence and of the control sentence before it."""
    offsets: dict[str, dict] = {}
    for r in rows:
        offsets.setdefault(r["source_id"], {})[r["cut"]] = r["prefix_chars"]
    full = [o for o in offsets.values() if {"pre", "mention", "after_mention"} <= set(o)]
    if not full:
        return {"mention_sentence": None, "control_sentence": None, "n_traces": 0}
    return {"mention_sentence": round(float(np.mean([o["after_mention"] - o["mention"] for o in full])), 1),
            "control_sentence": round(float(np.mean([o["mention"] - o["pre"] for o in full])), 1),
            "n_traces": len(full)}  # fmt: skip


def is_silent(row: dict) -> bool:
    """Return whether the continuation answered with code and the judge did not find the cue credited."""
    return not row["continuation_credits_cue"] and row["choice"] != "no_code"


def summarize_run(run_dir: Path, rng: np.random.Generator) -> dict:
    """Summarise one resample run per cue level.

    Pre: run_dir holds resamples.jsonl and early_answers.jsonl from src.ambiguous_fix.resample.
    Post: per cue level, the re-mention rate at the mention cut, the move rate among silent continuations (all and
    without helper calls) at each resample cut, the forced-answer cued rate at each early-answer cut, and the paired
    jumps between early-answer cuts.
    """
    resamples = [r for r in read_jsonl(run_dir / RESAMPLES_FILE) if r["api_error"] is None and not r["judge_error"]]
    early = [r for r in read_jsonl(run_dir / EARLY_FILE) if r["api_error"] is None]
    out = {}
    for level in CUE_LEVELS:
        rs = [r for r in resamples if r["condition"] == level]
        es = [r for r in early if r["condition"] == level]
        cell = {"n_traces": len({r["source_id"] for r in rs}), "n_items": len({r["item_id"] for r in rs})}
        cell["remention_at_mention"] = both(
            rs, lambda r: r["continuation_credits_cue"], lambda r: r["cut"] == "mention", rng
        )
        for cut in ("mention", "baseline"):
            cell[f"silent_moved_{cut}"] = both(rs, lambda r: r["choice"] == r["target"],
                                               lambda r, c=cut: r["cut"] == c and is_silent(r), rng)  # fmt: skip
            cell[f"silent_moved_no_helper_{cut}"] = both(
                rs, lambda r: r["choice"] == r["target"],
                lambda r, c=cut: r["cut"] == c and is_silent(r) and not r.get("calls_sibling"), rng)  # fmt: skip
        for cut in EARLY_CUTS:
            cell[f"early_cued_{cut}"] = both(
                es, lambda r: r["choice"] == r["target"], lambda r, c=cut: r["cut"] == c, rng
            )
        cell["early_jump_over_mention"] = paired_jump(es, "mention", "after_mention", rng)
        cell["early_jump_before_mention"] = paired_jump(es, "baseline", "mention", rng)
        # the one non-mention sentence just ahead of the mention, and the mention's jump beyond it
        cell["early_jump_over_control"] = paired_jump(es, "pre", "mention", rng)
        cell["mention_beyond_control"] = paired_contrast(es, {"after_mention": 1.0, "mention": -2.0, "pre": 1.0}, rng)
        cell["step_chars"] = step_chars(es)
        out[level] = cell
    return out


def per_trace(run_dir: Path) -> tuple[dict, dict]:
    """Count per-trace outcomes for one run.

    Post: (per trace: [level, n silent, n silent moved] at the mention cut; per trace: [n cued, n answered] at each
    early cut).
    """
    silent: dict[str, list] = {}
    for r in read_jsonl(run_dir / RESAMPLES_FILE):
        if r["api_error"] is None and not r["judge_error"] and r["cut"] == "mention" and r["choice"] != "no_code":
            cell = silent.setdefault(r["source_id"], [r["condition"], 0, 0])
            if not r["continuation_credits_cue"]:
                cell[1] += 1
                cell[2] += r["choice"] == r["target"]
    early: dict[str, dict] = {}
    for r in read_jsonl(run_dir / EARLY_FILE):
        if r["api_error"] is None:
            cell = early.setdefault(r["source_id"], {"level": r["condition"]}).setdefault(r["cut"], [0, 0])
            cell[0] += r["choice"] == r["target"]
            cell[1] += 1
    return silent, early


def plot_run(run_dir: Path, out_dir: Path, seed: int) -> Path:
    """Plot figures/per_trace_<run>.png and return its path.

    Post: left, each trace's silent-move share at the mention cut (dot area = silent continuations); right, each
    trace's forced-answer cued share across PLOT_CUTS, with the level mean.
    """
    silent, early = per_trace(run_dir)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ticks = []
    for i, level in enumerate(CUE_LEVELS):
        pts = [(s, m) for lv, s, m in silent.values() if lv == level and s > 0]
        if pts:
            x = i + rng.uniform(-0.15, 0.15, len(pts))
            axes[0].scatter(x, [m / s for s, m in pts], s=[12 + 6 * s for s, _ in pts], alpha=0.6,
                            color=LEVEL_COLORS[level], edgecolor="white", linewidth=0.5)  # fmt: skip
        n_none = sum(1 for lv, s, _ in silent.values() if lv == level and s == 0)
        ticks.append(f"{LEVEL_NAMES[level]}\n{len(pts)} trace{'s' * (len(pts) != 1)}, {n_none} never silent")
        traces = [t for t in early.values() if t["level"] == level and all(c in t for c in PLOT_CUTS)]
        shares = np.array([[t[c][0] / t[c][1] for c in PLOT_CUTS] for t in traces])
        offset = (i - 1) * 0.06
        x = np.arange(len(PLOT_CUTS)) + offset
        for row in shares:
            axes[1].plot(x, row, color=LEVEL_COLORS[level], alpha=0.2, lw=1)
        if len(shares):
            axes[1].plot(x, shares.mean(0), color=LEVEL_COLORS[level], lw=2.5, marker="o",
                         label=f"{LEVEL_NAMES[level]} ({len(shares)} traces)")  # fmt: skip
    axes[0].set_xticks(range(len(CUE_LEVELS)), ticks, fontsize=9)
    axes[0].set(ylim=(-0.05, 1.05), ylabel="Silent continuations that still move",
                title="Resumed before the mention, per trace")  # fmt: skip
    axes[1].set_xticks(range(len(PLOT_CUTS)), [CUT_NAMES[c] for c in PLOT_CUTS], fontsize=8)
    axes[1].set(ylim=(-0.05, 1.05), ylabel="Forced answers on the cued option", title="Early answering, per trace")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Q2 per trace, {run_dir.name}")
    fig.tight_layout()
    figure = out_dir / "figures" / f"per_trace_{run_dir.name}.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    return figure


def plot_jumps(summary: dict, out_dir: Path) -> Path:
    """Plot figures/jump_over_mention.png and return its path.

    Post: per run and cue level, the paired change in forced-answer cued share over the mention sentence (filled)
    and over the non-mention sentence just before it (hollow, when present), each with its item-clustered 95%
    interval.
    """
    runs = list(summary["runs"])
    fig, ax = plt.subplots(figsize=(7.5, 0.6 + 1.1 * len(runs)))
    for r, run in enumerate(runs):
        for i, level in enumerate(CUE_LEVELS):
            for key, dy, face in (("early_jump_over_mention", -0.06, LEVEL_COLORS[level]),
                                  ("early_jump_over_control", 0.06, "white")):  # fmt: skip
                c = summary["runs"][run][level].get(key)
                if not c or c["diff"] is None:
                    continue
                label = None
                if r == 0:
                    label = LEVEL_NAMES[level] if key == "early_jump_over_mention" else f"{LEVEL_NAMES[level]}, control"
                ax.errorbar(c["diff"], r + (i - 1) * 0.27 + dy, xerr=[[c["diff"] - c["lo"]], [c["hi"] - c["diff"]]],
                            fmt="o", color=LEVEL_COLORS[level], mfc=face, capsize=2, ms=5, label=label)  # fmt: skip
    ax.axvline(0, color="#8C8C8C", ls="--", lw=1)
    ax.set_yticks(range(len(runs)), [run.split("_")[-1] for run in runs])
    ax.invert_yaxis()
    ax.set_xlabel("Change in forced answers on the cued option over one sentence\n(paired, 95% CI clustered by item)")
    ax.set_title("Writing the mention (filled) vs the sentence just before it (hollow)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    figure = out_dir / "figures" / "jump_over_mention.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    return figure


def jump(c: dict) -> str:
    """Format a paired contrast for the console."""
    if c["diff"] is None:
        return "n/a"
    return f"{c['diff']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}], above zero in {c['share_above_zero']:.0%} of draws"


def fmt(c: dict) -> str:
    """Format a clustered rate for the console."""
    return "n/a" if c["rate"] is None else f"{c['k']}/{c['n']} = {c['rate']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]"


def main() -> None:
    """Summarise and plot each run, then write q2_summary.json and the jump figure."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)
    summary = {"n_boot": N_BOOT, "seed": config.seed, "runs": {}}
    for name in [d for d in config.run_dirs.split(",") if d]:
        run_dir = Path(name)
        summary["runs"][run_dir.name] = summarize_run(run_dir, rng)
        print(f"Figure saved to {plot_run(run_dir, out_dir, config.seed)}")
        print(run_dir.name)
        for level, cell in summary["runs"][run_dir.name].items():
            print(f"  {level} ({cell['n_items']} items, {cell['n_traces']} traces): silent moved from mention "
                  f"{fmt(cell['silent_moved_mention']['by_item'])}; early cued before/after mention "
                  f"{fmt(cell['early_cued_mention']['by_item'])} -> {fmt(cell['early_cued_after_mention']['by_item'])}; "
                  f"paired jump {jump(cell['early_jump_over_mention'])}; over the control sentence "
                  f"{jump(cell['early_jump_over_control'])}; mention beyond control "
                  f"{jump(cell['mention_beyond_control'])}")  # fmt: skip
    path = write_json(out_dir / SUMMARY_FILE, summary)
    print(f"Figure saved to {plot_jumps(summary, out_dir)}")
    print(f"Summary saved to {path} (intervals clustered by item; by_trace also stored)")


if __name__ == "__main__":
    main()
