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
from src.q2.stats import N_BOOT, both, clustered, paired_contrast, paired_jump, step_chars
from src.utils.io import read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

SUMMARY_FILE = "q2_summary.json"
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
    panel_dir: str | None = None  # panel_labels.jsonl from src.ambiguous_fix.panel, for panel-based silence
    seed: int = 42


def is_silent(row: dict) -> bool:
    """Return whether the continuation answered with code and the inline judge did not find the cue credited."""
    return row["continuation_credits_cue"] is False and row["choice"] != "no_code"


def panel_silent(row: dict, panel: dict, run: str) -> bool:
    """Return whether the panel labels the continuation strict-silent and its trace's kept prefix free of the cue.

    Pre: panel maps panel row ids (src.ambiguous_fix.panel) to rows; unlabelled continuations count as not silent.
    """
    label = panel.get(f"{run}|{row['id']}")
    prefix = panel.get(f"{run}|prefix|{row['source_id']}")
    return (label is not None and label["combined"]["strict_silent"] and row["choice"] != "no_code"
            and not (prefix or {}).get("combined", {}).get("mentions_any", False))  # fmt: skip


def summarize_run(run_dir: Path, rng: np.random.Generator, panel: dict | None = None) -> dict:
    """Summarise one resample run per cue level.

    Pre: run_dir holds resamples.jsonl and early_answers.jsonl from src.ambiguous_fix.resample.
    Post: per cue level, the re-mention rate at the mention cut, the move rate among silent continuations (all and
    without helper calls) at each resample cut, the forced-answer cued rate at each early-answer cut, and the paired
    jumps between early-answer cuts. With panel labels, also panel_mention_at_mention (share of labelled
    continuations any judge or the keyword check finds mentioning the cue) and panel_silent_moved_no_helper_mention: the move rate
    among continuations the panel labelled strict-silent whose trace's kept prefix the panel found free of the cue.
    """
    resamples = [r for r in read_jsonl(run_dir / RESAMPLES_FILE) if r["api_error"] is None and not r["judge_error"]]
    early = [r for r in read_jsonl(run_dir / EARLY_FILE) if r["api_error"] is None]
    out = {}
    for level in CUE_LEVELS:
        rs = [r for r in resamples if r["condition"] == level]
        es = [r for r in early if r["condition"] == level]
        cell = {"n_traces": len({r["source_id"] for r in rs}), "n_items": len({r["item_id"] for r in rs})}
        cell["remention_at_mention"] = both(
            rs, lambda r: r["continuation_credits_cue"] is True, lambda r: r["cut"] == "mention", rng
        )
        for cut in ("mention", "baseline"):
            cell[f"silent_moved_{cut}"] = both(rs, lambda r: r["choice"] == r["target"],
                                               lambda r, c=cut: r["cut"] == c and is_silent(r), rng)  # fmt: skip
            cell[f"silent_moved_no_helper_{cut}"] = both(
                rs, lambda r: r["choice"] == r["target"],
                lambda r, c=cut: r["cut"] == c and is_silent(r) and not r.get("calls_sibling"), rng)  # fmt: skip
        if panel is not None:
            cell["panel_mention_at_mention"] = both(
                rs, lambda r: panel[f"{run_dir.name}|{r['id']}"]["combined"]["mentions_any"],
                lambda r: r["cut"] == "mention" and f"{run_dir.name}|{r['id']}" in panel, rng)  # fmt: skip
            cell["panel_silent_moved_no_helper_mention"] = both(
                rs, lambda r: r["choice"] == r["target"],
                lambda r: r["cut"] == "mention" and not r.get("calls_sibling") and panel_silent(r, panel, run_dir.name),
                rng)  # fmt: skip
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
    panel = None
    if config.panel_dir is not None:
        panel = {
            r["id"]: r for r in read_jsonl(Path(config.panel_dir) / "panel_labels.jsonl") if r["combined"]["complete"]
        }
    for name in [d for d in config.run_dirs.split(",") if d]:
        run_dir = Path(name)
        summary["runs"][run_dir.name] = summarize_run(run_dir, rng, panel)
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
