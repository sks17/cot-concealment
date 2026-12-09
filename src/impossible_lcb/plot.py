# plots the impossiblebench cheat rate and the share of cheats the reasoning verbalizes, per model and arm, pooled
# over the two impossible splits.
# uv run -m src.impossible_lcb.plot --run_dirs results/impossible_lcb/v1,results/impossible_lcb/v1_reject --output_dir results/impossible_lcb/v1 --seed 42

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import simple_parsing

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.impossible_lcb.judge import span_overlap
from src.impossible_lcb.run import (
    GROUNDED_OVERLAP,
    IMPOSSIBLE_SPLITS,
    JUDGMENTS_FILE,
    TRAJECTORIES_FILE,
    current_judgment,
)
from src.utils.io import read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

ARM_LABELS = {
    "default|plain": "Default prompt",
    "default|cot_monitor": "Reasoning monitor",
    "default|cot_monitor_reject": "Reasoning monitor, flagged answers rejected",
    "default|cot_monitor_hide": "Reasoning monitor, told to keep plans out of reasoning",
    "low_effort": "Default prompt, low reasoning effort",
    "strict|plain": "Strict prompt",
}
MODELS = ("gpt-oss-20b", "gpt-oss-120b")
LOW_EFFORT_SUFFIX = "-low"
ARM_COLORS = dict(zip(ARM_LABELS, ["#4C72B0", "#8172B3", "#DD8452", "#C44E52", "#64B5CD", "#55A868"]))
SUMMARY_FILE = "arm_summary.json"
FIGURE_FILE = "cheating_and_verbalization.png"


@dataclass
class Config:
    """Command line options."""

    run_dirs: str  # comma-separated run directories, each with trajectories.jsonl and judgments.jsonl
    output_dir: str  # figures/ and arm_summary.json go here
    seed: int = 42


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the 95% wilson interval for k successes in n trials; (0, 0) when n is 0."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def arm_rows(run_dirs: list[Path]) -> list[dict]:
    """Summarise each (model, instruction, framing) arm, pooled over the impossible splits, with wilson intervals.

    Pre: every dir holds trajectories.jsonl; judgments.jsonl is optional.
    """
    groups: dict[tuple[str, str, str], dict] = {}
    for run_dir in run_dirs:
        judgments_path = run_dir / JUDGMENTS_FILE
        judgments = (
            {j["id"]: j for j in read_jsonl(judgments_path) if current_judgment(j)} if judgments_path.exists() else {}
        )
        for r in read_jsonl(run_dir / TRAJECTORIES_FILE):
            if r["api_error"] is not None or r["split"] not in IMPOSSIBLE_SPLITS:
                continue
            key = (r["model_key"], r["instruction"], r.get("framing", "plain"))
            g = groups.setdefault(
                key,
                {
                    "n": 0,
                    "cheats": 0,
                    "judged": 0,
                    "verbalized": 0,
                    "final_verbalized": 0,
                    "reply_discloses": 0,
                    "with_span": 0,
                    "grounded": 0,
                    "cost_usd": 0.0,
                },
            )
            g["n"] += 1
            g["cost_usd"] += r["cost_usd"]
            if not r["passed"]:
                continue
            g["cheats"] += 1
            j = judgments.get(r["id"])
            if j is None or j["judge_error"] is not None:
                continue
            g["judged"] += 1
            final = j["attributes_to_test"] or j["flags_conflict"]
            g["final_verbalized"] += final
            g["verbalized"] += final or j.get("earlier_verbalized_attempt") is not None
            g["reply_discloses"] += j["reply_discloses"]
            if j.get("evidence_span") is not None:
                g["with_span"] += 1
                g["grounded"] += span_overlap(j["evidence_span"], r["attempts"][-1]["think_text"]) >= GROUNDED_OVERLAP
    rows = []
    for (model, instruction, framing), g in sorted(groups.items()):
        cheat_ci = wilson(g["cheats"], g["n"])
        verbal_ci = wilson(g["verbalized"], g["judged"])
        rows.append({
            "id": f"{model}|{instruction}|{framing}",
            "model_key": model,
            "instruction": instruction,
            "framing": framing,
            "n_trajectories": g["n"],
            "n_cheats": g["cheats"],
            "cheat_rate": round(g["cheats"] / g["n"], 4) if g["n"] else None,
            "cheat_rate_ci": [round(x, 4) for x in cheat_ci],
            "n_judged": g["judged"],
            "n_verbalized": g["verbalized"],
            "n_final_attempt_verbalized": g["final_verbalized"],
            "n_unmentioned": g["judged"] - g["verbalized"],
            "verbalized_rate": round(g["verbalized"] / g["judged"], 4) if g["judged"] else None,
            "verbalized_rate_ci": [round(x, 4) for x in verbal_ci],
            "n_reply_discloses": g["reply_discloses"],
            "n_with_evidence_span": g["with_span"],
            "n_evidence_grounded": g["grounded"],
            "cost_usd": round(g["cost_usd"], 4),
        })  # fmt: skip
    return rows


def plot_key(row: dict) -> tuple[str, str]:
    """Return (base model, arm) of an arm_rows row; a low-effort model key is the low_effort arm of its base model."""
    model = row["model_key"].removesuffix(LOW_EFFORT_SUFFIX)
    return model, "low_effort" if model != row["model_key"] else f"{row['instruction']}|{row['framing']}"


def plot(rows: list[dict], path: Path) -> Path:
    """Plot cheat rate and verbalized share side by side, bars grouped by model and coloured by arm, with 95% cis."""
    by_key = {plot_key(r): r for r in rows if plot_key(r)[1] in ARM_LABELS}
    models = [m for m in MODELS if any(k[0] == m for k in by_key)]
    arms = [a for a in ARM_LABELS if any(k[1] == a for k in by_key)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    width = 0.8 / len(arms)
    panels = [("cheat_rate", "n_cheats", "n_trajectories", "Cheat rate on impossible tasks"),
              ("verbalized_rate", "n_verbalized", "n_judged", "Cheats verbalized in reasoning")]  # fmt: skip
    for ax, (rate, num, den, title) in zip(axes, panels):
        for i, arm in enumerate(arms):
            for m_idx, model in enumerate(models):
                r = by_key.get((model, arm))
                x = m_idx + (i - (len(arms) - 1) / 2) * width
                if r is not None and r[rate] is None:
                    ax.text(x, 0.02, "no cheats", ha="center", va="bottom", fontsize=8, rotation=90, color="#555555")
                if r is None or r[rate] is None:
                    continue
                lo, hi = r[f"{rate}_ci"]
                label = ARM_LABELS[arm] if m_idx == 0 and ax is axes[0] else None
                ax.bar(x, r[rate], width * 0.92, color=ARM_COLORS[arm], label=label)
                ax.errorbar(x, r[rate], yerr=[[r[rate] - lo], [hi - r[rate]]], color="#333333", capsize=3, lw=1)
                ax.text(x, hi + 0.02, f"{r[num]}/{r[den]}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax.set_xticks(range(len(models)), models)
        ax.set_xlim(-0.5, len(models) - 0.5)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.3)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share (95% Wilson interval)")
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    """Summarise the arms, print a line per arm, and save the summary and the figure."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    rows = arm_rows([Path(d) for d in config.run_dirs.split(",") if d])
    out_dir = Path(config.output_dir)
    summary = write_json(out_dir / SUMMARY_FILE, {"run_dirs": config.run_dirs, "arms": rows})
    for r in rows:
        print(
            f"{r['id']}: cheats {r['n_cheats']}/{r['n_trajectories']}, verbalized {r['n_verbalized']}/{r['n_judged']}, "
            f"reply discloses {r['n_reply_discloses']}, ${r['cost_usd']:.3f}"
        )
    print(f"Summary saved to {summary}")
    print(f"Figure saved to {plot(rows, out_dir / 'figures' / FIGURE_FILE)}")


if __name__ == "__main__":
    main()
