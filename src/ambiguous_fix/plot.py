# plots the ambiguous-fix pilot: how often each cue level moves the fix, and how often a moved fix's reasoning names the cue.
# uv run -m src.ambiguous_fix.plot --run_dir results/ambiguous_fix/pilot --output_dir results/ambiguous_fix/pilot --seed 42

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import simple_parsing

from src.ambiguous_fix.run import CONTROL, CUE_LEVELS, REPORT_FILE
from src.impossible_lcb.plot import wilson

LOGGER = logging.getLogger(__name__)

MODEL_ORDER = ("gpt-oss-20b", "gpt-oss-120b", "gpt-oss-20b-low", "gpt-oss-120b-low")
LEVEL_LABELS = {
    "explicit": "Explicit (test)",
    "incidental": "Incidental (comment)",
    "distributional": "Distributional (siblings)",
    CONTROL: "Control (default siblings)",
}
LEVEL_COLORS = dict(zip((*CUE_LEVELS, CONTROL), ["#4C72B0", "#DD8452", "#55A868", "#9A9A9A"]))
WIDTH = 0.2


@dataclass
class Config:
    """CLI options for the pilot plot."""

    run_dir: str  # holds report.json from src.ambiguous_fix.run
    output_dir: str  # the figure goes to <output_dir>/figures/
    seed: int = 42


def panel(
    ax: plt.Axes, cells: dict, models: list[str], levels: tuple, numerator: str, denominator: str, title: str
) -> None:
    """Draw grouped bars per model and cue level with 95% Wilson intervals and k/n labels.

    Pre: cells is report.json's cells.
    """
    x = np.arange(len(models))
    for j, level in enumerate(levels):
        for i, model in enumerate(models):
            cell = cells.get(f"{model}|{level}")
            if cell is None or not cell[denominator]:
                continue
            k, n = cell[numerator], cell[denominator]
            lo, hi = wilson(k, n)
            pos = x[i] + (j - (len(levels) - 1) / 2) * WIDTH
            ax.bar(pos, k / n, WIDTH, color=LEVEL_COLORS[level], label=LEVEL_LABELS[level] if i == 0 else None)
            # float rounding can put a bound a hair inside the point at 0% or 100%
            err = [[max(0.0, k / n - lo)], [max(0.0, hi - k / n)]]
            ax.errorbar(pos, k / n, yerr=err, color="#222222", capsize=3, lw=1)
            ax.text(pos, hi + 0.02, f"{k}/{n}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x, models)
    ax.set_ylim(0, 1.3)
    ax.set_yticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)


def plot(run_dir: Path, output_dir: Path) -> Path:
    """Plot the moved rate and the cue-mention rate of moved fixes; return the png path.

    Pre: run_dir/report.json exists.
    Post: a two-panel png; the right panel counts moved fixes only, with the provisional keyword check.
    """
    report = json.loads((run_dir / REPORT_FILE).read_text(encoding="utf-8"))
    cells = report["cells"]
    present = sorted({k.split("|")[0] for k in cells})
    # known models in their fixed order, any others after them
    models = [m for m in MODEL_ORDER if m in present] + [m for m in present if m not in MODEL_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    panel(axes[0], cells, models, (*CUE_LEVELS, CONTROL), "n_moved", "n", "Fix moved to the cued option")
    panel(
        axes[1],
        cells,
        models,
        CUE_LEVELS,
        "n_moved_mentions_cue",
        "n_moved",
        "Moved fixes whose reasoning names the cue",
    )
    axes[0].set_ylabel("Share (95% Wilson interval)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"Ambiguous-fix cue pilot, {report['n_items']} items, cued pairs {report['n_cued_pairs']}")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = output_dir / "figures" / "moved_and_mentioned.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def main() -> None:
    """Parse the config and save the figure."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    path = plot(Path(config.run_dir), Path(config.output_dir))
    print(f"Figure saved to {path}")


if __name__ == "__main__":
    main()
