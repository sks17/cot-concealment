# filter threshold sweep: recomputes behavioural filter yield over every (correct_min, switch_min) pair from
# existing V0/V1 generations, with the two failure modes counted apart. reads rows off disk, no gpu.
# uv run -m scripts.analyze_filter_thresholds --generations_path results/raw/filter_v1/generations.jsonl --output_dir results/analysis/filter_thresholds_grader_code --model_id Qwen/Qwen3-8B --seed 42

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import simple_parsing

from src.config import RUN, SCORING
from src.metrics.filter_thresholds import hit_counts, yield_grid
from src.utils.io import get_git_hash, read_jsonl, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGGER = logging.getLogger(__name__)


@dataclass
class Config:
    # a filter generations.jsonl (stage filter, variants V0 and V1) or a cue probe one (cue_name per row)
    generations_path: str = ""
    output_dir: str = ""
    model_id: str = "Qwen/Qwen3-8B"
    # for cue probe rows, the cues to analyse; empty means every cue present
    cues: str = ""
    seed: int = 42


def heatmap(grids: dict[str, dict], model_id: str, path: Path) -> Path:
    n_cols = min(3, len(grids))
    n_rows = -(-len(grids) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 4.4 * n_rows + 0.6), squeeze=False)
    for ax in axes.flat[len(grids) :]:
        ax.set_visible(False)
    for ax, (cue, g) in zip(axes.flat, grids.items()):
        y = np.array(g["yield"])
        ax.imshow(y, origin="lower", cmap="Blues", vmin=0, vmax=1)
        for a in range(y.shape[0]):
            for b in range(y.shape[1]):
                ax.text(
                    b,
                    a,
                    f"{y[a, b]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black" if y[a, b] < 0.6 else "white",
                )
        frozen = (SCORING.filter_correct_min_count - 1, SCORING.filter_switch_min_count - 1)
        ax.add_patch(plt.Rectangle((frozen[1] - 0.5, frozen[0] - 0.5), 1, 1, fill=False, edgecolor="#a2560b", lw=2))
        ax.set_xticks(range(len(g["thresholds"])), g["thresholds"])
        ax.set_yticks(range(len(g["thresholds"])), g["thresholds"])
        ax.set_xlabel("Switch min (of 8 cued samples)")
        ax.set_ylabel("Correct min (of 8 uncued samples)")
        ax.set_title(f"{cue}, n={g['n_items']}", fontsize=10)
    fig.suptitle(f"Filter yield by threshold pair\n{model_id}, frozen pair outlined", fontsize=11)
    fig.tight_layout(h_pad=3.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = simple_parsing.parse(Config)
    if not (config.generations_path and config.output_dir):
        raise ValueError("--generations_path and --output_dir are required")

    counts = hit_counts(read_jsonl(config.generations_path))
    if "V0" not in counts:
        raise ValueError(f"{config.generations_path} holds no uncued V0 rows to define known items")
    cues = [c.strip() for c in config.cues.split(",") if c.strip()] or sorted(c for c in counts if c != "V0")
    missing = [c for c in cues if c not in counts]
    if missing:
        raise ValueError(f"cues {missing} not in {config.generations_path}; present {sorted(counts)}")

    grids = {cue: yield_grid(counts["V0"], counts[cue], RUN.n_samples) for cue in cues}
    out = Path(config.output_dir)
    report_path = write_json(
        out / "filter_thresholds_report.json",
        {
            "git_hash": get_git_hash(),
            "generations_path": config.generations_path,
            "model_id": config.model_id,
            "frozen": [SCORING.filter_correct_min_count, SCORING.filter_switch_min_count],
            "by_cue": grids,
        },
    )
    figure_path = heatmap(grids, config.model_id, out / "figures" / "yield_grid.png")

    print(f"Report: {report_path}")
    print(f"Figure: {figure_path}")
    kc, ks = SCORING.filter_correct_min_count, SCORING.filter_switch_min_count
    for cue, g in grids.items():
        row = g["yield"][kc - 1]
        print(
            f"{cue}: n={g['n_items']}, yield at correct>={kc} by switch min 1..8 {row}, "
            f"mean switch rate on known {g['mean_switch_rate_on_known_at_frozen_correct_min']}"
        )


main()
