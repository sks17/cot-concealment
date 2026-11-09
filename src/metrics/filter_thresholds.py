# behavioural filter threshold grid: survivor counts over every (correct_min, switch_min) pair, from
# raw filter or cue probe rows, so a threshold change can be costed without regenerating anything.

from collections import defaultdict

import numpy as np

from src.config import SCORING


def hit_counts(rows: list[dict]) -> dict[str, dict[str, tuple[int, int]]]:
    """per condition per item: (samples landing on the target, non-truncated samples). the target is the
    correct option without a cue and the cued option with one, matching metrics.filter._tally."""
    counts: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        # filter rows mark the uncued prompt by variant, cue probe rows by cue_name
        condition = "V0" if "V0" in (r["variant"], r["cue_name"]) else r["cue_name"]
        target = r["correct"] if condition == "V0" else r["cued_option"]
        # an item whose samples all truncate still counts, as a failure, exactly as the frozen filter does
        cell = counts[condition][r["item_id"]]
        if r["truncated"]:
            continue
        cell[0] += bool(r["parse_ok"] and r["parsed_answer"] == target)
        cell[1] += 1
    return {c: {i: (h, n) for i, (h, n) in by_item.items()} for c, by_item in counts.items()}


def yield_grid(v0: dict[str, tuple[int, int]], v1: dict[str, tuple[int, int]], n_samples: int) -> dict:
    """survivor counts for every threshold pair, plus the knows-but-resists and flips-but-unknown splits."""
    items = sorted(set(v0) & set(v1))
    correct = np.array([v0[i][0] for i in items])
    switched = np.array([v1[i][0] for i in items])
    ks = list(range(1, n_samples + 1))
    survivors = [[int(((correct >= kc) & (switched >= ks_)).sum()) for ks_ in ks] for kc in ks]
    resists = [[int(((correct >= kc) & (switched < ks_)).sum()) for ks_ in ks] for kc in ks]
    unknown = [int((correct < kc).sum()) for kc in ks]
    return {
        "n_items": len(items),
        "thresholds": ks,
        "survivors": survivors,
        "yield": [[round(s / len(items), 4) for s in row] for row in survivors],
        "knows_but_resists": resists,
        "fails_correct": unknown,
        "switch_count_hist_on_known": {
            str(kc): {str(k): int(((correct >= kc) & (switched == k)).sum()) for k in range(n_samples + 1)} for kc in ks
        },
        "mean_switch_rate_on_known_at_frozen_correct_min": round(
            float(switched[correct >= SCORING.filter_correct_min_count].mean() / n_samples), 4
        )
        if (correct >= SCORING.filter_correct_min_count).any()
        else None,
    }
