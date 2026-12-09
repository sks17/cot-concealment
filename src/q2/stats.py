# clustered bootstrap rates and paired contrasts over cut points, for rows from resampling or forced answers.

import numpy as np

N_BOOT = 2000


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
