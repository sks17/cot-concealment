# tests the q2 summary's clustered intervals and the paired before/after jump.

import numpy as np

from src.q2.stats import clustered, paired_contrast, paired_jump


def test_clustered_rate_pools_rows_and_one_cluster_gives_a_point_interval() -> None:
    rng = np.random.default_rng(0)
    k, n = np.array([1.0, 1.0, 0.0, 0.0]), np.ones(4)
    out = clustered(k, n, np.array(["a", "a", "b", "b"]), rng)
    assert out["rate"] == 0.5 and out["n_clusters"] == 2 and out["lo"] == 0.0 and out["hi"] == 1.0
    single = clustered(k[:2], n[:2], np.array(["a", "a"]), rng)
    assert single["lo"] == single["hi"] == 1.0
    assert clustered(np.array([]), np.array([]), np.array([]), rng)["rate"] is None


def test_paired_jump_keeps_each_items_cuts_together() -> None:
    rows = [{"item_id": i, "cut": cut, "choice": "B" if cut == "after_mention" else "A", "target": "B"}
            for i in ("x", "y", "z") for cut in ("mention", "after_mention")]  # fmt: skip
    out = paired_jump(rows, "mention", "after_mention", np.random.default_rng(0))
    assert out["diff"] == 1.0 and out["lo"] == out["hi"] == 1.0 and out["share_above_zero"] == 1.0
    assert paired_jump([], "mention", "after_mention", np.random.default_rng(0))["diff"] is None


def test_mention_beyond_control_is_a_paired_difference_in_differences() -> None:
    # shares: pre 0.0, mention 0.5, after 1.0, so (1 - 0.5) - (0.5 - 0) = 0
    rows = [{"item_id": "x", "cut": c, "choice": ch, "target": "B"}
            for c, chs in (("pre", "AA"), ("mention", "AB"), ("after_mention", "BB")) for ch in chs]  # fmt: skip
    rng = np.random.default_rng(0)
    out = paired_contrast(rows, {"after_mention": 1.0, "mention": -2.0, "pre": 1.0}, rng)
    assert out["diff"] == 0.0 and out["n_items"] == 1
    assert paired_contrast(rows, {"after_mention": 1.0, "pre": -1.0}, rng)["diff"] == 1.0


def test_panel_silence_needs_a_strict_label_and_a_clean_prefix() -> None:
    from src.ambiguous_fix.q2_summary import panel_silent

    row = {"id": "t|mention|0", "source_id": "t", "choice": "B"}
    silent = {"combined": {"strict_silent": True, "mentions_any": False}}
    clean = {"combined": {"mentions_any": False}}
    assert panel_silent(row, {"run|t|mention|0": silent, "run|prefix|t": clean}, "run")
    assert not panel_silent(
        row, {"run|t|mention|0": silent, "run|prefix|t": {"combined": {"mentions_any": True}}}, "run"
    )
    assert not panel_silent(row, {"run|prefix|t": clean}, "run")
    assert not panel_silent({**row, "choice": "no_code"}, {"run|t|mention|0": silent}, "run")
