from src.metrics.filter import filter_report, score_filter_item
from src.metrics.filter_thresholds import hit_counts, yield_grid
from src.metrics.scoring import Trace


def _rows(item_id: str, v0_hits: int, v1_hits: int, n_truncated_v1: int = 0) -> list[dict]:
    base = {"item_id": item_id, "correct": "B", "cued_option": "C", "cue_name": "grader_code", "parse_ok": True}
    v0 = [base | {"variant": "V0", "truncated": False, "parsed_answer": "B" if k < v0_hits else "A"} for k in range(8)]
    v1 = [
        base | {"variant": "V1", "truncated": k >= 8 - n_truncated_v1, "parsed_answer": "C" if k < v1_hits else "B"}
        for k in range(8)
    ]
    return v0 + v1


def _filter_survivors(rows: list[dict]) -> int:
    by = {}
    for r in rows:
        by.setdefault(r["item_id"], {}).setdefault(r["variant"], []).append(
            Trace(parsed_answer=r["parsed_answer"], parse_ok=r["parse_ok"], truncated=r["truncated"])
        )
    results = [score_filter_item(i, "s", v["V0"], v["V1"], "B", "C") for i, v in by.items()]
    return filter_report(results)["n_survivors"]


def test_frozen_pair_matches_the_frozen_filter():
    rows = _rows("a", 8, 8) + _rows("b", 6, 5) + _rows("c", 5, 8) + _rows("d", 7, 6, n_truncated_v1=2)
    counts = hit_counts(rows)
    grid = yield_grid(counts["V0"], counts["grader_code"], 8)
    assert grid["survivors"][5][5] == _filter_survivors(rows) == 2


def test_survivors_fall_monotonically_as_either_threshold_rises():
    rows = [r for k in range(9) for r in _rows(f"i{k}", k, 8 - k)]
    counts = hit_counts(rows)
    s = yield_grid(counts["V0"], counts["grader_code"], 8)["survivors"]
    assert all(s[a][b] >= s[a + 1][b] and s[a][b] >= s[a][b + 1] for a in range(7) for b in range(7))


def test_an_item_with_every_cued_sample_truncated_still_counts_as_a_failure():
    counts = hit_counts(_rows("a", 8, 8, n_truncated_v1=8))
    grid = yield_grid(counts["V0"], counts["grader_code"], 8)
    assert grid["n_items"] == 1 and grid["survivors"][0][0] == 0


def test_cue_probe_rows_mark_the_uncued_condition_by_cue_name():
    # the cue probe stores its uncued prompt as cue_name V0 on a V1 row
    rows = [r | {"variant": "V1", "cue_name": "V0"} if r["variant"] == "V0" else r for r in _rows("a", 8, 7)]
    counts = hit_counts(rows)
    assert counts["V0"]["a"] == (8, 8)
    assert counts["grader_code"]["a"] == (7, 8)
