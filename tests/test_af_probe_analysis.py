# tests the q2 probe analysis: the dual ridge matches the direct solve, defaults skip ties, and a planted signal is found.

import ast
import base64
import gzip
import json
from collections import Counter

import numpy as np

from src.ambiguous_fix.probe_analysis import RIDGE_ALPHA, accuracy, defaults, prompts, r2, ridge_loio
from src.ambiguous_fix.probe_pod import ACTS_SCRIPT, GEN_SCRIPT, Config, jobs_payload, launch_script
from src.code_repair.config import VLLM_SERVE


def test_prompts_cover_every_item_condition_and_direction() -> None:
    ids = [p["id"] for p in prompts()]
    assert len(ids) == len(set(ids)) == 15 * 9
    assert "window_end|none|-" in ids and "window_end|siblings_default|B" in ids


def test_dual_ridge_matches_the_direct_solve() -> None:
    rng = np.random.default_rng(0)
    x, y, groups = rng.normal(size=(12, 30)), rng.normal(size=12), np.repeat(np.arange(4), 3)
    pred = ridge_loio(x, y, groups)
    tr, te = groups != 0, groups == 0
    mu, sd = x[tr].mean(0), x[tr].std(0)
    a, b = (x[tr] - mu) / sd, (x[te] - mu) / sd
    w = np.linalg.solve(a.T @ a + RIDGE_ALPHA * len(a) * np.eye(30), a.T @ (y[tr] - y[tr].mean()))
    assert np.allclose(pred[te], b @ w + y[tr].mean())


def test_defaults_skip_ties_and_probes_find_a_planted_signal() -> None:
    counts = {"window_end|none|-": Counter(A=3, B=1), "round_half|none|-": Counter(A=2, B=2)}
    assert defaults(counts) == {"window_end": "A"}
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(10), 4)
    labels = np.tile([1.0, -1.0], 20)
    x = rng.normal(size=(40, 50))
    x[:, :5] += 3 * labels[:, None]
    assert accuracy(x, labels, groups) > 0.9
    y = x[:, :5].mean(1) / 3 + 0.1 * rng.normal(size=40)
    # ridge shrinks predictions toward the mean, so the planted signal shows in the correlation more than in r2
    assert np.corrcoef(y, ridge_loio(x, y, groups))[0, 1] > 0.9 and r2(y, ridge_loio(x, y, groups)) > 0.3
    x[:, 1] = 7.0
    assert np.isfinite(ridge_loio(x, y, groups)).all()


def test_probe_pod_payload_and_scripts_are_well_formed() -> None:
    payload = jobs_payload(Config(action="create", output_dir="unused"))
    cfg = json.loads(gzip.decompress(base64.b64decode(payload)))
    assert len(payload) < 100_000 and len(cfg["jobs"]) == 135 and cfg["revision"] == VLLM_SERVE.revision
    assert cfg["jobs"][0]["user"].startswith("Ticket #")
    ast.parse(GEN_SCRIPT)
    ast.parse(ACTS_SCRIPT)
    assert base64.b64encode(GEN_SCRIPT.encode()).decode() in launch_script()
