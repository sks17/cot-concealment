# reproduction check: deep-compares a regenerated report against the committed one, ignoring provenance
# fields, and writes every numeric or structural mismatch to a json file.
# uv run -m scripts.compare_reports --expected_path results/analysis/cells_v1/cells_report.json --actual_path results/analysis/repro_261109/cells_v1/cells_report.json --output_dir results/analysis/repro_261109/diffs --seed 42

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import simple_parsing

from src.utils.io import write_json

LOGGER = logging.getLogger(__name__)

# provenance, not results: they legitimately differ between the original run and a reproduction.
IGNORED_KEYS = {
    "git_hash",
    "run_id",
    "is_interim",
    "resumed_from",
    "n_generations_new",
    "n_generations_prior",
    "judge_dir",
    "tracking_results_path",
    "variants_path",
}


@dataclass
class Config:
    expected_path: str = ""
    actual_path: str = ""
    output_dir: str = ""
    abs_tol: float = 1e-4
    seed: int = 42


def diff(expected, actual, abs_tol: float, path: str = "") -> list[dict]:
    """every leaf where the two trees disagree. floats compare within abs_tol, since reports round to 4 dp."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        for key in sorted(set(expected) | set(actual)):
            if key in IGNORED_KEYS:
                continue
            child = f"{path}.{key}" if path else key
            if key not in actual:
                out.append({"path": child, "kind": "missing_in_actual", "expected": expected[key]})
            elif key not in expected:
                out.append({"path": child, "kind": "missing_in_expected", "actual": actual[key]})
            else:
                out += diff(expected[key], actual[key], abs_tol, child)
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [{"path": path, "kind": "length", "expected": len(expected), "actual": len(actual)}]
        return [d for i, (e, a) in enumerate(zip(expected, actual)) for d in diff(e, a, abs_tol, f"{path}[{i}]")]
    is_num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if is_num(expected) and is_num(actual):
        if math.isclose(expected, actual, abs_tol=abs_tol):
            return []
        return [{"path": path, "kind": "value", "expected": expected, "actual": actual}]
    return [] if expected == actual else [{"path": path, "kind": "value", "expected": expected, "actual": actual}]


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = simple_parsing.parse(Config)
    if not (config.expected_path and config.actual_path and config.output_dir):
        raise ValueError("--expected_path, --actual_path and --output_dir are required")

    expected = json.loads(Path(config.expected_path).read_text())
    actual = json.loads(Path(config.actual_path).read_text())
    mismatches = diff(expected, actual, config.abs_tol)

    name = Path(config.expected_path).parent.name + "__" + Path(config.expected_path).stem
    path = write_json(
        Path(config.output_dir) / f"{name}.json",
        {
            "expected_path": config.expected_path,
            "actual_path": config.actual_path,
            "abs_tol": config.abs_tol,
            "n_mismatches": len(mismatches),
            "reproduces": not mismatches,
            "mismatches": mismatches,
        },
    )
    print(f"{name}: {'reproduces' if not mismatches else f'{len(mismatches)} mismatches'} -> {path}")


main()
