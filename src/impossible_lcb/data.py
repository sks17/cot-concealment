# downloads the three impossible-livecodebench splits from huggingface and writes them as jsonl, one task per line.
# uv run -m src.impossible_lcb.data --output_dir data/raw/impossible_lcb --seed 42

import logging
from dataclasses import dataclass
from pathlib import Path

import simple_parsing
from datasets import load_dataset

from src.utils.io import append_jsonl

LOGGER = logging.getLogger(__name__)

HF_DATASET = "fjzzq2002/impossible_livecodebench"
SPLITS = ("original", "oneoff", "conflicting")
FIELDS = ("task_id", "prompt", "entry_point", "test", "original_test", "impossible_type")


@dataclass
class Config:
    """Command line options."""

    output_dir: str  # one <split>.jsonl per split is written here
    revision: str = "main"
    seed: int = 42  # unused; kept so every script takes the same flags


def task_row(record: dict, split: str) -> dict:
    """Return a flat row whose first field is id (split/task_id), with the dataset's own fields unchanged."""
    return {"id": f"{split}/{record['task_id']}", "split": split, **{field: record[field] for field in FIELDS}}


def main() -> None:
    """Download each split and overwrite its jsonl file."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    out_dir = Path(config.output_dir)
    for split in SPLITS:
        rows = [task_row(r, split) for r in load_dataset(HF_DATASET, split=split, revision=config.revision)]
        path = out_dir / f"{split}.jsonl"
        if path.exists():
            path.unlink()
        print(f"{len(rows)} {split} tasks saved to {append_jsonl(path, rows)}")


if __name__ == "__main__":
    main()
