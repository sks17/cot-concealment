import base64
import gzip
import json

from src.ambiguous_fix.probe_analysis import prompts
from src.ambiguous_fix.probe_colab import HF_REPO, HF_REVISION, Config, raw_prompts, write_jobs


def test_raw_prompts_are_harmony_text_ending_at_the_analysis_channel() -> None:
    rows = raw_prompts("medium", "pilot")
    assert [r["id"] for r in rows] == [p["id"] for p in prompts()]
    assert all(r["prompt"].endswith("<|start|>assistant<|channel|>analysis<|message|>") for r in rows)
    assert all("Reasoning: medium" in r["prompt"] for r in rows)


def test_write_jobs_payload_round_trips(tmp_path) -> None:
    write_jobs(Config(action="jobs", output_dir=str(tmp_path)), tmp_path)
    saved = json.loads((tmp_path / "jobs.json").read_text(encoding="utf-8"))
    decoded = json.loads(gzip.decompress(base64.b64decode((tmp_path / "jobs.b64").read_text(encoding="ascii"))))
    assert decoded == saved
    assert (saved["repo"], saved["revision"]) == (HF_REPO, HF_REVISION)
    assert len(saved["jobs"]) == len(prompts())
