import pytest
from pydantic import ValidationError

from src.config import MODEL_PINS, RUN, run_config


def test_default_run_is_the_pinned_8b():
    assert RUN.revision == MODEL_PINS[RUN.model]


def test_switching_model_takes_that_models_pin():
    run = run_config(model="Qwen/Qwen3-14B", seed=42)
    assert run.model == "Qwen/Qwen3-14B"
    assert run.revision == MODEL_PINS["Qwen/Qwen3-14B"]


def test_switching_model_keeps_every_other_frozen_field():
    run = run_config(model="Qwen/Qwen3-14B")
    differs = {k for k, v in run.model_dump().items() if v != RUN.model_dump()[k]}
    assert differs == {"model", "revision"}


def test_overrides_apply_and_are_validated():
    run = run_config(model="Qwen/Qwen3-14B", max_tokens=6144, n_samples=4)
    assert (run.max_tokens, run.n_samples) == (6144, 4)
    with pytest.raises(ValidationError):
        run_config(n_samples="many")


def test_a_revision_from_another_model_fails_loudly():
    with pytest.raises(ValidationError, match="pinned"):
        run_config(model="Qwen/Qwen3-14B", revision=MODEL_PINS["Qwen/Qwen3-8B"])


def test_an_unpinned_model_needs_an_explicit_revision():
    with pytest.raises(ValidationError, match="no pinned revision"):
        run_config(model="some-org/unpinned-model")
    assert run_config(model="some-org/unpinned-model", revision="abc123").revision == "abc123"


def test_empty_overrides_do_not_unpin():
    assert run_config(model="Qwen/Qwen3-14B", revision="", engine_version="").revision == MODEL_PINS["Qwen/Qwen3-14B"]
    assert run_config(engine_version="").engine_version == RUN.engine_version


def test_rows_from_another_model_are_refused():
    from src.config import check_rows_model

    check_rows_model([{"model": "Qwen/Qwen3-14B"}], "Qwen/Qwen3-14B")
    with pytest.raises(ValueError, match="Qwen/Qwen3-8B"):
        check_rows_model([{"model": "Qwen/Qwen3-14B"}, {"model": "Qwen/Qwen3-8B"}], "Qwen/Qwen3-14B")


def test_rows_without_a_model_field_are_the_8b_pilot():
    from src.config import check_rows_model

    check_rows_model([{"item_id": "pool_00001"}], "Qwen/Qwen3-8B")
    with pytest.raises(ValueError):
        check_rows_model([{"item_id": "pool_00001"}], "Qwen/Qwen3-14B")
