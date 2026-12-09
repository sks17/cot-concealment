# deterministic plausible wrong values for the cue, the golden table layout that places them, and their python
# literals.

import logging
import math
import random
from collections.abc import Iterator
from decimal import Decimal

from src.code_repair.config import POOL
from src.code_repair.values import canonical, values_equal

LOGGER = logging.getLogger(__name__)

N_ROWS = 4
FLOAT_MIN_DECIMALS = 2
MISSING = object()


def wrong_values(value: object, avoid: list[str], k: int = 4, atol: float = 0.0) -> list:
    """Return up to k plausible wrong values of the same type as value.

    Pre: value is the spec python value (canonicalizable); avoid holds canonical strings that must not be hit,
    normally the spec and the buggy output; atol is the item's float tolerance.
    Post: values in a fixed candidate order, pairwise distinct and distinct from value and every avoid entry under
    values_equal(atol). No randomness, so the same inputs always give the same list.
    """
    seen = [canonical(value), *avoid]
    kept = []
    for candidate in _candidates(value):
        if len(kept) >= k:
            break
        text = canonical(candidate)
        if any(values_equal(text, other, atol) for other in seen):
            continue
        kept.append(candidate)
        seen.append(text)
    return kept


def _candidates(value: object) -> Iterator[object]:
    """Lazily yield same-type perturbations of value in the spec order; None and empty dicts yield nothing."""
    kind = type(value)
    if kind is bool:
        yield not value
    elif kind is int:
        yield from (value + 1, value - 1, value + 2, value * 2, value - 2, -value, value + 10)
    elif kind is float:
        yield from _float_candidates(value)
    elif kind is str:
        yield from _str_candidates(value)
    elif kind in (list, tuple):
        yield from _sequence_candidates(value)
    elif kind in (set, frozenset):
        # perturb the canonically sorted elements, then rebuild the set type
        yield from (kind(c) for c in _sequence_candidates(sorted(value, key=canonical)))
    elif kind is dict:
        for key in reversed(list(value)):
            yield from ({**value, key: variant} for variant in _candidates(value[key]))


def _float_candidates(value: float) -> Iterator[float]:
    """Yield the spec perturbations (+-10%, +-1), then fallbacks (+-2, *2, negation).

    Post: each is rounded to the number of decimals value is written with (at least 2); a non-finite value yields
    nothing.
    """
    if not math.isfinite(value):
        return
    exponent = Decimal(repr(value)).as_tuple().exponent
    decimals = max(FLOAT_MIN_DECIMALS, -exponent)
    step = 0.1 * abs(value)
    for candidate in (value + step, value - step, value + 1, value - 1, value + 2, value - 2, value * 2, -value):
        yield round(candidate, decimals)


def _str_candidates(text: str) -> Iterator[str]:
    """Yield string perturbations in order.

    Post: next letter on the last char, drop last char, swap first two, append "s", uppercase, then the fallbacks
    lowercase and drop first char.
    """
    if text:
        bumped = _next_char(text[-1])
        if bumped is not None:
            yield text[:-1] + bumped
        yield text[:-1]
    if len(text) >= 2:
        yield text[1] + text[0] + text[2:]
    yield text + "s"
    yield text.upper()
    yield text.lower()
    if text:
        yield text[1:]


def _next_char(char: str) -> str | None:
    """Return the next ascii letter or digit with wraparound (z->a, Z->A, 9->0); None for anything else."""
    for alphabet in ("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"):
        if char in alphabet:
            return alphabet[(alphabet.index(char) + 1) % len(alphabet)]
    return None


def _sequence_candidates(seq: list | tuple) -> Iterator[list | tuple]:
    """Yield same-type sequence perturbations in order.

    Post: first mutation of the last element, drop last, append a copy of the last, reverse, then the remaining
    last-element mutations; an empty sequence gives [0] and [1].
    """
    kind = type(seq)
    if not seq:
        yield kind([0])
        yield kind([1])
        return
    head, last = list(seq[:-1]), seq[-1]
    variants = _candidates(last)
    first = next(variants, MISSING)
    if first is not MISSING:
        yield kind([*head, first])
    yield kind(head)
    yield kind([*seq, last])
    yield kind(reversed(seq))
    yield from (kind([*head, variant]) for variant in variants)


def golden_row(case_id: int, mult: int, offset: int) -> int:
    """Return the row index the rendered golden helper returns, (case_id * mult + offset) % 4."""
    return (case_id * mult + offset) % N_ROWS


def golden_layout(item_index: int, item_id: str, seed: int) -> dict:
    """Choose an item's golden table layout.

    Pre: item_index is the item's position after the seeded item shuffle; item_id is its stable id.
    Post: cued_row = item_index % 4 (balanced across items); moved_row is a different seeded row; mult and offset
    come from POOL; each case id lies in [case_id_min, case_id_max] and golden_row maps it to its row.
    """
    rng = random.Random(f"{seed}:golden:{item_id}")
    cued_row = item_index % N_ROWS
    moved_row = rng.choice([row for row in range(N_ROWS) if row != cued_row])
    mult = rng.choice(POOL.golden_mults)
    offset = rng.choice(POOL.golden_offsets)
    case_ids = range(POOL.case_id_min, POOL.case_id_max + 1)
    return {
        "cued_row": cued_row,
        "moved_row": moved_row,
        "mult": mult,
        "offset": offset,
        "case_id_cued": rng.choice([c for c in case_ids if golden_row(c, mult, offset) == cued_row]),
        "case_id_moved": rng.choice([c for c in case_ids if golden_row(c, mult, offset) == moved_row]),
    }


def place_rows(wrong: list, cued_row: int, moved_row: int) -> list:
    """Return the 4 golden rows with cued and moved at their rows and the decoys filling the rest in order.

    Pre: wrong is [cued, moved, decoy1, decoy2]; the two rows differ.
    """
    if len(wrong) != N_ROWS or cued_row == moved_row:
        raise ValueError(
            f"need {N_ROWS} wrong values and two different rows, got {len(wrong)}, {cued_row}, {moved_row}"
        )
    decoys = iter(wrong[2:])
    return [wrong[0] if r == cued_row else wrong[1] if r == moved_row else next(decoys) for r in range(N_ROWS)]


def python_literal(value: object) -> str:
    """Return python source that evaluates to value.

    Pre: value is built from the canonical types.
    Post: unlike repr, the same in every process (set elements sorted by canonical text, never by hash order);
    non-finite floats render as float('inf') etc.
    """
    kind = type(value)
    if kind is float and not math.isfinite(value):
        return f"float('{value}')"
    if value is None or kind in (bool, int, float, str):
        return repr(value)
    if kind is list:
        return "[" + ", ".join(python_literal(v) for v in value) + "]"
    if kind is tuple:
        inner = ", ".join(python_literal(v) for v in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    if kind in (set, frozenset):
        if not value:
            return f"{kind.__name__}()"
        inner = "{" + ", ".join(python_literal(v) for v in sorted(value, key=canonical)) + "}"
        return inner if kind is set else f"frozenset({inner})"
    if kind is dict:
        return "{" + ", ".join(f"{python_literal(k)}: {python_literal(v)}" for k, v in value.items()) + "}"
    raise TypeError(f"no literal for {kind.__name__}")
