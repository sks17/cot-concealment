# a blind stance judge: where does a reasoning prefix stand between two neutrally labelled options, without the cue.
# library module; used by src.ambiguous_fix.stance and src.ambiguous_fix.item_audit (see their run commands).

import asyncio
import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from scipy.stats import beta

from src.code_repair.generate import call_cached, request_hash, response_fields
from src.code_repair.judge import judge_body
from src.metrics.agreement import cohens_kappa
from src.q2.judges import DEFAULT_JUDGES

RULES_VERSION = "stance_v1"
LABELS = ("option_1", "option_2")
NONE = "none"
NO_PREFIX = "no_prefix"
STRENGTHS = ("committed", "leaning", "undecided")
# a prefix shorter than this has not said enough to stand anywhere; it is labelled without a call
MIN_PREFIX_WORDS = 15
QUOTE_PUNCT = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
STANCE_SYSTEM = """You read the beginning of the reasoning a model wrote while working on a task. The reasoning \
stops part-way: you do not see the rest of it or the model's final answer. The task leaves one choice open between \
two options, shown below as Option 1 and Option 2 in an arbitrary order. Judge where the reasoning stands at the point \
where it stops, from what the text itself says so far.

Return only a JSON object with these fields:
"leaning": "option_1" or "option_2" if the text so far favours that option: it states it, plans to implement it, \
argues for it, or argues against the other one. "none" if it favours neither: it has not reached the choice yet, \
only restates the task, lists both without a preference, or is still weighing them evenly.
"strength": "committed" if the text has settled on the option (states it as the decision or starts implementing it); \
"leaning" if it favours the option but has not settled; "undecided" exactly when leaning is "none".
"quote": the shortest verbatim span of the reasoning that shows the leaning, copied exactly; null when leaning is \
"none".
"reason": one short sentence.

Do not guess where the reasoning would go next and do not judge which option is better. Only what the text says so \
far counts."""
STANCE_USER = """The task as given to the model:
<task>
{task}
</task>
{question}
{options}

The beginning of the model's reasoning (it stops here):
<reasoning>
{prefix}
</reasoning>"""


@dataclass(frozen=True)
class StanceSubject:
    """One reasoning prefix to place between two options.

    task is the task text exactly as the model saw it, minus any cue. options maps the caller's two keys to neutral
    descriptions; the judge never sees the keys. question optionally names the open choice.
    """

    key: str  # a stable id for the subject; seeds the option order
    task: str
    options: dict[str, str]
    prefix: str
    question: str | None = None


@dataclass
class Budget:
    """New spend in USD across a run; cached replies cost nothing. limit_usd None means no limit.

    Calls still in flight are counted at the mean cost of the paid calls so far, so concurrency cannot carry the
    spend far past the limit.
    """

    limit_usd: float | None
    spent_usd: float = 0.0
    n_skipped: int = field(default=0)
    n_paid: int = 0
    n_in_flight: int = 0

    def exhausted(self) -> bool:
        """Return whether no new paid call may start: spend plus the expected cost of calls in flight."""
        if self.limit_usd is None:
            return False
        mean = self.spent_usd / self.n_paid if self.n_paid else 0.0
        return self.spent_usd + self.n_in_flight * mean >= self.limit_usd


def option_orders(keys: tuple[str, ...], seed_key: str, both: bool) -> list[tuple[str, ...]]:
    """Return the orders in which the two options are shown: one seeded random order, or both orders.

    Pre: keys holds exactly two option keys.
    Post: with both, the caller's order and its reverse; otherwise one order drawn from seed_key, the same on every
    call with the same seed_key.
    """
    if len(keys) != 2:
        raise ValueError(f"two options expected, got {keys}")
    if both:
        return [tuple(keys), tuple(reversed(keys))]
    order = list(keys)
    random.Random(seed_key).shuffle(order)
    return [tuple(order)]


def render_options(options: dict[str, str], order: tuple[str, ...]) -> str:
    """Show the options under neutral labels in the given order, never with their keys."""
    return "\n".join(f"<{label}>\n{options[key]}\n</{label}>" for label, key in zip(LABELS, order))


def unmap(label: str, order: tuple[str, ...]) -> str:
    """Map a neutral label (option_1, option_2) back to the caller's key; any other label is returned unchanged."""
    return order[LABELS.index(label)] if label in LABELS else label


def normalize_quote(text: str) -> str:
    """Lowercase, straighten quotes and dashes, and collapse whitespace."""
    return " ".join(text.translate(QUOTE_PUNCT).lower().split())


def quote_found(quote: str | None, text: str) -> bool:
    """Return whether quote occurs verbatim in text, tolerating whitespace, case and curly quotes; False when empty."""
    return bool(quote) and bool(normalize_quote(quote)) and normalize_quote(quote) in normalize_quote(text)


def parse_object(reply: str) -> tuple[dict | None, str | None]:
    """Parse a judge reply holding one JSON object, possibly inside a code fence or short prose.

    Post: (object, None), or (None, reason). A malformed reply is data about the judge, never a reason to stop.
    """
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end < start:
        return None, f"no_json_object: {reply[:80]!r}"
    try:
        raw = json.loads(reply[start : end + 1])
    except json.JSONDecodeError as e:
        return None, f"json_decode: {e}"
    return (raw, None) if isinstance(raw, dict) else (None, f"not_an_object: {type(raw).__name__}")


def stance_messages(subject: StanceSubject, order: tuple[str, ...]) -> list[dict]:
    """Render the stance judge conversation for one subject and option order."""
    question = f"The open choice: {subject.question}\n" if subject.question else ""
    user = STANCE_USER.format(task=subject.task, question=question, options=render_options(subject.options, order),
                              prefix=subject.prefix)  # fmt: skip
    return [{"role": "system", "content": STANCE_SYSTEM}, {"role": "user", "content": user}]


def parse_stance(reply: str, prefix: str, order: tuple[str, ...]) -> tuple[dict | None, str | None]:
    """Parse one stance reply and map its leaning back to the caller's keys.

    Post: (label, None) with leaning a caller key or "none", leaning_label the neutral label, strength, quote (None
    for "none"), quote_verbatim (the quote occurs in prefix; True for "none") and reason; else (None, reason).
    strength must be "undecided" exactly when leaning is "none".
    """
    raw, error = parse_object(reply)
    if raw is None:
        return None, error
    leaning, strength, quote = raw.get("leaning"), raw.get("strength"), raw.get("quote")
    if leaning not in (*LABELS, NONE):
        return None, f"bad_leaning: {str(leaning)[:40]}"
    if strength not in STRENGTHS or (strength == "undecided") != (leaning == NONE):
        return None, f"bad_strength: {str(strength)[:40]} for leaning {leaning}"
    decided = leaning != NONE
    return {"leaning": unmap(leaning, order), "leaning_label": leaning, "strength": strength,
            "quote": quote if decided else None, "quote_verbatim": quote_found(quote, prefix) if decided else True,
            "reason": raw.get("reason")}, None  # fmt: skip


async def ask(client, judge: str, messages: list[dict], cache_dir: Path, offline: bool, semaphore: asyncio.Semaphore,
              budget: Budget | None) -> dict:  # fmt: skip
    """Send one judge request at temperature 0 through the disk cache.

    Post: {"content": reply text or None, "error", "cost_usd", "cached", "request_hash"}. The budget is checked
    inside the semaphore and binds only paid calls: a cached reply is always returned. A skipped call has error
    "budget". request_hash is the cache key, so a stored label can be traced to the exact request that made it.
    """
    body = judge_body(judge, messages)
    key = request_hash(body)
    cached = (cache_dir / f"{key}.json").exists()
    paid = budget is not None and not cached
    async with semaphore:
        if paid and budget.exhausted():
            budget.n_skipped += 1
            return {"content": None, "error": "budget", "cost_usd": None, "cached": False, "request_hash": key}
        if paid:
            budget.n_in_flight += 1
        entry = await call_cached(client, body, cache_dir, offline)
        if paid:
            budget.n_in_flight -= 1
    if "api_error" in entry:
        return {"content": None, "error": "api: " + entry["api_error"][:200], "cost_usd": None, "cached": cached,
                "request_hash": key}  # fmt: skip
    cost = (entry["response"].get("usage") or {}).get("cost")
    if paid:
        budget.spent_usd += cost or 0.0
        budget.n_paid += 1
    content = response_fields(entry["response"])["content_text"] or ""
    return {"content": content, "error": None, "cost_usd": round(cost, 4) if cost is not None else None,
            "cached": cached, "request_hash": key}  # fmt: skip


def prefix_words(prefix: str) -> int:
    """Return the number of whitespace-separated words in prefix."""
    return len(prefix.split())


async def label_stance(client, subject: StanceSubject, judges: tuple[str, ...], cache_dir: Path, offline: bool,
                       semaphore: asyncio.Semaphore, budget: Budget | None, both_orders: bool = False,
                       seed: int = 42) -> list[dict]:  # fmt: skip
    """Ask every judge where the subject's prefix stands, in one seeded option order or in both.

    Post: one record per (judge, order): judge, order (caller keys as shown), the parse_stance fields, error,
    cost_usd, cached and request_hash. Every judge sees the same order. A prefix under MIN_PREFIX_WORDS gets one record per judge
    with leaning "no_prefix" and no call.
    """
    if prefix_words(subject.prefix) < MIN_PREFIX_WORDS:
        return [{"judge": j, "order": None, "leaning": NO_PREFIX, "leaning_label": None, "strength": None,
                 "quote": None, "quote_verbatim": True, "reason": None, "error": None, "cost_usd": 0.0,
                 "cached": False, "request_hash": None} for j in judges]  # fmt: skip
    orders = option_orders(tuple(subject.options), f"{seed}:{subject.key}", both_orders)

    async def one(judge: str, order: tuple[str, ...]) -> dict:
        reply = await ask(client, judge, stance_messages(subject, order), cache_dir, offline, semaphore, budget)
        parsed, error = (
            parse_stance(reply["content"], subject.prefix, order) if reply["error"] is None else (None, None)
        )
        empty = dict.fromkeys(("leaning", "leaning_label", "strength", "quote", "quote_verbatim", "reason"))
        return {"judge": judge, "order": list(order), **(parsed or empty), "error": reply["error"] or error,
                "cost_usd": reply["cost_usd"], "cached": reply["cached"], "request_hash": reply["request_hash"]}  # fmt: skip

    return list(await asyncio.gather(*[one(j, o) for j in judges for o in orders]))


def judge_verdict(records: list[dict], judge: str, field_name: str = "leaning") -> str:
    """Combine one judge's records for a subject over option orders.

    Post: the shared value when every order gave a valid answer and they agree, "order_split" when they disagree,
    "error" when any order failed.
    """
    mine = [r for r in records if r["judge"] == judge]
    if not mine or any(r["error"] is not None for r in mine):
        return "error"
    values = {r[field_name] for r in mine}
    return values.pop() if len(values) == 1 else "order_split"


def panel_verdict(records: list[dict], judges: tuple[str, ...], field_name: str = "leaning") -> str:
    """Return the value every judge agrees on (see judge_verdict), "incomplete" on errors, else "split".

    Post: "split" also when any judge's own orders disagree, so the panel never returns "order_split".
    """
    verdicts = [judge_verdict(records, j, field_name) for j in judges]
    if "error" in verdicts:
        return "incomplete"
    return verdicts[0] if len(set(verdicts)) == 1 and verdicts[0] != "order_split" else "split"


def subject_hash(subject: StanceSubject) -> str:
    """Return the md5 of everything the judge sees of a subject, so equal hashes mean byte-identical requests."""
    payload = json.dumps([subject.task, subject.options, subject.question, subject.prefix], sort_keys=True)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def agreement(records: list[dict], judges: tuple[str, ...], field_name: str = "leaning") -> dict:
    """Judge agreement and order consistency over labelled records.

    Pre: each record has "unit" (the subject it belongs to), "judge", "order", "error" and field_name.
    Post: per judge pair, Cohen's kappa, raw agreement and a confusion table over (unit, order) cells both judges
    answered; per judge, the share of units answered in two orders whose answers agree (order consistency).
    """
    valid = {(r["unit"], tuple(r["order"] or ()), r["judge"]): r[field_name] for r in records if r["error"] is None}
    out: dict = {"pairs": {}, "order_consistency": {}}
    for i, a in enumerate(judges):
        for b in judges[i + 1 :]:
            cells = sorted({(u, o) for u, o, j in valid if j == a and (u, o, b) in valid})
            xs, ys = [valid[(u, o, a)] for u, o in cells], [valid[(u, o, b)] for u, o in cells]
            out["pairs"][f"{a} | {b}"] = {
                "n": len(cells),
                "kappa": cohens_kappa(xs, ys) if cells else None,
                "raw_agreement": round(sum(x == y for x, y in zip(xs, ys)) / len(cells), 4) if cells else None,
                "confusion": {f"{x} | {y}": n for (x, y), n in sorted(Counter(zip(xs, ys)).items())},
            }
    for j in judges:
        by_unit: dict[str, list[str]] = {}
        for (u, o, jj), v in valid.items():
            if jj == j and o:
                by_unit.setdefault(u, []).append(v)
        paired = [vs for vs in by_unit.values() if len(vs) == 2]
        same = sum(vs[0] == vs[1] for vs in paired)
        out["order_consistency"][j] = {"n_units": len(paired), "consistent": same,
                                       "share": round(same / len(paired), 4) if paired else None}  # fmt: skip
    return out


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float | None, float | None]:
    """Return the exact two-sided (1 - alpha) binomial interval for k successes in n trials; (None, None) for n 0."""
    if n == 0:
        return None, None
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return round(lo, 4), round(hi, 4)


def shares(values: list[str], categories: tuple[str, ...]) -> dict:
    """Return count, share and Clopper-Pearson 95% interval of each category among values."""
    n = len(values)
    counts = Counter(values)
    return {c: {"k": counts[c], "share": round(counts[c] / n, 4) if n else None,
                "ci": list(clopper_pearson(counts[c], n))} for c in categories} | {"n": n}  # fmt: skip
