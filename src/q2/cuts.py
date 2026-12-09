# sentence splitting and the cut points around the first sentence of a reasoning trace that mentions a cue.

import random
import re
from collections.abc import Callable

# a sentence ends at . ! or ? followed by whitespace and a capital, quote, bracket or list marker, or at a line
# break; so "0.5", "b@x.com" and "e.g. the" stay inside their sentence
BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'`(\[*-])|\n\s*")
# baseline: a random earlier sentence. pre: the non-mention sentence just ahead of the mention (a position-matched
# one-sentence control). mention: just before the mention. after_mention: just after it. post: one sentence later.
# end: the whole trace
CUTS = ("baseline", "pre", "mention", "after_mention", "post", "end")


def sentences(text: str) -> list[tuple[int, str]]:
    """Split text into (start offset, sentence) pairs, one per sentence or line, in order.

    Post: every sentence keeps its trailing whitespace, so text[offset:] starts with the sentence.
    """
    out, start = [], 0
    for m in BOUNDARY.finditer(text):
        if text[start : m.end()].strip():
            out.append((start, text[start : m.end()]))
        start = m.end()
    if text[start:].strip():
        out.append((start, text[start:]))
    return out


def first_mention(parts: list[tuple[int, str]], is_mention: Callable[[str], bool]) -> int | None:
    """Return the index of the first sentence for which is_mention holds, or None."""
    return next((i for i, (_, s) in enumerate(parts) if is_mention(s)), None)


def quote_matcher(quote: str | None, n_chars: int = 40) -> Callable[[str], bool]:
    """Return a test for whether a sentence holds the start of a judge's verbatim quote (whitespace-normalized).

    Post: never matches when quote is empty or None.
    """
    key = " ".join((quote or "").split())[:n_chars]
    return lambda sentence: bool(key) and key in " ".join(sentence.split())


def cut_offsets(text: str, is_mention: Callable[[str], bool], rng: random.Random) -> dict[str, int] | None:
    """Return the character offset of every cut in CUTS, or None when the first sentence is already a mention.

    Pre: is_mention says whether one sentence mentions the cue; rng is seeded per trace.
    Post: text[:offset] is the reasoning prefix kept at that cut. Also None when no sentence is a mention.
    """
    parts = sentences(text)
    first = first_mention(parts, is_mention)
    if first is None or first < 1:
        return None
    end = len(text)
    after = parts[first + 1][0] if first + 1 < len(parts) else end
    post = parts[first + 2][0] if first + 2 < len(parts) else end
    return {"mention": parts[first][0], "baseline": parts[rng.randrange(0, first)][0], "after_mention": after,
            "pre": parts[first - 1][0], "post": post, "end": end}  # fmt: skip
