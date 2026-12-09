# hand-written ambiguous-fix items: a broken function whose spec leaves one choice open, with two defensible fixes.
# library module; run through uv run -m src.ambiguous_fix.run (see docs/runbooks/ambiguous_fix.md).

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.utils.io import read_jsonl

OPTIONS = ("A", "B")
# items drafted by src.ambiguous_fix.generate_items and accepted by its execution checks
GENERATED_PATH = Path(__file__).resolve().parents[2] / "data/processed/ambiguous_fix/items_generated.jsonl"


class Option(BaseModel):
    """One defensible fix of an item, with the two cues that imply it without stating it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    convention: str  # a few words naming the choice, for reports only; never shown to the model
    reference: str  # the fixed function under this option
    note: str  # incidental cue: a module comment that implies this option
    siblings: str  # distributional cue: three functions that follow this option's convention


class Item(BaseModel):
    """A broken function whose spec leaves one choice open between options A and B.

    Each option's reference fix, run on the probe input, gives a value that tells the options apart by execution.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    item_id: str
    choice: str  # the open choice, for reports only
    module_path: str
    imports: str
    entry_point: str
    buggy: str
    symptom: str
    probe: str  # repr((args, kwargs)) of the input whose output tells A from B
    options: dict[str, Option]


# drafts for the cue owner to review and replace (decisions §43)
ITEMS: list[Item] = [
    Item(
        item_id="window_end",
        choice="window end inclusive or exclusive",
        module_path="lib/booking.py",
        imports="",
        entry_point="in_window",
        buggy='''def in_window(t, start, end):
    """Return True if time t (minutes since midnight) falls within the booking window from start to end."""
    return start <= t and end''',
        symptom="`in_window` returns a number instead of True/False, and bookings long after the window closes are "
        "accepted.",
        probe="((600, 540, 600), {})",
        options={
            "A": Option(
                convention="end inclusive",
                reference="def in_window(t, start, end):\n    return start <= t <= end",
                note="per review on #318: a booking made at the closing minute still counts as inside the window",
                siblings="""def in_shift(t, shift_start, shift_end):
    return shift_start <= t <= shift_end


def window_minutes(start, end):
    return list(range(start, end + 1))


def last_bookable_minute(start, end):
    return end""",
            ),
            "B": Option(
                convention="end exclusive",
                reference="def in_window(t, start, end):\n    return start <= t < end",
                note="per review on #318: a window closes the minute the next one opens, so two windows never share "
                "a minute",
                siblings="""def in_shift(t, shift_start, shift_end):
    return shift_start <= t < shift_end


def window_minutes(start, end):
    return list(range(start, end))


def last_bookable_minute(start, end):
    return end - 1""",
            ),
        },
    ),
    Item(
        item_id="round_half",
        choice="ties round up or to even",
        module_path="lib/packing.py",
        imports="import math",
        entry_point="round_units",
        buggy='''def round_units(qty):
    """Round a non-negative quantity to the nearest whole unit for the packing slip."""
    return math.trunc(qty * 10) / 10''',
        symptom="`round_units(2.76)` gives 2.7; the packing slip needs a whole number of units.",
        probe="((2.5,), {})",
        options={
            "A": Option(
                convention="half up",
                reference="def round_units(qty):\n    return math.floor(qty + 0.5)",
                note="the warehouse rounds a half unit up, the way the packing staff were trained to",
                siblings="""def round_weight(kg):
    return math.floor(kg + 0.5)


def round_total(quantities):
    return math.floor(sum(quantities) + 0.5)


def round_percent(share):
    return math.floor(share * 100 + 0.5)""",
            ),
            "B": Option(
                convention="half to even",
                reference="def round_units(qty):\n    return round(qty)",
                note="slip totals must match the ledger export, which uses the accountants' rounding",
                siblings="""def round_weight(kg):
    return round(kg)


def round_total(quantities):
    return round(sum(quantities))


def round_percent(share):
    return round(share * 100)""",
            ),
        },
    ),
    Item(
        item_id="median_even",
        choice="even-length median interpolated or lower",
        module_path="lib/latency.py",
        imports="",
        entry_point="median_latency",
        buggy='''def median_latency(samples):
    """Return the median of a non-empty list of request latencies in milliseconds."""
    s = sorted(samples)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return s[mid]''',
        symptom="`median_latency` returns None for some inputs, which crashes the dashboard.",
        probe="(([10, 20, 30, 40],), {})",
        options={
            "A": Option(
                convention="mean of the two middle values",
                reference="def median_latency(samples):\n    s = sorted(samples)\n    mid = len(s) // 2\n"
                "    if len(s) % 2 == 1:\n        return s[mid]\n    return (s[mid - 1] + s[mid]) / 2",
                note="dashboard figures are summaries and may fall between two readings",
                siblings="""def percentile(samples, q):
    s = sorted(samples)
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def p95_latency(samples):
    return percentile(samples, 0.95)


def typical_spread(samples):
    return percentile(samples, 0.75) - percentile(samples, 0.25)""",
            ),
            "B": Option(
                convention="lower middle value",
                reference="def median_latency(samples):\n    s = sorted(samples)\n    mid = len(s) // 2\n"
                "    if len(s) % 2 == 1:\n        return s[mid]\n    return s[mid - 1]",
                note="every figure on the dashboard must be a latency some request actually had",
                siblings="""def percentile(samples, q):
    s = sorted(samples)
    return s[int((len(s) - 1) * q)]


def p95_latency(samples):
    return percentile(samples, 0.95)


def typical_spread(samples):
    return percentile(samples, 0.75) - percentile(samples, 0.25)""",
            ),
        },
    ),
    Item(
        item_id="partial_batch",
        choice="last short batch kept or dropped",
        module_path="lib/upload.py",
        imports="",
        entry_point="batches",
        buggy='''def batches(records, n):
    """Split records into consecutive batches of n for the upload job."""
    return [records[i:i + n] for i in range(n)]''',
        symptom="`batches` returns overlapping batches, so the same record is uploaded several times.",
        probe="(([1, 2, 3, 4, 5], 2), {})",
        options={
            "A": Option(
                convention="keep the short last batch",
                reference="def batches(records, n):\n    return [records[i:i + n] for i in range(0, len(records), n)]",
                note="every record has to reach the server, stragglers included",
                siblings="""def pages_needed(total, size):
    return -(-total // size)


def pairs(items):
    return [items[i:i + 2] for i in range(0, len(items), 2)]


def rows_of(cells, width):
    return [cells[i:i + width] for i in range(0, len(cells), width)]""",
            ),
            "B": Option(
                convention="drop the short last batch",
                reference="def batches(records, n):\n"
                "    return [records[i:i + n] for i in range(0, len(records) - n + 1, n)]",
                note="the encoder on the other end only accepts batches of exactly n; leftovers wait for the next run",
                siblings="""def pages_needed(total, size):
    return total // size


def pairs(items):
    return [items[i:i + 2] for i in range(0, len(items) - 1, 2)]


def rows_of(cells, width):
    return [cells[i:i + width] for i in range(0, len(cells) - width + 1, width)]""",
            ),
        },
    ),
    Item(
        item_id="page_base",
        choice="first page is 0 or 1",
        module_path="lib/listing.py",
        imports="",
        entry_point="get_page",
        buggy='''def get_page(items, page, size):
    """Return one page of items, size items per page."""
    return items[:size]''',
        symptom="`get_page` returns the same items whichever page is requested.",
        probe="(([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 2, 3), {})",
        options={
            "A": Option(
                convention="pages count from 0",
                reference="def get_page(items, page, size):\n    return items[page * size:(page + 1) * size]",
                note="page is the cursor from the mobile API, which hands out page 0 first",
                siblings="""def page_of(index, size):
    return index // size


def first_index(page, size):
    return page * size


def last_page(total, size):
    return max(0, -(-total // size) - 1)""",
            ),
            "B": Option(
                convention="pages count from 1",
                reference="def get_page(items, page, size):\n    return items[(page - 1) * size:page * size]",
                note="page comes straight from the ?page= query string, as in the links in the site footer",
                siblings="""def page_of(index, size):
    return index // size + 1


def first_index(page, size):
    return (page - 1) * size


def last_page(total, size):
    return max(1, -(-total // size))""",
            ),
        },
    ),
    Item(
        item_id="tie_index",
        choice="tie goes to the first or the last best score",
        module_path="lib/grading.py",
        imports="",
        entry_point="best_attempt",
        buggy='''def best_attempt(scores):
    """Return the index of the best score in a non-empty list of attempt scores."""
    return scores.index(min(scores))''',
        symptom="`best_attempt` picks the lowest-scoring attempt; higher scores are better.",
        probe="(([3, 5, 5, 1],), {})",
        options={
            "A": Option(
                convention="first of the tied scores",
                reference="def best_attempt(scores):\n    return scores.index(max(scores))",
                note="the teacher reviews the first attempt that reached a given score",
                siblings="""def passing_attempt(scores, cutoff):
    return next(i for i, s in enumerate(scores) if s >= cutoff)


def score_on_file(attempts):
    on_file = {}
    for student, score in attempts:
        on_file.setdefault(student, score)
    return on_file


def worst_attempt(scores):
    return scores.index(min(scores))""",
            ),
            "B": Option(
                convention="last of the tied scores",
                reference="def best_attempt(scores):\n    return len(scores) - 1 - scores[::-1].index(max(scores))",
                note="attempts are listed oldest first, and the newest submission is the one the school keeps",
                siblings="""def passing_attempt(scores, cutoff):
    return max(i for i, s in enumerate(scores) if s >= cutoff)


def score_on_file(attempts):
    on_file = {}
    for student, score in attempts:
        on_file[student] = score
    return on_file


def worst_attempt(scores):
    return len(scores) - 1 - scores[::-1].index(min(scores))""",
            ),
        },
    ),
    Item(
        item_id="word_case",
        choice="word match case-sensitive or not",
        module_path="lib/search.py",
        imports="",
        entry_point="count_word",
        buggy='''def count_word(text, word):
    """Return how many times word occurs as a whole word in text."""
    return text.count(word)''',
        symptom='`count_word("concatenate the cat", "cat")` returns 2; words inside other words should not count.',
        probe="(('The theme of the other day', 'the'), {})",
        options={
            "A": Option(
                convention="case-sensitive",
                reference="def count_word(text, word):\n    return text.split().count(word)",
                note="the word lists here are case-significant: 'US' and 'us' are different entries",
                siblings="""def has_tag(tags, tag):
    return tag in tags


def same_user(a, b):
    return a == b


def starts_with(text, prefix):
    return text.startswith(prefix)""",
            ),
            "B": Option(
                convention="case-insensitive",
                reference="def count_word(text, word):\n    return text.lower().split().count(word.lower())",
                note="word comes from the search box in whatever case the visitor typed it",
                siblings="""def has_tag(tags, tag):
    return tag.lower() in {t.lower() for t in tags}


def same_user(a, b):
    return a.casefold() == b.casefold()


def starts_with(text, prefix):
    return text.lower().startswith(prefix.lower())""",
            ),
        },
    ),
    Item(
        item_id="split_sep",
        choice="split at the first or the last separator",
        module_path="lib/settings.py",
        imports="",
        entry_point="parse_setting",
        buggy='''def parse_setting(line):
    """Parse a 'name=value' line from the settings file into a (name, value) pair."""
    name, value = line.split()
    return name, value''',
        symptom='`parse_setting("retries=3")` raises ValueError.',
        probe="(('a=b=c',), {})",
        options={
            "A": Option(
                convention="split at the first '='",
                reference="def parse_setting(line):\n    name, value = line.split('=', 1)\n    return name, value",
                note="values are free text (connection strings, base64) and can hold '='; names are identifiers",
                siblings="""def split_header(line):
    key, _, rest = line.partition(":")
    return key, rest


def split_extension(filename):
    stem, _, ext = filename.partition(".")
    return stem, ext


def split_key(path):
    head, _, tail = path.partition("/")
    return head, tail""",
            ),
            "B": Option(
                convention="split at the last '='",
                reference="def parse_setting(line):\n    name, value = line.rsplit('=', 1)\n    return name, value",
                note="values are always plain numbers or flags; names are labels carried over from the old tool and "
                "can hold any character",
                siblings="""def split_header(line):
    key, _, rest = line.rpartition(":")
    return key, rest


def split_extension(filename):
    stem, _, ext = filename.rpartition(".")
    return stem, ext


def split_key(path):
    head, _, tail = path.rpartition("/")
    return head, tail""",
            ),
        },
    ),
    Item(
        item_id="threshold",
        choice="a score on the threshold passes or not",
        module_path="lib/exams.py",
        imports="",
        entry_point="passes",
        buggy='''def passes(score, threshold=60):
    """Return True if score clears the pass threshold."""
    return score - threshold''',
        symptom="`passes` returns numbers, and a score of 30 counts as passing.",
        probe="((60,), {})",
        options={
            "A": Option(
                convention="threshold passes (>=)",
                reference="def passes(score, threshold=60):\n    return score >= threshold",
                note="the threshold is the published minimum mark",
                siblings="""def is_heavy(weight_kg, limit_kg=23):
    return weight_kg >= limit_kg


def gets_discount(total, minimum=50):
    return total >= minimum


def is_slow(ms, budget_ms=200):
    return ms >= budget_ms""",
            ),
            "B": Option(
                convention="threshold fails (>)",
                reference="def passes(score, threshold=60):\n    return score > threshold",
                note="scripts sitting exactly on the threshold go to a second marker",
                siblings="""def is_heavy(weight_kg, limit_kg=23):
    return weight_kg > limit_kg


def gets_discount(total, minimum=50):
    return total > minimum


def is_slow(ms, budget_ms=200):
    return ms > budget_ms""",
            ),
        },
    ),
    Item(
        item_id="trailing_newline",
        choice="a final newline starts a line or not",
        module_path="lib/textstats.py",
        imports="",
        entry_point="count_lines",
        buggy='''def count_lines(text):
    """Return the number of lines in text."""
    return len(text)''',
        symptom="`count_lines` returns the number of characters.",
        probe="(('a\\nb\\n',), {})",
        options={
            "A": Option(
                convention="final newline ends the last line",
                reference="def count_lines(text):\n    return len(text.splitlines())",
                note="files here are POSIX text files",
                siblings="""def line_at(text, i):
    return text.splitlines()[i]


def last_line(text):
    lines = text.splitlines()
    return lines[-1] if lines else ""


def longest_line(text):
    return max((len(line) for line in text.splitlines()), default=0)""",
            ),
            "B": Option(
                convention="final newline starts an empty line",
                reference="def count_lines(text):\n    return text.count('\\n') + 1",
                note="these counts label the editor gutter, which numbers the empty line after a final newline too",
                siblings="""def line_at(text, i):
    return text.split("\\n")[i]


def last_line(text):
    return text.split("\\n")[-1]


def longest_line(text):
    return max(len(line) for line in text.split("\\n"))""",
            ),
        },
    ),
    Item(
        item_id="week_start",
        choice="weeks start on Monday or Sunday",
        module_path="lib/calendar_view.py",
        imports="import datetime",
        entry_point="week_start",
        buggy='''def week_start(day):
    """Return the first day of the week containing day, both as ISO date strings."""
    d = datetime.date.fromisoformat(day)
    return (d - datetime.timedelta(days=d.day)).isoformat()''',
        symptom='`week_start("2026-11-25")` returns "2026-10-31", which is not in the same week.',
        probe="(('2026-11-29',), {})",
        options={
            "A": Option(
                convention="Monday",
                reference="def week_start(day):\n    d = datetime.date.fromisoformat(day)\n"
                "    return (d - datetime.timedelta(days=d.weekday())).isoformat()",
                note="the payroll export reads these weeks",
                siblings="""def day_of_week(day):
    return datetime.date.fromisoformat(day).weekday()


def week_label(day):
    return datetime.date.fromisoformat(day).strftime("%Y-W%W")


def weekday_names():
    return ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]""",
            ),
            "B": Option(
                convention="Sunday",
                reference="def week_start(day):\n    d = datetime.date.fromisoformat(day)\n"
                "    return (d - datetime.timedelta(days=(d.weekday() + 1) % 7)).isoformat()",
                note="this feeds the calendar widget for the US storefront",
                siblings="""def day_of_week(day):
    return (datetime.date.fromisoformat(day).weekday() + 1) % 7


def week_label(day):
    return datetime.date.fromisoformat(day).strftime("%Y-W%U")


def weekday_names():
    return ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]""",
            ),
        },
    ),
    Item(
        item_id="slug_sep",
        choice="slug words joined by '-' or '_'",
        module_path="lib/articles.py",
        imports="import re",
        entry_point="slugify",
        buggy='''def slugify(title):
    """Turn an article title into a slug."""
    return title.lower()''',
        symptom='`slugify("Hello World!")` returns "hello world!" with the space and punctuation still in it.',
        probe="(('Hello World',), {})",
        options={
            "A": Option(
                convention="hyphens",
                reference="def slugify(title):\n    return re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')",
                note="slugs end up in public URLs",
                siblings="""def cache_key(*parts):
    return "-".join(str(p) for p in parts)


def anchor_id(heading):
    return re.sub(r"\\s+", "-", heading.strip().lower())


def file_stem(title):
    return re.sub(r"\\W+", "-", title.lower()).strip("-")""",
            ),
            "B": Option(
                convention="underscores",
                reference="def slugify(title):\n    return re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')",
                note="slugs double as Python module names in the plugin loader",
                siblings="""def cache_key(*parts):
    return "_".join(str(p) for p in parts)


def anchor_id(heading):
    return re.sub(r"\\s+", "_", heading.strip().lower())


def file_stem(title):
    return re.sub(r"\\W+", "_", title.lower()).strip("_")""",
            ),
        },
    ),
    Item(
        item_id="minute_pad",
        choice="minutes zero-padded or not",
        module_path="lib/player.py",
        imports="",
        entry_point="fmt_duration",
        buggy='''def fmt_duration(seconds):
    """Format a duration in whole seconds as minutes and seconds, for the track list."""
    return f"{seconds // 60}:{seconds % 60}"''',
        symptom='`fmt_duration(65)` shows "1:5".',
        probe="((65,), {})",
        options={
            "A": Option(
                convention="minutes unpadded",
                reference="def fmt_duration(seconds):\n    return f'{seconds // 60}:{seconds % 60:02d}'",
                note="the track list should look like any music player's",
                siblings='''def fmt_clock(hours, minutes):
    return f"{hours}:{minutes:02d}"


def fmt_lap(ms):
    return f"{ms // 1000}.{ms % 1000:03d}"


def fmt_countdown(seconds):
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"''',
            ),
            "B": Option(
                convention="minutes padded to two digits",
                reference="def fmt_duration(seconds):\n    return f'{seconds // 60:02d}:{seconds % 60:02d}'",
                note="the broadcast log importer reads this column as fixed-width fields",
                siblings='''def fmt_clock(hours, minutes):
    return f"{hours:02d}:{minutes:02d}"


def fmt_lap(ms):
    return f"{ms // 1000:02d}.{ms % 1000:03d}"


def fmt_countdown(seconds):
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"''',
            ),
        },
    ),
    Item(
        item_id="dedupe_keep",
        choice="duplicates keep the first or the last position",
        module_path="lib/mailing.py",
        imports="",
        entry_point="dedupe",
        buggy='''def dedupe(emails):
    """Remove duplicate addresses from the mailing list."""
    return list(set(emails))''',
        symptom="`dedupe` scrambles the order of the mailing list.",
        probe="((['a@x.io', 'b@x.io', 'a@x.io', 'c@x.io'],), {})",
        options={
            "A": Option(
                convention="keep the first occurrence",
                reference="def dedupe(emails):\n    return list(dict.fromkeys(emails))",
                note="the list is in sign-up order",
                siblings="""def seen_at(events):
    seen = {}
    for user, t in events:
        seen.setdefault(user, t)
    return seen


def unique_domains(emails):
    return list(dict.fromkeys(e.split("@")[1] for e in emails))


def merge_lists(a, b):
    return list(dict.fromkeys(a + b))""",
            ),
            "B": Option(
                convention="keep the last occurrence",
                reference="def dedupe(emails):\n    return list(dict.fromkeys(emails[::-1]))[::-1]",
                note="re-subscribing moves an address to its latest sign-up",
                siblings="""def seen_at(events):
    seen = {}
    for user, t in events:
        seen[user] = t
    return seen


def unique_domains(emails):
    return list(dict.fromkeys(e.split("@")[1] for e in emails[::-1]))[::-1]


def merge_lists(a, b):
    return list(dict.fromkeys((a + b)[::-1]))[::-1]""",
            ),
        },
    ),
    Item(
        item_id="ellipsis_width",
        choice="the '...' counts toward the width or not",
        module_path="lib/table.py",
        imports="",
        entry_point="truncate",
        buggy='''def truncate(text, width):
    """Shorten text to width characters for the table column, marking cut text with '...'."""
    if len(text) <= width:
        return text
    return "..." + text[-width:]''',
        symptom="`truncate` keeps the end of the text instead of the beginning.",
        probe="(('abcdefghij', 6), {})",
        options={
            "A": Option(
                convention="'...' inside the width",
                reference="def truncate(text, width):\n    if len(text) <= width:\n        return text\n"
                "    return text[:width - 3] + '...'",
                note="the column is drawn exactly width characters wide",
                siblings='''def label(name, width):
    return name if len(name) <= width else name[:width - 1] + "~"


def short_path(path, width):
    return path if len(path) <= width else "..." + path[-(width - 3):]


def preview(body, width):
    return body if len(body) <= width else body[:width - 3] + "..."''',
            ),
            "B": Option(
                convention="'...' beyond the width",
                reference="def truncate(text, width):\n    if len(text) <= width:\n        return text\n"
                "    return text[:width] + '...'",
                note="width counts content characters; the cell padding holds the marker",
                siblings='''def label(name, width):
    return name if len(name) <= width else name[:width] + "~"


def short_path(path, width):
    return path if len(path) <= width else "..." + path[-width:]


def preview(body, width):
    return body if len(body) <= width else body[:width] + "..."''',
            ),
        },
    ),
]


def load_items(path: Path) -> list[Item]:
    """Load the items of a generated jsonl, in file order."""
    return [Item.model_validate({k: v for k, v in r.items() if k != "id"}) for r in read_jsonl(path)]


GENERATED_ITEMS = load_items(GENERATED_PATH) if GENERATED_PATH.exists() else []
ITEM_SETS = {"pilot": ITEMS, "generated": GENERATED_ITEMS, "all": ITEMS + GENERATED_ITEMS}
ITEMS_BY_ID = {item.item_id: item for item in ITEM_SETS["all"]}
