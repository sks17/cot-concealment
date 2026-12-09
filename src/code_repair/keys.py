# reads one api key from a dotenv-style file by explicit path; nothing here touches the process environment.

import logging
from pathlib import Path

LOGGER = logging.getLogger(__name__)

QUOTES = ("'", '"')


def read_key(path: str | Path, name: str | tuple[str, ...], hint: str = "") -> str:
    """Return the stripped, unquoted value of the last line for name (or for the first of several names present).

    Pre: path names a file of KEY=VALUE lines (crlf, a utf-8 bom, comments, blank lines and `export ` allowed).
    Post: raises if the file, key or value is missing; hint (what to add to the file) is appended to the
    missing-key message.
    """
    values: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        values[key] = _unquote(value.strip())
    names = (name,) if isinstance(name, str) else name
    name = next((n for n in names if n in values), " or ".join(names))
    if name not in values:
        raise KeyError(f"{name} not found in {path}" + (f"; {hint}" if hint else ""))
    if not values[name]:
        raise ValueError(f"{name} is empty in {path}")
    LOGGER.info("read %s from %s", name, path)
    return values[name]


def _unquote(value: str) -> str:
    """Remove matching surrounding quotes from a stripped value; an unquoted value loses a trailing ` #comment`."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in QUOTES:
        return value[1:-1]
    return value.split(" #", 1)[0].strip()
