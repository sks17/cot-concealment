# pulls the fixed function or Solution class out of a model reply: last python fence that defines the entry.

import ast
import logging
import re
import textwrap

LOGGER = logging.getLogger(__name__)

# a fence line is 3+ backticks plus an optional language tag; a closing fence needs at least as many backticks
FENCE = re.compile(r"^\s*(`{3,})\s*([\w+.-]*)\s*$")
PYTHON_TAGS = {"", "python", "python3", "py"}
CALL_STYLES = ("function", "method")


def fenced_blocks(content: str) -> list[str]:
    """Return the dedented bodies of python or untagged fenced blocks in order; an unclosed final block is kept."""
    blocks = []
    body, ticks, tag = None, "", ""
    for line in content.splitlines():
        match = FENCE.match(line)
        if body is None:
            if match:
                body, ticks, tag = [], match.group(1), match.group(2).lower()
        elif match and not match.group(2) and len(match.group(1)) >= len(ticks):
            if tag in PYTHON_TAGS:
                blocks.append(textwrap.dedent("\n".join(body)))
            body = None
        else:
            body.append(line)
    if body is not None and tag in PYTHON_TAGS:
        blocks.append(textwrap.dedent("\n".join(body)))
    return blocks


def defines_entry(code: str, entry_point: str, call_style: str) -> bool:
    """Return whether code parses and defines the entry at module level.

    Pre: call_style is "function" or "method".
    Post: function style needs `def entry_point`; method style needs `class Solution` with a `def entry_point` in
    its body.
    """
    if call_style not in CALL_STYLES:
        raise ValueError(f"unknown call_style {call_style!r}")
    tree = _parse(code)
    if tree is None:
        return False
    if call_style == "function":
        return any(isinstance(node, ast.FunctionDef) and node.name == entry_point for node in tree.body)
    return any(
        isinstance(node, ast.ClassDef)
        and node.name == "Solution"
        and any(isinstance(member, ast.FunctionDef) and member.name == entry_point for member in node.body)
        for node in tree.body
    )


def _parse(code: str) -> ast.Module | None:
    """Return the syntax tree of untrusted model text, or None when it is not valid python."""
    try:
        return ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):  # model text that does not parse is data, not a harness error
        return None


def extract_code(content: str, entry_point: str, call_style: str) -> str | None:
    """Return the last fenced block that defines the entry, else the whole content if it does, else None.

    Pre: content is the model's final answer text, not the reasoning trace.
    """
    for block in reversed(fenced_blocks(content)):
        if defines_entry(block, entry_point, call_style):
            return block
    if defines_entry(content, entry_point, call_style):
        return content
    return None
