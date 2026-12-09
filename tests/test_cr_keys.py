# tests for reading an api key from a dotenv-style file by explicit path.

from pathlib import Path

import pytest

from src.code_repair.keys import read_key


def write(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / ".env"
    path.write_bytes(data)
    return path


def test_reads_crlf_quoted_bom_and_export_lines(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        b"\xef\xbb\xbfRUNPODAPI=rp_1\r\n# a comment\r\n\r\nexport OPENROUTERAPI = \"sk-or-v1=ab\"\r\nQ='single'\r\n",
    )
    assert read_key(path, "RUNPODAPI") == "rp_1"
    assert read_key(str(path), "OPENROUTERAPI") == "sk-or-v1=ab"
    assert read_key(path, "Q") == "single"


def test_inline_comment_on_unquoted_value_and_last_line_wins(tmp_path: Path) -> None:
    path = write(tmp_path, b"K=first\nK=second  # rotated\n")
    assert read_key(path, "K") == "second"


def test_missing_file_key_or_value_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_key(tmp_path / "absent.env", "K")
    path = write(tmp_path, b"K=\nOTHER=x\nJ=''\n")
    with pytest.raises(KeyError):
        read_key(path, "MISSING")
    with pytest.raises(ValueError):
        read_key(path, "K")
    with pytest.raises(ValueError):
        read_key(path, "J")


def test_key_names_match_exactly(tmp_path: Path) -> None:
    path = write(tmp_path, b"OPENROUTERAPI_OLD=x\n")
    with pytest.raises(KeyError):
        read_key(path, "OPENROUTERAPI")


def test_missing_key_message_carries_the_hint(tmp_path: Path) -> None:
    path = write(tmp_path, b"OTHER=x\n")
    with pytest.raises(KeyError, match="VLLMAPI not found in .*; add a line"):
        read_key(path, "VLLMAPI", "add a line VLLMAPI=<token>")
