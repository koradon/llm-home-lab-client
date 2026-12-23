"""Run the justfile's recipes against a temporary home folder.

The rule for ``node-token`` is issue #24's: the token lands in
``~/.config/llm-home-lab-client/node.token`` with mode 600, its value is never printed, and a
token that is already there stays.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JUST = shutil.which("just")
pytestmark = pytest.mark.skipif(JUST is None, reason="just is needed to exercise recipes")
TOKEN_FILE = Path(".config/llm-home-lab-client/node.token")


def _node_token(home: Path) -> subprocess.CompletedProcess[str]:
    assert JUST is not None
    return subprocess.run(
        [JUST, "node-token"],
        cwd=ROOT,
        env={"PATH": os.environ["PATH"], "HOME": str(home)},
        # The usual umask, under which a plain redirect would leave the file readable by everyone.
        umask=0o022,
        text=True,
        capture_output=True,
        timeout=30,
    )


def test_node_token_writes_a_private_file_and_never_prints_the_token(tmp_path: Path) -> None:
    result = _node_token(tmp_path)

    assert result.returncode == 0, result.stderr
    path = tmp_path / TOKEN_FILE
    token = path.read_text(encoding="utf-8")
    assert re.fullmatch(r"[0-9a-f]{64}\n", token)
    assert path.stat().st_mode & 0o777 == 0o600
    assert result.stdout == f"Wrote {path}\n"
    assert result.stderr == ""


def test_node_token_keeps_a_token_that_is_already_there(tmp_path: Path) -> None:
    path = tmp_path / TOKEN_FILE
    path.parent.mkdir(parents=True)
    path.write_text("token-in-use\n", encoding="utf-8")

    result = _node_token(tmp_path)

    assert result.returncode != 0
    assert path.read_text(encoding="utf-8") == "token-in-use\n"
