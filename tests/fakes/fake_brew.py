"""Process fake for Homebrew. Stands in for ``brew`` on PATH in tests; it never changes anything.

``tests.support.install_fake_brew`` puts a ``brew`` script first on PATH that runs this file as
``fake_brew.py LOG SLEEP_S BREW_ARGS...``. Each call appends one JSON line to ``LOG`` with the
brew arguments and the names of the variables in its environment, then sleeps ``SLEEP_S``.
"""

from __future__ import annotations

import json
import os
import sys
import time


def main(argv: list[str]) -> None:
    log, sleep_s, *args = argv
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"args": args, "env": sorted(os.environ)}) + "\n")
    time.sleep(float(sleep_s))


if __name__ == "__main__":
    main(sys.argv[1:])
