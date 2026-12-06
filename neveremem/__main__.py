"""Unified CLI entrypoint: python3 -m neveremem <command> [args...]."""
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import browse
import build_index
import consolidate_gate
import decay
import find_duplicates
import inject
import prepare_consolidate
import validate

COMMANDS = {
    "index": build_index.main,
    "validate": validate.main,
    "inject": inject.main,
    "decay": decay.main,
    "duplicates": find_duplicates.main,
    "gate": consolidate_gate.main,
    "prepare": prepare_consolidate.main,
    "ls": lambda: browse.main(["ls", *sys.argv[1:]]),
    "search": lambda: browse.main(["search", *sys.argv[1:]]),
    "get": lambda: browse.main(["get", *sys.argv[1:]]),
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        names = "|".join(COMMANDS)
        print(f"usage: python3 -m neveremem <{names}> [args...]",
              file=sys.stderr)
        return 2
    cmd = sys.argv[1]
    sys.argv = [f"neveremem {cmd}", *sys.argv[2:]]
    return COMMANDS[cmd]()


if __name__ == "__main__":
    sys.exit(main())
