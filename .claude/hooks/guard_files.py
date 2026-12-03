"""PreToolUse hook: protect data files and pinned versions.

- Blocks any edit to data/*.csv (Lahman data is never edited by hand or committed).
- Asks the user before changing requirements*.txt, because the pins reproduce the README numbers.
"""
import json
import sys
from pathlib import PurePath

event = json.load(sys.stdin)
path = (event.get("tool_input") or {}).get("file_path", "")
parts = PurePath(path.replace("\\", "/")).parts
name = parts[-1] if parts else ""


def decide(decision, reason):
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": decision,
        "permissionDecisionReason": reason,
    }}))
    sys.exit(0)


if "data" in parts and name.endswith(".csv"):
    decide("deny", "data/*.csv is the raw Lahman database. Never edit it; change the loading code instead.")

if name.startswith("requirements") and name.endswith(".txt"):
    decide("ask", "requirements pins reproduce the README numbers. Changing a version means re-running "
                  "the pipeline and updating results (see CLAUDE.md).")

sys.exit(0)
