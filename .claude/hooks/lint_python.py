"""PostToolUse hook: lint the Python file Claude just edited with ruff.

Applies ruff's safe auto-fixes, then sends any remaining problems back to Claude (exit code 2)
so it fixes them in the same turn. Does nothing if ruff is not installed.
"""
import json
import shutil
import subprocess
import sys

event = json.load(sys.stdin)
path = (event.get("tool_input") or {}).get("file_path", "")
if not path.endswith(".py") or shutil.which("ruff") is None:
    sys.exit(0)

subprocess.run(["ruff", "check", "--fix", "--quiet", path], capture_output=True, check=False)
left = subprocess.run(["ruff", "check", "--quiet", path], capture_output=True, text=True, check=False)
if left.returncode != 0:
    print(f"ruff found problems in {path}; fix them:\n{left.stdout[-3000:]}", file=sys.stderr)
    sys.exit(2)
sys.exit(0)
