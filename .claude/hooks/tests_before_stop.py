"""Stop hook: if this turn changed Python code, run the test suite before Claude stops.

On failure it returns exit code 2 with the failing output, so Claude keeps working and fixes it.
stop_hook_active stops an endless loop: if Claude is already continuing because of this hook,
it is allowed to stop and report the failure instead.
"""
import json
import subprocess
import sys

event = json.load(sys.stdin)
if event.get("stop_hook_active"):
    sys.exit(0)

changed = subprocess.run(["git", "status", "--porcelain", "-uall"], capture_output=True, text=True, check=False).stdout
if not any(line.rstrip().endswith(".py") for line in changed.splitlines()):
    sys.exit(0)

run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x"], capture_output=True, text=True, check=False)
if run.returncode != 0:
    print("Tests fail after your changes. Fix them (or explain why) before finishing:\n"
          + run.stdout[-4000:], file=sys.stderr)
    sys.exit(2)
sys.exit(0)
