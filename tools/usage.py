"""Prints how much of the five-hour and weekly Claude limits is used. Exits 1 at 90% of the five-hour one."""
import json, subprocess, sys, time

out = subprocess.run(["orca", "account", "list", "--json"], capture_output=True, text=True, check=True)
claude = json.loads(out.stdout)["result"]["rateLimits"]["claude"]
age = time.time() - claude["updatedAt"] / 1000
used = claude["session"]["usedPercent"]
print(f"5h {used}% (resets {claude['session']['resetDescription']}), week {claude['weekly']['usedPercent']}%, status {claude['status']}, read {age:.0f}s ago")
sys.exit(used >= 90)
