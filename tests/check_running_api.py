"""Used by CI: read a /forecast reply on stdin and check the first month against results.json."""
import json
import sys
from pathlib import Path

reply = json.load(sys.stdin)
last = json.loads((Path(__file__).resolve().parent.parent / "results.json").read_text())["checks"]["last"]
y, m = map(int, last.split("-"))
first = f"{y + 1}-01" if m == 12 else f"{y}-{m + 1:02d}"
assert len(reply["forecast"]) == 3 and reply["forecast"][0]["month"] == first, (first, reply["forecast"][0])
print(reply["forecast"][0])
