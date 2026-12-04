"""Group the problems of ``sfault`` result files by signature.

    python -m hunt.r6.triage /tmp/lightrag-r6/sf/*.json [--show N]

Re-judges every saved run with the current ``sfault.judge`` and prints one
line per (scenario, problem kind, store diff keys) with the fault points that
produced it, so a whole sweep reads as a handful of distinct behaviours.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

from hunt.r6 import sfault


def signature(p: str) -> str:
    kind = p.split(":", 1)[0]
    body = p.split(":", 1)[1] if ":" in p else ""
    if kind in ("STATE", "DISK", "POST", "POSTDISK", "SWALLOWED"):
        keys = sorted(set(re.findall(r"/(\w+)(?:/|:)", body)))
        if "n/a:StorageCapabilityError" in body:
            keys.append("unflushed")
        return f"{kind}[{','.join(keys)}]"
    if kind in ("INVARIANT", "POSTINV"):
        kinds = sorted(set(re.sub(r"'[^']*'|\[[^\]]*\]|\d+", "_", x)[:60] for x in re.findall(r'"([^"]+)"|\'([^\']+)\'', body) for x in x if x))
        return f"{kind}{kinds[:3]}"
    if kind.startswith("STUCK"):
        return kind + re.sub(r"'[^']*'|\d+", "_", body)[:80]
    return kind[:40]


def main():
    args = [a for a in sys.argv[1:] if a.endswith(".json")]
    show = 2
    if "--show" in sys.argv:
        show = int(sys.argv[sys.argv.index("--show") + 1])
    groups = defaultdict(list)
    examples = {}
    for path in args:
        res = json.load(open(path))
        name = res["name"]
        if "runs" not in res:
            print(f"{path}: reference failed")
            continue
        ref = res["ref"]
        for rec in res["runs"]:
            committed = res.get("ref_committed")
            if committed is not None and rec.get("final") == committed.get("final"):
                probs = sfault.judge(committed, rec, name)
            else:
                probs = sfault.judge(ref, rec, name)
            for p in probs:
                sig = (name, rec["mode"], signature(p))
                groups[sig].append(rec["k"])
                examples.setdefault(sig, []).append((rec["k"], rec.get("fired"), rec.get("op", "")[:140], rec.get("recover"), p[:700]))
    for sig in sorted(groups):
        ks = groups[sig]
        print(f"{sig[0]:<15} {sig[1]:<10} {sig[2][:110]:<110} n={len(ks)} k={ks[:12]}")
        for ex in examples[sig][:show]:
            print(f"     k={ex[0]} at={ex[1]} op={ex[2]!r}\n       recover={str(ex[3])[:300]}\n       {ex[4]}")


if __name__ == "__main__":
    main()
