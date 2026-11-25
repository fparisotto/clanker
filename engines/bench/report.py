"""Median prefill and decode per label and prompt, from clanker-bench JSONL files."""

import json
import statistics
import sys
from collections import defaultdict

groups = defaultdict(list)
order = []
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        k = (r["label"], r["prompt"])
        if k not in groups:
            order.append(k)
        groups[k].append(r)

print("| Engine | Prompt | Prompt tokens | Completion | TTFT s | Prefill tok/s | Decode tok/s (min-max) |")
print("|---|---|---:|---:|---:|---:|---|")
for k in order:
    rs = groups[k]
    med = lambda f: statistics.median(r[f] for r in rs)
    dec = [r["decode_tps"] for r in rs]
    print(
        f"| {k[0]} | {k[1]} | {int(med('prompt_tokens'))} | {int(med('completion_tokens'))} | {med('ttft_s'):.2f} | "
        f"{med('prefill_tps'):.0f} | {med('decode_tps'):.1f} ({min(dec):.1f}-{max(dec):.1f}) |"
    )
