"""Print a per-source x per-category count table from data/raw/*.jsonl.

Read-only snapshot of scraping progress — safe to run while crawls are
still appending to the JSONLs. Skips ``*_smoke.jsonl`` and the merged
``combined_corpus.jsonl`` so the numbers reflect raw per-source output.

Usage:
    python -m scripts.status
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

RAW_DIR = Path("data/raw")
COMBINED_NAME = "combined_corpus.jsonl"


def main() -> int:
    by_src_cat: dict[str, Counter] = defaultdict(Counter)

    for f in sorted(RAW_DIR.glob("*.jsonl")):
        if "smoke" in f.name or f.name == COMBINED_NAME:
            continue
        for line in f.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            by_src_cat[f.stem][r.get("category", "?")] += 1

    if not by_src_cat:
        print("No source JSONLs found in data/raw/")
        return 0

    cats = sorted({c for d in by_src_cat.values() for c in d})
    srcs = sorted(by_src_cat)
    label_w = max(len(s) for s in (*srcs, *cats, "TOTAL")) + 2
    col_w = max(8, max(len(c) for c in (*cats, "TOTAL")) + 2)

    header = " " * label_w + "".join(f"{c:>{col_w}}" for c in cats) + f"{'TOTAL':>{col_w}}"
    print(header)
    print("-" * len(header))

    col_totals: Counter = Counter()
    for s in srcs:
        row = by_src_cat[s]
        line = f"{s:<{label_w}}" + "".join(f"{row[c]:>{col_w}}" for c in cats)
        line += f"{sum(row.values()):>{col_w}}"
        print(line)
        col_totals.update(row)

    print("-" * len(header))
    line = f"{'TOTAL':<{label_w}}" + "".join(f"{col_totals[c]:>{col_w}}" for c in cats)
    line += f"{sum(col_totals.values()):>{col_w}}"
    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
