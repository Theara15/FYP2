"""Build four cleaned-corpus variants from ``data/cleaned/corpus_cleaned.jsonl``.

1. ``corpus_cleaned_no_environment.jsonl`` — same rows minus ``environment``.
2. ``corpus_cleaned_capped1500_even_sources.jsonl`` — variant 1, then for any
   category with more than 1500 rows, keep 1500 by allocating slots across
   ``source`` values in round-robin order (as even as possible without exceeding
   each outlet's available rows in that category).

3. ``corpus_cleaned_no_environment_no_kohsantepheap.jsonl`` — like (1) but also
   drops rows where ``source`` is ``kohsantepheap``.
4. ``corpus_cleaned_capped1500_even_sources_no_kohsantepheap.jsonl`` — like (2)
   built from (3) (same cap and round-robin across remaining outlets).

The source ``corpus_cleaned.jsonl`` is never modified.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IN = ROOT / "data" / "cleaned" / "corpus_cleaned.jsonl"
OUT_NO_ENV = ROOT / "data" / "cleaned" / "corpus_cleaned_no_environment.jsonl"
OUT_CAPPED = ROOT / "data" / "cleaned" / "corpus_cleaned_capped1500_even_sources.jsonl"
OUT_NO_ENV_NO_KSH = (
    ROOT / "data" / "cleaned" / "corpus_cleaned_no_environment_no_kohsantepheap.jsonl"
)
OUT_CAPPED_NO_KSH = (
    ROOT
    / "data"
    / "cleaned"
    / "corpus_cleaned_capped1500_even_sources_no_kohsantepheap.jsonl"
)
CAP = 1500
DROP_CATEGORY = "environment"
DROP_SOURCE = "kohsantepheap"


def load_records(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def allocate_quotas_round_robin(source_counts: dict[str, int], cap: int) -> dict[str, int]:
    """Split ``cap`` across sources cyclically without exceeding each count."""
    sources = sorted(source_counts.keys())
    targets = {s: 0 for s in sources}
    total = 0
    i = 0
    max_iter = cap * max(len(sources), 1) * 3 + 100
    iterations = 0
    while total < cap and iterations < max_iter:
        iterations += 1
        if all(targets[s] >= source_counts[s] for s in sources):
            break
        s = sources[i % len(sources)]
        i += 1
        if targets[s] < source_counts[s]:
            targets[s] += 1
            total += 1
    return targets


def cap_category_even_sources(
    rows: list[dict], cap: int, rng: random.Random
) -> list[dict]:
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_source[str(r["source"])].append(r)
    counts = {s: len(by_source[s]) for s in by_source}
    total = sum(counts.values())
    if total <= cap:
        return rows
    quotas = allocate_quotas_round_robin(counts, cap)
    out: list[dict] = []
    for s, q in quotas.items():
        pool = by_source[s][:]
        rng.shuffle(pool)
        out.extend(pool[:q])
    return out


def without_kohsantepheap(rows: list[dict]) -> list[dict]:
    return [r for r in rows if str(r.get("source", "")).lower() != DROP_SOURCE]


def build_capped(rows_no_env: list[dict], cap: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows_no_env:
        by_cat[str(r["category"])].append(r)
    out: list[dict] = []
    for cat in sorted(by_cat.keys()):
        chunk = by_cat[cat]
        if len(chunk) <= cap:
            out.extend(chunk)
        else:
            out.extend(cap_category_even_sources(chunk, cap, rng))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_IN, help="Source JSONL")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for capped corpus")
    args = p.parse_args()

    all_rows = load_records(args.input)
    no_env = [r for r in all_rows if str(r.get("category", "")).lower() != DROP_CATEGORY]
    write_jsonl(OUT_NO_ENV, no_env)

    capped = build_capped(no_env, CAP, args.seed)
    write_jsonl(OUT_CAPPED, capped)

    no_env_no_ksh = without_kohsantepheap(no_env)
    write_jsonl(OUT_NO_ENV_NO_KSH, no_env_no_ksh)
    capped_no_ksh = build_capped(no_env_no_ksh, CAP, args.seed)
    write_jsonl(OUT_CAPPED_NO_KSH, capped_no_ksh)

    def brief(rs: list[dict]) -> str:
        c = Counter(str(r["category"]) for r in rs)
        return f"n={len(rs)} by_category={dict(sorted(c.items()))}"

    print(f"Wrote {OUT_NO_ENV.relative_to(ROOT)} — {brief(no_env)}")
    print(f"Wrote {OUT_CAPPED.relative_to(ROOT)} — {brief(capped)}")
    print(f"Wrote {OUT_NO_ENV_NO_KSH.relative_to(ROOT)} — {brief(no_env_no_ksh)}")
    print(f"Wrote {OUT_CAPPED_NO_KSH.relative_to(ROOT)} — {brief(capped_no_ksh)}")


if __name__ == "__main__":
    main()
