"""Append the translated Kohsantepheap dataset to ``data/cleaned/corpus_cleaned.jsonl``.

Kohsantepheap publishes in Khmer. After running
``scripts/translate_kohsantepheap.sh`` the translation checkpoint file carries
both the original Khmer fields and English mirrors::

    title     -> Khmer headline
    body      -> Khmer article body
    title_en  -> English machine translation of ``title``
    body_en   -> English machine translation of ``body``
    language  -> "km"

The cleaned corpus that feeds Part 2 of the implementation guide only stores
English text in the standard ``title`` / ``body`` fields. This script bridges
the two formats by:

  1. Reading the translation checkpoint JSONL.
  2. Substituting ``title <- title_en`` and ``body <- body_en`` (and dropping
     the ``*_en`` / ``language`` helper fields).
  3. Running each record through ``preprocessing.clean.preprocess`` — the
     single source of truth for the three-step cleaning pipeline from
     IMPLEMENTATION_GUIDE §2.1.
  4. Dropping records whose cleaned body falls below ``--min-words`` (default
     50, identical to ``preprocessing.clean.clean_corpus``).
  5. Skipping URLs that already exist in the cleaned corpus so the script is
     idempotent on re-runs.
  6. Appending the survivors to ``data/cleaned/corpus_cleaned.jsonl``.

Usage::

    python -m scripts.add_kohsantepheap_to_cleaned

Optional flags::

    python -m scripts.add_kohsantepheap_to_cleaned \
        --input data/raw/kohsantepheap.jsonl.translate_checkpoint.jsonl \
        --output data/cleaned/corpus_cleaned.jsonl \
        --min-words 50
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from preprocessing.clean import preprocess


def _load_existing_urls(output_path: Path) -> set[str]:
    """Snapshot URLs already in the cleaned corpus to keep this idempotent."""
    urls: set[str] = set()
    if not output_path.exists():
        return urls
    with output_path.open(encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            url = r.get("url")
            if url:
                urls.add(url)
    return urls


def add_kohsantepheap(
    input_path: Path,
    output_path: Path,
    min_words: int = 50,
) -> dict:
    """Append cleaned, translated Kohsantepheap records to the cleaned corpus."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_urls = _load_existing_urls(output_path)

    kept = 0
    dropped: Counter[str] = Counter()
    by_category: Counter[str] = Counter()

    with input_path.open(encoding="utf-8") as fin, output_path.open(
        "a", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            url = r.get("url")
            if not url:
                dropped["missing_url"] += 1
                continue
            if url in existing_urls:
                dropped["duplicate_url"] += 1
                continue
            body_en = r.get("body_en") or ""
            title_en = r.get("title_en") or ""
            if not body_en.strip():
                dropped["missing_translation"] += 1
                continue
            if not r.get("category"):
                dropped["missing_category"] += 1
                continue

            body_clean = preprocess(body_en)
            title_clean = preprocess(title_en)
            if len(body_clean.split()) < min_words:
                dropped["too_short_after_clean"] += 1
                continue

            cleaned = {
                "source": r.get("source"),
                "url": url,
                "title": title_clean,
                "body": body_clean,
                "category": r.get("category"),
                "date": r.get("date"),
                "scraped_at": r.get("scraped_at"),
            }
            fout.write(json.dumps(cleaned, ensure_ascii=False) + "\n")
            existing_urls.add(url)
            kept += 1
            by_category[cleaned["category"] or "<missing>"] += 1

    return {
        "kept": kept,
        "dropped": dict(dropped),
        "by_category": dict(by_category),
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/kohsantepheap.jsonl.translate_checkpoint.jsonl"),
        help="Translated Kohsantepheap checkpoint JSONL (output of scripts/translate_kohsantepheap.sh)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/cleaned/corpus_cleaned.jsonl"),
        help="Cleaned corpus to append to",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=50,
        help="Minimum cleaned-body word count (kept aligned with preprocessing.clean)",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(
            f"Input file not found: {args.input}\n"
            "Run scripts/translate_kohsantepheap.sh first to produce the "
            "translation checkpoint."
        )

    stats = add_kohsantepheap(args.input, args.output, min_words=args.min_words)
    print(f"Appended to: {args.output}")
    print(f"Kept:    {stats['kept']}")
    print(f"Dropped: {stats['dropped']}")
    print(f"By category: {stats['by_category']}")


if __name__ == "__main__":
    _main()
