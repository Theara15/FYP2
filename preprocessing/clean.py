"""Text preprocessing pipeline (IMPLEMENTATION_GUIDE.md §2.1).

The :func:`preprocess` function is the single source of truth for cleaning
article body text before tokenization. The same function is reused at
inference time (see ``app/inference/preprocessor.py`` in Part 3) so that the
deployed dashboard mirrors training exactly.

Run as a script to materialize ``data/cleaned/corpus_cleaned.jsonl`` from
``data/raw/combined_corpus.jsonl``::

    python -m preprocessing.clean

Optional flags::

    python -m preprocessing.clean --input data/raw/combined_corpus.jsonl \\
                                   --output data/cleaned/corpus_cleaned.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import nltk
from nltk.corpus import stopwords


def _ensure_stopwords() -> None:
    """Download the NLTK stop-words corpus on first use."""
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)


_ensure_stopwords()

DOMAIN_STOPS = {"cambodia", "cambodian", "said", "told", "according"}
STOPS = set(stopwords.words("english")) | DOMAIN_STOPS

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+")
NUM_RE = re.compile(r"\d+")
HTML_RE = re.compile(r"<[^>]+>")
SPLIT_RE = re.compile(r"[-/:]")


def preprocess(text: str) -> str:
    """Clean a raw article body into a tokenized, lower-cased string.

    Pipeline (in order):
      1. Lower-case the text
      2. Strip HTML tags, URLs, emails, digits, and ``- / :`` separators
      3. Drop tokens that aren't purely alphabetic or that match the English /
         domain stop-word set

    Lemmatization is intentionally skipped — transformer tokenizers handle
    morphology themselves (see thesis §3.3).
    """
    if not text:
        return ""
    t = text.lower()
    t = HTML_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = EMAIL_RE.sub(" ", t)
    t = NUM_RE.sub(" ", t)
    t = SPLIT_RE.sub(" ", t)
    tokens = [w for w in t.split() if w.isalpha() and w not in STOPS]
    return " ".join(tokens)


def clean_corpus(input_path: Path, output_path: Path, min_words: int = 50) -> dict:
    """Apply :func:`preprocess` to every record in ``input_path``.

    Records whose cleaned body falls below ``min_words`` are dropped (after
    stop-word removal a 100-word raw article often shrinks to ~50 content
    words). Returns a small stats dict for the CLI report.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    dropped = Counter()
    by_category: Counter = Counter()
    with input_path.open(encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            body_clean = preprocess(r.get("body", ""))
            title_clean = preprocess(r.get("title", ""))
            if len(body_clean.split()) < min_words:
                dropped["too_short_after_clean"] += 1
                continue
            r["body"] = body_clean
            r["title"] = title_clean
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            kept += 1
            by_category[r.get("category", "<missing>")] += 1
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
        default=Path("data/raw/combined_corpus.jsonl"),
        help="Combined raw corpus JSONL produced by scripts/build_corpus.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/cleaned/corpus_cleaned.jsonl"),
        help="Where to write the cleaned JSONL",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=50,
        help="Drop articles whose cleaned body has fewer than this many tokens",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(
            f"Input file not found: {args.input}\n"
            "Run `python -m scripts.build_corpus` first to merge per-source "
            "scraper outputs into a combined corpus."
        )

    stats = clean_corpus(args.input, args.output, min_words=args.min_words)
    print(f"Wrote: {args.output}")
    print(f"Kept:  {stats['kept']}")
    print(f"Dropped: {stats['dropped']}")
    print(f"By category: {stats['by_category']}")


if __name__ == "__main__":
    _main()
