#!/usr/bin/env python3
"""Split, tokenize, train, and evaluate corpus variants (IMPLEMENTATION_GUIDE Part 2).

Run from the project root::

    python scripts/run_training_pipeline.py

By default trains the original two corpora (no ``environment``; capped 1500).
Use ``--corpora-group no_ksh`` for Koh Santepheap-free variants, or ``all`` for four.

Outputs (per corpus id):
  - ``data/splits/<corpus_id>/`` — train/val/test JSONL + ``label2id.json``
  - ``data/tokenized/<corpus_id>/`` — ``{bert|distilbert|roberta|electra}_{split}.pt``
  - ``models/checkpoints/<corpus_id>/`` — ``*_best.pt``
  - ``models/evaluation/<corpus_id>/`` — ``*_report.json``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.split import make_splits
from training.runner import train_and_evaluate_corpus

CORPORA_DEFAULT: tuple[tuple[str, Path], ...] = (
    (
        "corpus_no_environment",
        ROOT / "data/cleaned/corpus_cleaned_no_environment.jsonl",
    ),
    (
        "corpus_capped1500_even_sources",
        ROOT / "data/cleaned/corpus_cleaned_capped1500_even_sources.jsonl",
    ),
)

CORPORA_NO_KSH: tuple[tuple[str, Path], ...] = (
    (
        "corpus_no_environment_no_kohsantepheap",
        ROOT / "data/cleaned/corpus_cleaned_no_environment_no_kohsantepheap.jsonl",
    ),
    (
        "corpus_capped1500_even_sources_no_kohsantepheap",
        ROOT
        / "data/cleaned/corpus_cleaned_capped1500_even_sources_no_kohsantepheap.jsonl",
    ),
)

_CORPUS_ID_TO_PATH: dict[str, Path] = {
    cid: p for cid, p in (*CORPORA_DEFAULT, *CORPORA_NO_KSH)
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument(
        "--corpora-group",
        choices=("default", "no_ksh", "all"),
        default="default",
        help="Which corpora to train: original two, Koh Santepheap-free two, or all four",
    )
    p.add_argument(
        "--corpus-only",
        choices=sorted(_CORPUS_ID_TO_PATH.keys()),
        default=None,
        help="Process a single corpus id (overrides --corpora-group)",
    )
    p.add_argument("--skip-split", action="store_true")
    p.add_argument("--skip-tokenize", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    args = p.parse_args()

    if args.corpus_only:
        path = _CORPUS_ID_TO_PATH[args.corpus_only]
        selected = ((args.corpus_only, path),)
    elif args.corpora_group == "default":
        selected = CORPORA_DEFAULT
    elif args.corpora_group == "no_ksh":
        selected = CORPORA_NO_KSH
    else:
        selected = CORPORA_DEFAULT + CORPORA_NO_KSH

    for corpus_id, input_path in selected:
        if not input_path.is_file():
            raise SystemExit(f"Missing corpus file: {input_path}")

        splits_dir = ROOT / "data/splits" / corpus_id
        token_dir = ROOT / "data/tokenized" / corpus_id
        ckpt_dir = ROOT / "models/checkpoints" / corpus_id
        eval_dir = ROOT / "models/evaluation" / corpus_id

        if not args.skip_split:
            print(f"[{corpus_id}] splitting {input_path} → {splits_dir}")
            make_splits(input_path, splits_dir, random_state=args.random_state)

        train_and_evaluate_corpus(
            corpus_id,
            splits_dir,
            token_dir,
            ckpt_dir,
            eval_dir,
            epochs=args.epochs,
            skip_tokenize=args.skip_tokenize,
            skip_train=args.skip_train,
        )
        print(f"[{corpus_id}] done. Checkpoints: {ckpt_dir}")


if __name__ == "__main__":
    main()
