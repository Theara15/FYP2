"""Stratified 70/15/15 split + train-only undersampling (IMPLEMENTATION_GUIDE §2.2).

Writes ``train.jsonl``, ``val.jsonl``, ``test.jsonl`` plus ``label2id.json`` under
the chosen output directory. Applies :func:`preprocessing.clean.preprocess` to
``title`` and ``body`` so tokenization matches the thesis preprocessing pipeline.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split

from preprocessing.clean import preprocess


def load_jsonl(path: Path) -> list[dict]:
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


def stratified_split_balanced_train(
    records: list[dict],
    *,
    random_state: int = 42,
) -> tuple[list[dict], list[dict], list[dict], list[str]]:
    """Return ``(train_balanced, val, test), label_names`` (sorted label list)."""
    rng = random.Random(random_state)
    labels = [str(r["category"]) for r in records]
    label_names = sorted(set(labels))

    train, rest, y_train, y_rest = train_test_split(
        records,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=random_state,
    )
    val, test, _, _ = train_test_split(
        rest,
        y_rest,
        test_size=0.50,
        stratify=y_rest,
        random_state=random_state,
    )

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in train:
        by_cat[str(r["category"])].append(r)
    floor = min(len(v) for v in by_cat.values())
    train_balanced: list[dict] = []
    for cat in sorted(by_cat.keys()):
        items = by_cat[cat][:]
        rng.shuffle(items)
        train_balanced.extend(items[:floor])
    rng.shuffle(train_balanced)

    def _apply_clean(rs: list[dict]) -> list[dict]:
        out: list[dict] = []
        for r in rs:
            r = dict(r)
            r["body"] = preprocess(r.get("body", ""))
            r["title"] = preprocess(r.get("title", ""))
            out.append(r)
        return out

    return (
        _apply_clean(train_balanced),
        _apply_clean(val),
        _apply_clean(test),
        label_names,
    )


def make_splits(
    input_path: Path,
    output_dir: Path,
    *,
    random_state: int = 42,
) -> dict:
    """Create train/val/test JSONL and ``label2id.json`` under ``output_dir``."""
    records = load_jsonl(input_path)
    if not records:
        raise ValueError(f"No records in {input_path}")

    train, val, test, label_names = stratified_split_balanced_train(
        records, random_state=random_state
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "train.jsonl", train)
    write_jsonl(output_dir / "val.jsonl", val)
    write_jsonl(output_dir / "test.jsonl", test)
    label2id = {l: i for i, l in enumerate(label_names)}
    meta = {
        "label2id": label2id,
        "labels": label_names,
        "source_corpus": str(input_path),
        "random_state": random_state,
        "counts": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
        },
    }
    with (output_dir / "label2id.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


def _main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Input JSONL corpus")
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for train/val/test.jsonl and label2id.json",
    )
    p.add_argument("--random-state", type=int, default=42)
    args = p.parse_args()
    meta = make_splits(args.input, args.output_dir, random_state=args.random_state)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    _main()
