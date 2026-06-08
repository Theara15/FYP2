"""Tokenize, fine-tune, and evaluate per corpus (IMPLEMENTATION_GUIDE Part 2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoTokenizer

from training.classifier import TransformerClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_SPECS: list[tuple[str, str, int | None]] = [
    ("bert", "bert-base-uncased", None),
    ("distilbert", "distilbert-base-uncased", 3),
    ("roberta", "roberta-base", 9),
    ("electra", "google/electra-base-discriminator", 9),
]


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_label_meta(splits_dir: Path) -> tuple[list[str], dict[str, int]]:
    with (splits_dir / "label2id.json").open(encoding="utf-8") as f:
        meta = json.load(f)
    labels: list[str] = list(meta["labels"])
    label2id: dict[str, int] = {str(k): int(v) for k, v in meta["label2id"].items()}
    return labels, label2id


def _load_split_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def tokenize_split(
    model_key: str,
    hf_name: str,
    splits_dir: Path,
    split: str,
    token_out_dir: Path,
    labels: list[str],
    label2id: dict[str, int],
    max_length: int = 512,
) -> Path:
    tok = AutoTokenizer.from_pretrained(hf_name)
    records = _load_split_jsonl(splits_dir / f"{split}.jsonl")
    texts = [r["body"] for r in records]
    y = [label2id[str(r["category"])] for r in records]
    enc = tok(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    token_out_dir.mkdir(parents=True, exist_ok=True)
    out_path = token_out_dir / f"{model_key}_{split}.pt"
    torch.save(
        {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor(y, dtype=torch.long),
        },
        out_path,
    )
    return out_path


def tokenize_all_for_corpus(
    splits_dir: Path,
    token_out_dir: Path,
    labels: list[str],
    label2id: dict[str, int],
) -> None:
    for model_key, hf_name, _ in MODEL_SPECS:
        for split in ("train", "val", "test"):
            tokenize_split(
                model_key,
                hf_name,
                splits_dir,
                split,
                token_out_dir,
                labels,
                label2id,
            )


def _load_tensor_split(token_out_dir: Path, model_key: str, split: str) -> TensorDataset:
    path = token_out_dir / f"{model_key}_{split}.pt"
    try:
        d = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        d = torch.load(path, map_location="cpu")
    return TensorDataset(d["input_ids"], d["attention_mask"], d["labels"])


def train_one(
    model_key: str,
    hf_name: str,
    freeze_until: int | None,
    token_out_dir: Path,
    ckpt_dir: Path,
    num_classes: int,
    *,
    epochs: int = 8,
    train_bs: int = 8,
    eval_bs: int = 32,
    lr: float = 1e-5,
) -> float:
    device = _device()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model = TransformerClassifier(hf_name, freeze_until, num_classes=num_classes).to(device)
    train_ds = _load_tensor_split(token_out_dir, model_key, "train")
    val_ds = _load_tensor_split(token_out_dir, model_key, "val")
    train_dl = DataLoader(train_ds, batch_size=train_bs, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=eval_bs, shuffle=False)
    optim = AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    loss_fn = nn.NLLLoss()
    best_f1 = -1.0
    best_path = ckpt_dir / f"{model_key}_best.pt"

    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_dl, desc=f"{model_key} train e{epoch+1}/{epochs}", leave=False)
        for ids, mask, y in pbar:
            ids = ids.to(device)
            mask = mask.to(device)
            y = y.to(device)
            optim.zero_grad()
            logp = model(ids, mask)
            loss_fn(logp, y).backward()
            optim.step()

        model.eval()
        preds: list[int] = []
        gold: list[int] = []
        with torch.no_grad():
            for ids, mask, y in val_dl:
                logp = model(ids.to(device), mask.to(device))
                preds.extend(logp.argmax(-1).cpu().tolist())
                gold.extend(y.tolist())
        f1 = float(f1_score(gold, preds, average="macro"))
        print(f"[{model_key}] epoch {epoch + 1}: val macro-F1 = {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), best_path)
    return best_f1


def evaluate_one(
    model_key: str,
    hf_name: str,
    freeze_until: int | None,
    token_out_dir: Path,
    ckpt_dir: Path,
    eval_dir: Path,
    labels: list[str],
    num_classes: int,
    *,
    eval_bs: int = 32,
) -> dict:
    device = _device()
    best_path = ckpt_dir / f"{model_key}_best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(best_path)
    model = TransformerClassifier(hf_name, freeze_until, num_classes=num_classes).to(device)
    try:
        state = torch.load(best_path, map_location=device, weights_only=False)
    except TypeError:
        state = torch.load(best_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    test_ds = _load_tensor_split(token_out_dir, model_key, "test")
    test_dl = DataLoader(test_ds, batch_size=eval_bs, shuffle=False)
    preds: list[int] = []
    gold: list[int] = []
    with torch.no_grad():
        for ids, mask, y in test_dl:
            logp = model(ids.to(device), mask.to(device))
            preds.extend(logp.argmax(-1).cpu().tolist())
            gold.extend(y.tolist())
    report = classification_report(
        gold, preds, labels=list(range(len(labels))), target_names=labels, digits=4, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(gold, preds, labels=list(range(len(labels)))).tolist()
    eval_dir.mkdir(parents=True, exist_ok=True)
    out = {"report": report, "confusion_matrix": cm, "model_key": model_key}
    out_path = eval_dir / f"{model_key}_report.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def train_and_evaluate_corpus(
    corpus_id: str,
    splits_dir: Path,
    token_out_dir: Path,
    ckpt_dir: Path,
    eval_dir: Path,
    *,
    epochs: int = 8,
    skip_tokenize: bool = False,
    skip_train: bool = False,
) -> None:
    labels, label2id = load_label_meta(splits_dir)
    num_classes = len(labels)
    if not skip_tokenize:
        print(f"[{corpus_id}] tokenizing → {token_out_dir}")
        tokenize_all_for_corpus(splits_dir, token_out_dir, labels, label2id)
    if not skip_train:
        for model_key, hf_name, freeze_until in MODEL_SPECS:
            print(f"[{corpus_id}] training {model_key} …")
            train_one(
                model_key,
                hf_name,
                freeze_until,
                token_out_dir,
                ckpt_dir,
                num_classes,
                epochs=epochs,
            )
    for model_key, hf_name, freeze_until in MODEL_SPECS:
        print(f"[{corpus_id}] evaluating {model_key} …")
        evaluate_one(
            model_key,
            hf_name,
            freeze_until,
            token_out_dir,
            ckpt_dir,
            eval_dir,
            labels,
            num_classes,
        )
