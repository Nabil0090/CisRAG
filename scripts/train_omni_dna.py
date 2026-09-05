from collections import Counter
from pathlib import Path

import numpy as np
import sklearn.metrics
import torch
from genomic_benchmarks.loc2seq import download_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from cisrag.utils.config import load_all
from cisrag.utils.logging import get_logger

log = get_logger("train_omni_dna")


class GenomicDataset(Dataset):
    def __init__(self, sequences, labels, tokenizer, max_length):
        self.sequences = sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.sequences[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def load_split(dataset_name, split):
    dataset_path = download_dataset(dataset_name)
    sequences, labels = [], []
    split_path = Path(dataset_path) / split
    class_dirs = sorted([d for d in split_path.iterdir() if d.is_dir()])
    for label_idx, class_dir in enumerate(class_dirs):
        for seq_file in class_dir.glob("*.txt"):
            with open(seq_file) as f:
                sequences.append(f.read().strip())
                labels.append(label_idx)
    return sequences, labels


def calculate_metrics(predictions, labels):
    return {
        "accuracy": sklearn.metrics.accuracy_score(labels, predictions),
        "f1": sklearn.metrics.f1_score(labels, predictions, average="macro", zero_division=0),
        "matthews_correlation": sklearn.metrics.matthews_corrcoef(labels, predictions),
        "precision": sklearn.metrics.precision_score(
            labels, predictions, average="macro", zero_division=0
        ),
        "recall": sklearn.metrics.recall_score(
            labels, predictions, average="macro", zero_division=0
        ),
    }


def preprocess_logits(logits, _):
    if isinstance(logits, tuple):
        logits = logits[0]
    if logits.ndim == 3:
        logits = logits.reshape(-1, logits.shape[-1])
    return torch.argmax(logits, dim=-1)


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    mask = labels != -100
    return calculate_metrics(predictions[mask], labels[mask])


def log_distribution(name, labels, class_names):
    counts = Counter(labels)
    total = len(labels)
    parts = [
        f"{class_names[i]}={counts.get(i, 0)} ({counts.get(i, 0) / total:.1%})"
        for i in range(len(class_names))
    ]
    log.info("%s (n=%d): %s", name, total, " | ".join(parts))


def report_confusion(trainer, test_ds, test_labels, class_names):
    preds = trainer.predict(test_ds).predictions
    if preds.ndim > 1:
        preds = np.argmax(preds, axis=-1)
    cm = sklearn.metrics.confusion_matrix(
        test_labels, preds, labels=list(range(len(class_names)))
    )
    log.info("confusion matrix (rows=true, cols=pred) %s", class_names)
    for i, row in enumerate(cm):
        log.info("%-14s %s", class_names[i], row.tolist())


def train_classifier(dataset_name, class_names, mcfg, seed, output_dir):
    log.info("=" * 60)
    log.info("training: %s -> %s", dataset_name, output_dir)
    log.info("=" * 60)

    set_seed(seed)

    train_full, train_lab_full = load_split(dataset_name, "train")
    test_seq, test_lab = load_split(dataset_name, "test")

    train_seq, val_seq, train_lab, val_lab = train_test_split(
        train_full,
        train_lab_full,
        test_size=0.15,
        random_state=seed,
        stratify=train_lab_full,
    )

    log_distribution("train", train_lab, class_names)
    log_distribution("val", val_lab, class_names)
    log_distribution("test", test_lab, class_names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device: %s", device)

    tokenizer = AutoTokenizer.from_pretrained(mcfg["base_model"], trust_remote_code=True)
    tokenizer.model_max_length = mcfg["max_length"]

    model = AutoModelForSequenceClassification.from_pretrained(
        mcfg["base_model"],
        num_labels=len(class_names),
        trust_remote_code=True,
    ).to(device)

    model._tied_weights_keys = ["word_embeddings.weight", "model.transformer.wte.weight"]
    model.config.id2label = dict(enumerate(class_names))
    model.config.label2id = {n: i for i, n in enumerate(class_names)}

    ml = mcfg["max_length"]
    train_ds = GenomicDataset(train_seq, train_lab, tokenizer, ml)
    val_ds = GenomicDataset(val_seq, val_lab, tokenizer, ml)
    test_ds = GenomicDataset(test_seq, test_lab, tokenizer, ml)

    args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=mcfg["learning_rate"],
        per_device_train_batch_size=mcfg["batch_size"],
        per_device_eval_batch_size=mcfg["batch_size"] * 2,
        num_train_epochs=mcfg["num_epochs"],
        eval_strategy="epoch",
        save_strategy="epoch",
        max_grad_norm=1.0,
        metric_for_best_model="matthews_correlation",
        greater_is_better=True,
        save_total_limit=2,
        load_best_model_at_end=True,
        save_safetensors=True,
        logging_steps=50,
        seed=seed,
        data_seed=seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    test_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")

    log.info("held-out test: %s", dataset_name)
    for k, v in test_metrics.items():
        if isinstance(v, float):
            log.info("  %s: %.4f", k, v)

    report_confusion(trainer, test_ds, test_lab, class_names)

    del model, trainer
    torch.cuda.empty_cache()

    return test_metrics


def train(cfg):
    mcfg = cfg["model"]
    seed = cfg["project"]["seed"]

    promoter = train_classifier(
        dataset_name="human_nontata_promoters",
        class_names=["non_promoter", "promoter"],
        mcfg=mcfg,
        seed=seed,
        output_dir=mcfg["promoter_checkpoint"],
    )

    enhancer = train_classifier(
        dataset_name="human_enhancers_cohn",
        class_names=["non_enhancer", "enhancer"],
        mcfg=mcfg,
        seed=seed,
        output_dir=mcfg["enhancer_checkpoint"],
    )

    log.info("=" * 60)
    log.info("SUMMARY")
    log.info("promoter  acc=%.4f  mcc=%.4f", promoter["test_accuracy"], promoter["test_matthews_correlation"])
    log.info("enhancer  acc=%.4f  mcc=%.4f", enhancer["test_accuracy"], enhancer["test_matthews_correlation"])
    log.info("=" * 60)

    return promoter, enhancer


if __name__ == "__main__":
    train(load_all())