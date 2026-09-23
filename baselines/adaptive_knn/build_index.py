from pathlib import Path

import faiss
import numpy as np
from genomic_benchmarks.loc2seq import download_dataset
from sklearn.model_selection import train_test_split

from baselines.adaptive_knn.classifier import hybrid_vector
from cisrag.utils.config import load_all
from cisrag.utils.logging import get_logger

log = get_logger("build_datta_index")
OUT_DIR = Path("baselines/adaptive_knn/indices")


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


def build_one(dataset_name, seed, out_prefix):
    train_full, train_lab_full = load_split(dataset_name, "train")

    train_seq, _val_seq, train_lab, _val_lab = train_test_split(
        train_full, train_lab_full, test_size=0.15, random_state=seed, stratify=train_lab_full,
    )

    log.info("%s: indexing %d/%d train sequences (same split Omni-DNA trained on)",
              dataset_name, len(train_seq), len(train_full))

    vectors = np.stack([hybrid_vector(seq) for seq in train_seq])
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(OUT_DIR / f"{out_prefix}.index"))
    np.save(OUT_DIR / f"{out_prefix}_labels.npy", np.array(train_lab, dtype="int64"))
    log.info("saved %s.index (%d vectors, dim=%d)", out_prefix, index.ntotal, vectors.shape[1])


if __name__ == "__main__":
    cfg = load_all()
    seed = cfg["project"]["seed"]
    build_one("human_nontata_promoters", seed, "promoter")
    build_one("human_enhancers_cohn", seed, "enhancer")