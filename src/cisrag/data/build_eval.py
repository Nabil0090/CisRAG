import random
from pathlib import Path

import pandas as pd
from genomic_benchmarks.loc2seq import download_dataset
from pandas import test

from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.utils.logging import get_logger

log = get_logger("build_eval")

TYPE_A_PER_CLASS = 150
TYPE_B_KB_COUNT = 490
TYPE_B_EVAL_COUNT = 210
TYPE_C1_KB_COUNT = 280
TYPE_C1_EVAL_COUNT = 120
TYPE_C2_COUNT = 400
SPLIT_RATIOS = (0.0, 0.2, 0.8)


def load_dataset_split(dataset_name, split):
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


def build_type_a(rng):
    rows = []

    p_seq, p_lab = load_dataset_split("human_nontata_promoters", "test")
    e_seq, e_lab = load_dataset_split("human_enhancers_cohn", "test")

    p_pos = [s for s, l in zip(p_seq, p_lab) if l == 1]
    p_neg = [s for s, l in zip(p_seq, p_lab) if l == 0]
    e_pos = [s for s, l in zip(e_seq, e_lab) if l == 1]
    e_neg = [s for s, l in zip(e_seq, e_lab) if l == 0]

    for pool, is_promoter, is_enhancer in [
        (p_pos, 1, None),
        (p_neg, 0, None),
        (e_pos, None, 1),
        (e_neg, None, 0),
    ]:
        sample = rng.sample(pool, min(TYPE_A_PER_CLASS, len(pool)))
        for seq in sample:
            rows.append(
                {
                    "type": "A",
                    "sequence": seq,
                    "question": "Classify this sequence: promoter, enhancer, or neither?",
                    "is_promoter": is_promoter,
                    "is_enhancer": is_enhancer,
                    "expected_gene": None,
                    "expected_motif": None,
                    "gold_source": "omni_dna",
                }
            )

    return rows


def build_type_b(kb, eval_genes, rng):
    rows = []

    kb_genes_list = kb["gene"].unique().tolist()
    eval_genes_list = eval_genes[~eval_genes["gene"].isin(kb_genes_list)]["gene"].unique().tolist()

    for gene in rng.sample(kb_genes_list, min(TYPE_B_KB_COUNT, len(kb_genes_list))):
        rows.append(
            {
                "type": "B",
                "sequence": None,
                "question": f"What is known about the regulatory role of gene {gene}?",
                "is_promoter": None,
                "is_enhancer": None,
                "expected_gene": gene,
                "expected_motif": None,
                "gold_source": "knowledge_base",
            }
        )

    for gene in rng.sample(eval_genes_list, min(TYPE_B_EVAL_COUNT, len(eval_genes_list))):
        rows.append(
            {
                "type": "B",
                "sequence": None,
                "question": f"What is known about the regulatory role of gene {gene}?",
                "is_promoter": None,
                "is_enhancer": None,
                "expected_gene": None,
                "expected_motif": None,
                "gold_source": "knowledge_base",
            }
        )

    return rows


def build_type_c1(kb, eval_genes, rng):
    rows = []

    kb_sample = kb.sample(min(TYPE_C1_KB_COUNT, len(kb)), random_state=rng.randint(0, 10**6))
    for _, row in kb_sample.iterrows():
        rows.append(
            {
                "type": "C-1",
                "sequence": row["sequence"],
                "question": (
                    "1. Classify this sequence: promoter, enhancer, or neither?\n"
                    "2. Which gene does this region belong to?"
                ),
                "is_promoter": 1 if row["type"] == "promoter" else None,
                "is_enhancer": 1 if row["type"] == "enhancer" else None,
                "expected_gene": row["gene"],
                "expected_motif": None,
                "gold_source": "omni_dna+knowledge_base",
            }
        )

    unseen = eval_genes[~eval_genes["gene"].isin(kb["gene"])]
    unseen_sample = unseen.sample(min(TYPE_C1_EVAL_COUNT, len(unseen)), random_state=rng.randint(0, 10**6))
    for _, row in unseen_sample.iterrows():
        rows.append(
            {
                "type": "C-1",
                "sequence": row["sequence"],
                "question": (
                    "1. Classify this sequence: promoter, enhancer, or neither?\n"
                    "2. Which gene does this region belong to?"
                ),
                "is_promoter": 1 if row["type"] == "promoter" else None,
                "is_enhancer": 1 if row["type"] == "enhancer" else None,
                "expected_gene": None,
                "expected_motif": None,
                "gold_source": "omni_dna+knowledge_base",
            }
        )

    return rows


def build_type_c2(kb, scanner, rng):
    rows = []
    sample = kb.sample(min(TYPE_C2_COUNT, len(kb)), random_state=rng.randint(0, 10**6))

    for i, (_, row) in enumerate(sample.iterrows()):
        result = scanner.scan(row["sequence"])
        hits = result.content

        if hits:
            correct_motif = hits[0]["tf_name"]
            found_names = {h["tf_name"] for h in hits}
        else:
            correct_motif = "None"
            found_names = set()

        distractor_pool = [m.tf_name for m in scanner.motifs if m.tf_name not in found_names]
        distractors = rng.sample(distractor_pool, min(3, len(distractor_pool)))

        options = distractors + ([correct_motif] if correct_motif != "None" else [])
        if correct_motif == "None":
            options.append("None")
        rng.shuffle(options)

        rows.append(
            {
                "type": "C-2",
                "sequence": row["sequence"],
                "question": (
                    "1. Classify this sequence: promoter, enhancer, or neither?\n"
                    f"2. Which TF binding motif is present? Options: {', '.join(options)}"
                ),
                "is_promoter": 1 if row["type"] == "promoter" else None,
                "is_enhancer": 1 if row["type"] == "enhancer" else None,
                "expected_gene": row["gene"],
                "expected_motif": correct_motif,
                "gold_source": "omni_dna+motif_scanner",
            }
        )

        if (i + 1) % 50 == 0:
            log.info("type C-2: %d/%d scanned", i + 1, len(sample))

    return rows


def split_dataset(df, ratios, seed):
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    n = len(df)
    n_val = int(n * ratios[1])
    val = df.iloc[:n_val]
    test = df.iloc[n_val:]
    return None, val, test


def build(cfg):
    seed = cfg["project"]["seed"]
    rng = random.Random(seed)
    paths = cfg["paths"]

    log.info("loading knowledge base and eval genes")
    kb = pd.read_csv(Path(paths["data_processed"]) / "knowledge_base_enriched.csv")
    eval_genes = pd.read_csv(Path(paths["data_processed"]) / "eval_genes.csv")
    kb["summary"] = kb["summary"].fillna("")

    log.info("building Type A")
    rows_a = build_type_a(rng)
    log.info("Type A: %d items", len(rows_a))

    log.info("building Type B")
    rows_b = build_type_b(kb, eval_genes, rng)
    log.info("Type B: %d items", len(rows_b))

    log.info("building Type C-1")
    rows_c1 = build_type_c1(kb, eval_genes, rng)
    log.info("Type C-1: %d items", len(rows_c1))

    log.info("loading motif scanner for Type C-2 ground truth")
    scanner = MotifScannerSource(cfg["retrieval_motif"])

    log.info("building Type C-2")
    rows_c2 = build_type_c2(kb, scanner, rng)
    log.info("Type C-2: %d items", len(rows_c2))

    all_rows = rows_a + rows_b + rows_c1 + rows_c2
    df = pd.DataFrame(all_rows)
    df.insert(0, "id", [f"item_{i:05d}" for i in range(len(df))])

    log.info("total dataset: %d items", len(df))
    log.info("type distribution:\n%s", df["type"].value_counts().to_string())

    _, val, test = split_dataset(df, SPLIT_RATIOS, seed)

    out_dir = Path(paths["data_eval"])
    out_dir.mkdir(parents=True, exist_ok=True)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)

    log.info("saved val.csv (%d), test.csv (%d)", len(val), len(test))

    return df


if __name__ == "__main__":
    from cisrag.utils.config import load_all

    build(load_all())