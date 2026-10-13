import numpy as np
import pandas as pd
from itertools import product

KB_PATH = r"E:\CisRAG\data\vectorstore\kb_metadata.csv"
TEST_PATH = r"E:\CisRAG\data\eval\test.csv"
T2 = 0.95

KMERS = ["".join(p) for p in product("ACGT", repeat=4)]
IDX = {k: i for i, k in enumerate(KMERS)}


def embed(seq):
    seq = str(seq).upper()
    v = np.zeros(256, dtype=np.float32)
    for i in range(len(seq) - 3):
        j = IDX.get(seq[i:i + 4])
        if j is not None:
            v[j] += 1
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def flag(x):
    return str(x).strip().lower() in {"1", "1.0", "true", "yes"}


kb = pd.read_csv(KB_PATH)
test = pd.read_csv(TEST_PATH)

has_seq = test["sequence"].notna() & (test["sequence"].astype(str).str.len() > 10)
seq_q = test[has_seq].copy()
print(f"KB rows: {len(kb)} | test rows: {len(test)} | test rows with a sequence: {len(seq_q)}\n")

kb_seq = kb["sequence"].astype(str).str.upper()
seq_q["exact_copy"] = seq_q["sequence"].astype(str).str.upper().isin(set(kb_seq))

K = np.stack([embed(s) for s in kb_seq])
T = np.stack([embed(s) for s in seq_q["sequence"]])

best_sim, best_idx = [], []
for start in range(0, len(T), 256):
    sims = T[start:start + 256] @ K.T
    best_idx.extend(sims.argmax(1))
    best_sim.extend(sims.max(1))

seq_q["best_sim"] = np.round(best_sim, 4)
seq_q["near_copy"] = seq_q["best_sim"] >= T2
seq_q["kb_gene"] = kb["gene"].values[best_idx]
seq_q["kb_type"] = kb["type"].astype(str).str.lower().values[best_idx]

pro = seq_q["is_promoter"].map(flag)
enh = seq_q["is_enhancer"].map(flag)
type_matches = ((seq_q["kb_type"] == "promoter") & pro) | ((seq_q["kb_type"] == "enhancer") & enh)
seq_q["gives_class"] = seq_q["near_copy"] & type_matches

gene_known = seq_q["expected_gene"].notna() & (seq_q["expected_gene"].astype(str).str.lower() != "nan")
seq_q["gives_gene"] = seq_q["near_copy"] & gene_known & (seq_q["kb_gene"].astype(str) == seq_q["expected_gene"].astype(str))

kb_genes = set(kb["gene"].astype(str))
seq_q["gene_indexed"] = np.where(
    ~gene_known, "no gene asked",
    np.where(seq_q["expected_gene"].astype(str).isin(kb_genes), "indexed", "not indexed"),
)


def summarize(df, by):
    return df.groupby(by).agg(
        n=("exact_copy", "size"),
        exact_copy_pct=("exact_copy", lambda x: 100 * x.mean()),
        near_copy_pct=("near_copy", lambda x: 100 * x.mean()),
        gives_class_pct=("gives_class", lambda x: 100 * x.mean()),
        gives_gene_pct=("gives_gene", lambda x: 100 * x.mean()),
        median_sim=("best_sim", "median"),
    ).round(1)


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print("=== By question type ===")
print(summarize(seq_q, "type"), "\n")
print("=== By question type and gene status ===")
print(summarize(seq_q, ["type", "gene_indexed"]), "\n")
print("=== By gold_source ===")
print(summarize(seq_q, "gold_source"), "\n")

seq_q.drop(columns=["question"], errors="ignore").to_csv("leak_report.csv", index=False)
print("Row-level details saved to leak_report.csv")