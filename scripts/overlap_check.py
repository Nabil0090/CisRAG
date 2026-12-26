from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from genomic_benchmarks.loc2seq.loc2seq import CACHE_PATH

from cisrag.utils.config import load_all

T2 = 0.93
KMERS = {"".join(p): i for i, p in enumerate(product("ACGT", repeat=4))}


def load_split(name, split):
    root = Path(CACHE_PATH) / name / split
    if not root.exists():
        raise SystemExit(f"missing {root}: download {name}_v0.zip from zenodo.org/records/16605299 and unzip it into {CACHE_PATH}")
    print(f"{name}/{split}: reading {root}")
    return [f.read_text().strip().upper() for d in sorted(root.iterdir()) if d.is_dir() for f in d.glob("*.txt")]


def embed(seqs):
    out = np.zeros((len(seqs), 256), dtype=np.float32)
    for r, s in enumerate(seqs):
        for i in range(len(s) - 3):
            j = KMERS.get(s[i:i + 4])
            if j is not None:
                out[r, j] += 1
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1, n)


def best_sim(query, ref):
    q, r = embed(query), embed(ref)
    return np.concatenate([(q[i:i + 512] @ r.T).max(1) for i in range(0, len(q), 512)])


RAW = {"pro": "promoter", "enh": "enhancer", "nei": "neither", "dual": "dual"}


def paper_correct(row, cls):
    cls = RAW.get(str(cls).lower(), str(cls).lower())
    if pd.notna(row["is_promoter"]):
        return cls in ("promoter", "dual") if row["is_promoter"] == 1 else cls not in ("promoter", "dual")
    return cls in ("enhancer", "dual") if row["is_enhancer"] == 1 else cls not in ("enhancer", "dual")


def effect(seq, results_dir):
    print("\n=== Classification accuracy with and without the exact training copies ===")
    for model in ["qwen", "llama"]:
        path = results_dir / "b6" / f"{model}_results.csv"
        if not path.exists():
            print(f"{model}: missing {path}")
            continue
        res = pd.read_csv(path)[["id", "classification", "seqcls_raw_label"]]
        d = seq.merge(res, on="id")
        for col, name in [("seqcls_raw_label", "classifier alone"), ("classification", f"CisRAG ({model})")]:
            ok = pd.Series([paper_correct(r, r[col]) for _, r in d.iterrows()], index=d.index)
            for scope, part in [("C-1+C-2", d["type"].isin(["C-1", "C-2"])), ("all 1,102", d["type"].notna())]:
                keep = part & ~d["exact_in_train"]
                print(f"{name:18s} {scope:9s}  with: {100 * ok[part].mean():5.1f}%  "
                      f"without: {100 * ok[keep].mean():5.1f}%  (n={part.sum()} -> {keep.sum()})")


def main():
    cfg = load_all()
    eval_dir = Path(cfg["paths"]["data_eval"])
    test = pd.read_csv(eval_dir / "test.csv")
    val = pd.read_csv(eval_dir / "val.csv")
    kb = pd.read_csv(Path(cfg["paths"]["vectorstore"]) / "kb_metadata.csv")

    train = load_split("human_nontata_promoters", "train") + load_split("human_enhancers_cohn", "train")
    train_set = set(train)
    print(f"classifier training sequences: {len(train)}\n")

    seq = test[test["type"].isin(["A", "C-1", "C-2"])].copy()
    seq["sequence"] = seq["sequence"].astype(str).str.upper()
    seq["exact_in_train"] = seq["sequence"].isin(train_set)
    seq["sim_train"] = best_sim(seq["sequence"].tolist(), train)
    seq["near_in_train"] = seq["sim_train"] >= T2
    seq["exact_in_val"] = seq["sequence"].isin(set(val["sequence"].astype(str).str.upper()))

    print("=== Test sequences vs classifier training data and calibration set ===")
    print(seq.groupby("type").agg(
        n=("sequence", "size"),
        exact_in_train=("exact_in_train", "sum"),
        near_in_train=("near_in_train", "sum"),
        exact_in_val=("exact_in_val", "sum"),
    ).to_string(), "\n")

    kb_genes = set(kb["gene"].astype(str))
    gq = test[test["type"].isin(["B", "C-1"])]
    print("=== Gene questions ===")
    for t in ["B", "C-1"]:
        g = gq[gq["type"] == t]
        known = g[g["expected_gene"].notna()]
        absent = g[g["expected_gene"].isna()]
        print(f"Type {t}: indexed-gene questions {len(known)} "
              f"(gene in KB: {known['expected_gene'].astype(str).isin(kb_genes).sum()}), "
              f"held-out-gene questions {len(absent)}")

    effect(seq, Path(cfg["paths"]["results"]))

    vb = set(val.loc[val["type"] == "B", "question"])
    print(f"\nType B questions repeated between calibration and test: {gq[gq['type'] == 'B']['question'].isin(vb).sum()}")


if __name__ == "__main__":
    main()