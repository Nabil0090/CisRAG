import json

import numpy as np
import pandas as pd

from baselines.generag.lookup import (
    CALIBRATION_PATH,
    EMBED_MODEL,
    MMR_FETCH_K,
    MMR_K,
    MMR_LAMBDA,
    GeneRAGKnowledgeBase,
)
from cisrag.utils.config import load_all


def main():
    cfg = load_all()
    val = pd.read_csv(cfg["paths"]["data_eval"] + "/val.csv")
    b = val[val["type"] == "B"]
    kb = GeneRAGKnowledgeBase(cfg["retrieval"], tau=0.0)

    rows = []
    for _, r in b.iterrows():
        best = kb.retrieve(r["question"])[0]
        known = pd.notna(r["expected_gene"])
        hit = bool(known) and str(r["expected_gene"]).lower() in str(best["gene"]).lower()
        rows.append({"known": bool(known), "hit": hit, "score": best["score"]})

    df = pd.DataFrame(rows)
    known, unseen = df[df["known"]], df[~df["known"]]
    print(f"val Type B: {len(known)} known genes, {len(unseen)} held-out genes")
    print(f"correct top-1 gene on known genes, no threshold: {known['hit'].mean():.1%}\n")

    print("top-1 similarity (p5 / p25 / p50 / p75 / p95):")
    for name, part in [
        ("known, right gene", known[known["hit"]]),
        ("known, wrong gene", known[~known["hit"]]),
        ("held-out", unseen),
    ]:
        if len(part):
            q = np.percentile(part["score"], [5, 25, 50, 75, 95])
            print(f"  {name:18s} n={len(part):3d}  " + " / ".join(f"{v:.3f}" for v in q))

    sweep = []
    for tau in np.round(np.arange(0.30, 0.95, 0.005), 3):
        gene_acc = ((known["score"] >= tau) & known["hit"]).mean()
        abst_acc = (unseen["score"] < tau).mean()
        sweep.append((tau, gene_acc, abst_acc, (gene_acc + abst_acc) / 2))
    sweep = pd.DataFrame(sweep, columns=["tau", "gene_acc", "abst_acc", "balanced"])

    print("\nthreshold sweep (every 0.05):")
    print(sweep.iloc[::10].to_string(index=False, float_format="%.3f"))

    best = sweep.loc[sweep["balanced"].idxmax()]
    print(f"\nbest tau = {best['tau']:.3f}  gene_acc {best['gene_acc']:.1%}  "
          f"abst_acc {best['abst_acc']:.1%}  balanced {best['balanced']:.1%}")

    CALIBRATION_PATH.write_text(json.dumps({
        "tau": float(best["tau"]),
        "val_gene_acc": float(best["gene_acc"]),
        "val_abst_acc": float(best["abst_acc"]),
        "val_n_known": int(len(known)),
        "val_n_heldout": int(len(unseen)),
        "embed_model": EMBED_MODEL,
        "mmr_k": MMR_K,
        "mmr_fetch_k": MMR_FETCH_K,
        "mmr_lambda": MMR_LAMBDA,
    }, indent=2))
    print(f"saved {CALIBRATION_PATH}")


if __name__ == "__main__":
    main()