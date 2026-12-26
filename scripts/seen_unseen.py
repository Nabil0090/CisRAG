from pathlib import Path

import pandas as pd

from cisrag.utils.config import load_all

SYSTEMS = {
    "SeqCls-Only": "b2",
    "Retrieve-All": "b4",
    "LLM-Router": "b5",
    "CisRAG": "b6",
}


def paper_correct(row):
    cls = str(row["classification"]).lower() if pd.notna(row["classification"]) else ""
    if row["is_promoter"] == 1:
        return cls in ("promoter", "dual")
    if row["is_promoter"] == 0:
        return cls not in ("promoter", "dual")
    if row["is_enhancer"] == 1:
        return cls in ("enhancer", "dual")
    if row["is_enhancer"] == 0:
        return cls not in ("enhancer", "dual")
    return None


def strict_correct(row):
    cls = str(row["classification"]).lower() if pd.notna(row["classification"]) else ""
    p, e = row["is_promoter"], row["is_enhancer"]
    if pd.notna(p) and pd.notna(e):
        gold = {(1, 0): "promoter", (0, 1): "enhancer", (0, 0): "neither", (1, 1): "dual"}[(int(p), int(e))]
        return cls == gold
    if pd.notna(p):
        return cls == "promoter" if p == 1 else cls not in ("promoter", "dual")
    if pd.notna(e):
        return cls == "enhancer" if e == 1 else cls not in ("enhancer", "dual")
    return None


def gene_matches(row):
    return pd.notna(row["gene"]) and str(row["expected_gene"]).lower() in str(row["gene"]).lower()


def gene_abstained(row):
    return pd.isna(row["gene"]) or "unknown" in str(row["gene"]).lower()


def pct(series):
    series = series.dropna()
    return round(100 * series.astype(bool).mean(), 1) if len(series) else None


def main():
    cfg = load_all()
    results = Path(cfg["paths"]["results"])
    t2 = cfg["retrieval"].get("t2_sequence", 0.93)
    test = pd.read_csv(Path(cfg["paths"]["data_eval"]) / "test.csv")

    sim = pd.read_csv(results / "b4" / "qwen_results.csv")[["id", "annlookup_raw_similarity"]]
    test = test.merge(sim, on="id", how="left")
    has_seq = test["type"].isin(["A", "C-1", "C-2"])
    test["group"] = None
    test.loc[has_seq & (test["annlookup_raw_similarity"] >= t2), "group"] = "seen"
    test.loc[has_seq & (test["annlookup_raw_similarity"] < t2), "group"] = "unseen"
    test.loc[(test["type"] == "B") & test["expected_gene"].notna(), "group"] = "seen"
    test.loc[(test["type"] == "B") & test["expected_gene"].isna(), "group"] = "unseen"

    print(f"Seen = the query sequence (or gene) has a knowledge-base match at s >= {t2}; unseen = it does not.\n")
    print(pd.crosstab(test["type"], test["group"]).to_string(), "\n")

    rows = []
    for model in ["qwen", "llama"]:
        for name, folder in SYSTEMS.items():
            path = results / folder / f"{model}_results.csv"
            if not path.exists():
                continue
            res = pd.read_csv(path)
            keep = ["id", "classification", "gene"] + (["seqcls_raw_label"] if "seqcls_raw_label" in res else [])
            d = test.merge(res[keep], on="id")
            for t in ["A", "C-1", "C-2", "B"]:
                for g in ["seen", "unseen"]:
                    x = d[(d["type"] == t) & (d["group"] == g)]
                    if x.empty:
                        continue
                    r = {"model": model, "system": name, "type": t, "group": g, "n": len(x)}
                    if t != "B" and x["classification"].notna().any():
                        r["cls_paper"] = pct(x.apply(paper_correct, axis=1))
                        r["cls_strict"] = pct(x.apply(strict_correct, axis=1))
                    if t in ("B", "C-1") and x["gene"].notna().any() or t in ("B", "C-1") and name != "SeqCls-Only":
                        if g == "seen":
                            r["gene_acc"] = pct(x.apply(gene_matches, axis=1))
                        else:
                            r["abstention"] = pct(x.apply(gene_abstained, axis=1))
                    rows.append(r)
            if name == "CisRAG" and "seqcls_raw_label" in d:
                raw = d.assign(classification=d["seqcls_raw_label"].map(
                    {"pro": "promoter", "enh": "enhancer", "nei": "neither", "dual": "dual"}))
                for t in ["A", "C-1", "C-2"]:
                    for g in ["seen", "unseen"]:
                        x = raw[(raw["type"] == t) & (raw["group"] == g)]
                        if len(x):
                            rows.append({"model": "-", "system": "Classifier alone (raw)", "type": t, "group": g,
                                         "n": len(x), "cls_paper": pct(x.apply(paper_correct, axis=1)),
                                         "cls_strict": pct(x.apply(strict_correct, axis=1))})

    out = pd.DataFrame(rows).drop_duplicates(subset=["model", "system", "type", "group"])
    out_path = results / "seen_unseen.csv"
    out.to_csv(out_path, index=False)
    for t in ["A", "C-1", "C-2", "B"]:
        print(f"=== Type {t} ===")
        print(out[out["type"] == t].drop(columns="type").to_string(index=False), "\n")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
