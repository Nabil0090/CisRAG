import pandas as pd

from cisrag.utils.config import load_all

cfg = load_all()
test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")


def classification_correct(row):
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


def gene_matches(row):
    if pd.isna(row["gene"]):
        return False
    return str(row["expected_gene"]).lower() in str(row["gene"]).lower()


def gene_abstained(row):
    if pd.isna(row["gene"]):
        return True
    return "unknown" in str(row["gene"]).lower()


def motif_correct(row):
    expected = str(row["expected_motif"])
    actual = str(row["motif"]) if pd.notna(row["motif"]) else ""
    if expected.lower() == "none":
        return "unknown" in actual.lower() or "none" in actual.lower()
    return expected.lower() in actual.lower()


def score(results_path, label):
    res = pd.read_csv(results_path)
    df = test.merge(res, on="id", suffixes=("_truth", ""))

    out = {"label": label, "n": len(df)}

    cls_rows = df[df["is_promoter"].notna() | df["is_enhancer"].notna()].copy()
    cls_rows["correct"] = cls_rows.apply(classification_correct, axis=1)
    out["classification_acc_overall"] = cls_rows["correct"].mean()
    for t in ["A", "C-1", "C-2"]:
        sub = cls_rows[cls_rows["type"] == t]
        out[f"classification_acc_{t}"] = sub["correct"].mean() if len(sub) else None

    gene_rows = df[df["type"].isin(["B", "C-1"])].copy()
    known = gene_rows[gene_rows["expected_gene"].notna()]
    unseen = gene_rows[gene_rows["expected_gene"].isna()]
    out["gene_acc_known"] = known.apply(gene_matches, axis=1).mean() if len(known) else None
    out["abstention_acc_unseen"] = unseen.apply(gene_abstained, axis=1).mean() if len(unseen) else None

    motif_rows = df[df["type"] == "C-2"].copy()
    out["motif_acc"] = motif_rows.apply(motif_correct, axis=1).mean() if len(motif_rows) else None

    df["n_sources"] = df["capabilities_used"].fillna("").apply(lambda s: len([c for c in s.split(",") if c]))
    out["avg_calls_overall"] = df["n_sources"].mean()

    seq_types = df[df["type"].isin(["A", "C-1", "C-2"])]
    out["avg_calls_seq_types_only"] = seq_types["n_sources"].mean()

    return out


b4 = score(cfg["paths"]["results"] + "/b4/qwen_results.csv", "B4 (always query)")
b6 = score(cfg["paths"]["results"] + "/b6/qwen_results.csv", "B6 (adaptive routing)")

print(f"\n{'metric':<32}{'B4':>18}{'B6':>18}{'delta (B6-B4)':>18}")
print("-" * 86)

metrics = [
    ("n", "n items"),
    ("classification_acc_overall", "classification acc (overall)"),
    ("classification_acc_A", "  Type A"),
    ("classification_acc_C-1", "  Type C-1"),
    ("classification_acc_C-2", "  Type C-2"),
    ("gene_acc_known", "gene acc (known genes)"),
    ("abstention_acc_unseen", "abstention acc (unseen genes)"),
    ("motif_acc", "motif accuracy"),
    ("avg_calls_overall", "avg calls/query (ALL types)"),
    ("avg_calls_seq_types_only", "avg calls/query (A, C-1, C-2 only)"),
]

for key, name in metrics:
    v4, v6 = b4.get(key), b6.get(key)
    if v4 is None or v6 is None:
        continue
    if key == "n":
        print(f"{name:<32}{v4:>18.0f}{v6:>18.0f}{'':>18}")
    else:
        delta = v6 - v4
        print(f"{name:<32}{v4:>18.1%}{v6:>18.1%}{delta:>+17.1%}" if key != "avg_calls_overall" and key != "avg_calls_seq_types_only"
              else f"{name:<32}{v4:>18.2f}{v6:>18.2f}{delta:>+18.2f}")

print()
print("If B6's accuracy is >= B4's while avg_calls_seq_types_only is meaningfully")
print("lower, adaptive routing is earning its place — same or better accuracy for")
print("less compute. If B4 clearly outperforms B6 on accuracy, routing is costing")
print("something and that needs to be reported honestly, not hidden.")
