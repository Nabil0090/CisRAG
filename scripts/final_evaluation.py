import pandas as pd

from cisrag.utils.config import load_all

cfg = load_all()
test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")

NEVER_HAS_SEQCLS = {"B3"}
NEVER_HAS_ANNLOOKUP = {"B2"}
NEVER_HAS_MOTIFSCAN = {"B2", "B3"}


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


def n_sources_for(baseline, row):
    has_seq = pd.notna(row.get("sequence"))
    if baseline == "B1":
        return 0
    if baseline == "B2":
        return 1 if has_seq else 0
    if baseline == "B3":
        return 1
    caps = row.get("capabilities_used")
    if pd.isna(caps) or caps == "":
        return 0
    return len([c for c in str(caps).split(",") if c])


def score(baseline, model, results_path):
    try:
        res = pd.read_csv(results_path)
    except FileNotFoundError:
        return None

    df = test.merge(res, on="id", suffixes=("_truth", ""))
    out = {"baseline": baseline, "model": model, "n": len(df)}

    if baseline in NEVER_HAS_SEQCLS:
        out["classification_acc"] = None
    else:
        cls_rows = df[df["is_promoter"].notna() | df["is_enhancer"].notna()].copy()
        cls_rows["correct"] = cls_rows.apply(classification_correct, axis=1)
        out["classification_acc"] = cls_rows["correct"].mean()

    if baseline in NEVER_HAS_ANNLOOKUP:
        out["gene_acc_known"] = None
        out["abstention_acc"] = None
    else:
        gene_rows = df[df["type"].isin(["B", "C-1"])].copy()
        known = gene_rows[gene_rows["expected_gene"].notna()]
        unseen = gene_rows[gene_rows["expected_gene"].isna()]
        out["gene_acc_known"] = known.apply(gene_matches, axis=1).mean() if len(known) else None
        out["abstention_acc"] = unseen.apply(gene_abstained, axis=1).mean() if len(unseen) else None

    if baseline in NEVER_HAS_MOTIFSCAN:
        out["motif_acc"] = None
    else:
        motif_rows = df[df["type"] == "C-2"].copy()
        out["motif_acc"] = motif_rows.apply(motif_correct, axis=1).mean() if len(motif_rows) else None

    df["n_sources"] = df.apply(lambda r: n_sources_for(baseline, r), axis=1)
    out["avg_calls"] = df["n_sources"].mean()

    return out


baselines = ["B1", "B2", "B3", "B4", "B5", "B6"]
models = ["qwen", "llama"]

rows = []
for b in baselines:
    for m in models:
        path = f"{cfg['paths']['results']}/{b.lower()}/{m}_results.csv"
        result = score(b, m, path)
        if result:
            rows.append(result)
        else:
            print(f"missing: {path}")

summary = pd.DataFrame(rows)

pct_cols = ["classification_acc", "gene_acc_known", "abstention_acc", "motif_acc"]
for col in pct_cols:
    summary[col] = summary[col].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A")
summary["avg_calls"] = summary["avg_calls"].apply(lambda x: f"{x:.2f}")

print("\n" + "=" * 130)
print("STAGE 8 — FULL RESULTS TABLE (B1-B6 x Qwen/Llama, calibrated T1=0.92, T2=0.95)")
print("N/A = this baseline structurally never runs that source; the metric is not scoreable, not zero.")
print("=" * 130)
print(summary.to_string(index=False))

out_path = f"{cfg['paths']['results']}/final_summary.csv"
summary.to_csv(out_path, index=False)
print(f"\nsaved {out_path}")