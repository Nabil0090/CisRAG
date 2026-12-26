import pandas as pd

from cisrag.utils.config import load_all

cfg = load_all()

test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")
res = pd.read_csv(cfg["paths"]["results"] + "/b6/qwen_results.csv")

df = test.merge(res, on="id", suffixes=("_truth", ""))
print(f"merged: {len(df)} rows\n")


def section(title):
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)


# ---------------------------------------------------------------------------
section("1. ROUTING DYNAMISM — proves the router adapts per-query, not fixed")
# ---------------------------------------------------------------------------

for t in ["A", "B", "C-1", "C-2"]:
    sub = df[df["type"] == t]
    print(f"\nType {t} (n={len(sub)}) — capability sets used:")
    print(sub["capabilities_used"].value_counts().to_string())

sub_a = df[df["type"] == "A"]
esc_rate_a = (sub_a["escalations_used"] > 0).mean()
print(f"\nType A escalation rate: {esc_rate_a:.1%}")

sub_c2 = df[df["type"] == "C-2"]
esc_rate_c2 = (sub_c2["escalations_used"] > 0).mean()
print(f"Type C-2 escalation rate: {esc_rate_c2:.1%}")
print("(0% or 100% would mean escalation isn't actually conditional — a middle value proves it is;")
print(" a value this close to 100%, though, is itself worth checking against T1 calibration in Stage 7)")

df["n_sources"] = df["capabilities_used"].fillna("").apply(lambda s: len([c for c in s.split(",") if c]))
avg_calls = df["n_sources"].mean()
print(f"\naverage source calls per query: {avg_calls:.2f}  (vs B4's fixed 3.00 every query)")


# ---------------------------------------------------------------------------
section("2. ACCURACY — against your own ground truth (corrected per-axis scoring)")
# ---------------------------------------------------------------------------

cls_rows = df[df["is_promoter"].notna() | df["is_enhancer"].notna()].copy()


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


cls_rows["correct"] = cls_rows.apply(classification_correct, axis=1)
print(f"\nClassification accuracy (per-axis, corrected, n={len(cls_rows)}): {cls_rows['correct'].mean():.1%}")
print(cls_rows.groupby("type")["correct"].mean().to_string())

type_a = cls_rows[cls_rows["type"] == "A"].copy()
type_a["axis_is_positive"] = (type_a["is_promoter"] == 1) | (type_a["is_enhancer"] == 1)
print("\nType A, split by axis polarity (shows what the old scoring bug was hiding):")
print(type_a.groupby("axis_is_positive")["correct"].agg(["mean", "count"]).to_string())

gene_rows = df[df["type"].isin(["B", "C-1"])].copy()

known_gene = gene_rows[gene_rows["expected_gene"].notna()]
unseen_gene = gene_rows[gene_rows["expected_gene"].isna()]


def gene_matches(row):
    if pd.isna(row["gene"]):
        return False
    return str(row["expected_gene"]).lower() in str(row["gene"]).lower()


def gene_abstained(row):
    if pd.isna(row["gene"]):
        return True
    return "unknown" in str(row["gene"]).lower()


if len(known_gene) > 0:
    acc = known_gene.apply(gene_matches, axis=1).mean()
    print(f"\nGene retrieval accuracy on KNOWN genes (n={len(known_gene)}): {acc:.1%}")
if len(unseen_gene) > 0:
    absc = unseen_gene.apply(gene_abstained, axis=1).mean()
    print(f"Abstention correctness on UNSEEN genes (n={len(unseen_gene)}): {absc:.1%}")

motif_rows = df[df["type"] == "C-2"].copy()


def motif_correct(row):
    expected = str(row["expected_motif"])
    actual = str(row["motif"]) if pd.notna(row["motif"]) else ""
    if expected.lower() == "none":
        return "unknown" in actual.lower() or "none" in actual.lower()
    return expected.lower() in actual.lower()


motif_rows["correct"] = motif_rows.apply(motif_correct, axis=1)
print(f"\nMotif accuracy (n={len(motif_rows)}): {motif_rows['correct'].mean():.1%}")


# ---------------------------------------------------------------------------
section("3. FAITHFULNESS — does the LLM's answer match what its OWN sources returned")
# ---------------------------------------------------------------------------

conf_rows = df[df["seqcls_raw_confidence"].notna() & df["confidence"].notna()].copy()


def confidence_faithful(row):
    try:
        stated = float(row["confidence"])
        raw = float(row["seqcls_raw_confidence"])
        return abs(stated - raw) < 0.02
    except (ValueError, TypeError):
        return False


if len(conf_rows) > 0:
    conf_rows["faithful"] = conf_rows.apply(confidence_faithful, axis=1)
    print(f"\nConfidence transcription faithful (within 0.02, n={len(conf_rows)}): "
          f"{conf_rows['faithful'].mean():.1%}")

gene_ann_rows = df[df["annlookup_raw_gene"].notna() & df["gene"].notna()].copy()


def gene_faithful(row):
    return str(row["annlookup_raw_gene"]).lower() in str(row["gene"]).lower()


if len(gene_ann_rows) > 0:
    gene_ann_rows["faithful"] = gene_ann_rows.apply(gene_faithful, axis=1)
    print(f"Gene transcription faithful (n={len(gene_ann_rows)}): {gene_ann_rows['faithful'].mean():.1%}")

cls_faith_rows = df[df["seqcls_raw_label"].notna() & df["classification"].notna()].copy()


LABEL_MAP = {"pro": "promoter", "enh": "enhancer", "nei": "neither", "dual": "dual"}


def classification_faithful(row):
    raw_code = str(row["seqcls_raw_label"]).lower()
    raw = LABEL_MAP.get(raw_code, raw_code)
    stated = str(row["classification"]).lower()

    if raw != "dual":
        return stated == raw

    if stated == "dual":
        return True
    ann_type = str(row.get("annlookup_raw_type", "")).lower()
    ann_abstained = row.get("annlookup_abstained", True)
    if ann_abstained is False and stated == ann_type:
        return True
    return False


if len(cls_faith_rows) > 0:
    cls_faith_rows["faithful"] = cls_faith_rows.apply(classification_faithful, axis=1)
    print(f"Classification faithful to raw SeqCls (+ valid dual-resolution, n={len(cls_faith_rows)}): "
          f"{cls_faith_rows['faithful'].mean():.1%}")

    unfaithful = cls_faith_rows[~cls_faith_rows["faithful"]]
    if len(unfaithful) > 0:
        print(f"\n  {len(unfaithful)} unfaithful classification rows — sample:")
        print(unfaithful[["id", "seqcls_raw_label", "annlookup_raw_type", "annlookup_abstained", "classification"]]
              .head(5).to_string())

not_evaluated_mask = df["seqcls_raw_label"].isna() & df["classification"].notna()
print(f"\nRows where classification was stated despite SeqCls not evaluated: {not_evaluated_mask.sum()}")
print("(should be 0 — any non-zero here is a hallucination the enforcement code missed)")