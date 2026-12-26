import pandas as pd

from cisrag.utils.config import load_all

cfg = load_all()
RESULTS = cfg["paths"]["results"]
test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")

RUNS = {"B6": "b6", "B7": "b7_datta_knn"}
MODELS = ["qwen", "llama"]
OUT_PATH = f"{RESULTS}/b7_datta_knn/benchmark_summary.csv"

LABEL_MAP = {"pro": "promoter", "enh": "enhancer", "nei": "neither", "dual": "dual"}
PCT_METRICS = [
    "classification_acc", "cls_acc_A", "cls_acc_C-1", "cls_acc_C-2",
    "gene_acc_known", "abstention_acc", "motif_acc",
    "escalation_rate", "esc_rate_A", "esc_rate_C-2",
    "faithful_confidence", "faithful_gene", "faithful_classification",
]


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


def confidence_faithful(row):
    try:
        return abs(float(row["confidence"]) - float(row["seqcls_raw_confidence"])) < 0.02
    except (ValueError, TypeError):
        return False


def gene_faithful(row):
    return str(row["annlookup_raw_gene"]).lower() in str(row["gene"]).lower()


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
    return ann_abstained is False and stated == ann_type


def count_sources(caps):
    if pd.isna(caps) or caps == "":
        return 0
    return len([c for c in str(caps).split(",") if c])


def mean_or_none(series):
    return series.mean() if len(series) else None


def load(folder, model):
    path = f"{RESULTS}/{folder}/{model}_results.csv"
    try:
        res = pd.read_csv(path)
    except FileNotFoundError:
        print(f"missing: {path}")
        return None
    return test.merge(res, on="id", suffixes=("_truth", ""))


def score(df):
    out = {"n": len(df)}

    cls_rows = df[df["is_promoter"].notna() | df["is_enhancer"].notna()].copy()
    cls_rows["correct"] = cls_rows.apply(classification_correct, axis=1)
    out["classification_acc"] = mean_or_none(cls_rows["correct"])
    for t in ["A", "C-1", "C-2"]:
        out[f"cls_acc_{t}"] = mean_or_none(cls_rows[cls_rows["type"] == t]["correct"])

    gene_rows = df[df["type"].isin(["B", "C-1"])]
    known = gene_rows[gene_rows["expected_gene"].notna()]
    unseen = gene_rows[gene_rows["expected_gene"].isna()]
    out["gene_acc_known"] = mean_or_none(known.apply(gene_matches, axis=1)) if len(known) else None
    out["abstention_acc"] = mean_or_none(unseen.apply(gene_abstained, axis=1)) if len(unseen) else None

    motif_rows = df[df["type"] == "C-2"]
    out["motif_acc"] = mean_or_none(motif_rows.apply(motif_correct, axis=1)) if len(motif_rows) else None

    seq_rows = df[df["seqcls_raw_label"].notna()]
    out["escalation_rate"] = mean_or_none(seq_rows["escalations_used"] > 0)
    out["esc_rate_A"] = mean_or_none(df[df["type"] == "A"]["escalations_used"] > 0)
    out["esc_rate_C-2"] = mean_or_none(df[df["type"] == "C-2"]["escalations_used"] > 0)
    out["avg_calls"] = df["capabilities_used"].apply(count_sources).mean()

    conf_rows = df[df["seqcls_raw_confidence"].notna() & df["confidence"].notna()]
    out["faithful_confidence"] = mean_or_none(conf_rows.apply(confidence_faithful, axis=1)) if len(conf_rows) else None

    gene_ann = df[df["annlookup_raw_gene"].notna() & df["gene"].notna()]
    out["faithful_gene"] = mean_or_none(gene_ann.apply(gene_faithful, axis=1)) if len(gene_ann) else None

    cls_faith = df[df["seqcls_raw_label"].notna() & df["classification"].notna()]
    out["faithful_classification"] = mean_or_none(cls_faith.apply(classification_faithful, axis=1)) if len(cls_faith) else None

    out["hallucinated_cls"] = int((df["seqcls_raw_label"].isna() & df["classification"].notna()).sum())
    return out


def print_routing(label, df):
    print(f"\n--- {label}: capability sets per type ---")
    for t in ["A", "B", "C-1", "C-2"]:
        sub = df[df["type"] == t]
        print(f"\nType {t} (n={len(sub)})")
        print(sub["capabilities_used"].value_counts().to_string())


def fmt(metric, value):
    if value is None or pd.isna(value):
        return "N/A"
    if metric in PCT_METRICS:
        return f"{value:.1%}"
    if metric == "avg_calls":
        return f"{value:.2f}"
    return str(int(value))


def main():
    scores = {}
    for model in MODELS:
        for baseline, folder in RUNS.items():
            df = load(folder, model)
            if df is None:
                continue
            label = f"{baseline}-{model}"
            scores[label] = score(df)
            if baseline == "B7":
                print_routing(label, df)

    if not scores:
        print("nothing to score")
        return

    table = pd.DataFrame(scores)
    shown = table.copy().astype(object)
    for metric in shown.index:
        shown.loc[metric] = [fmt(metric, v) for v in table.loc[metric]]

    print("\n" + "=" * 90)
    print("B7 (Datta adaptive-kNN swap) vs B6 (CisRAG) — same grading, T1=0.92")
    print("=" * 90)
    print(shown.to_string())

    table.to_csv(OUT_PATH)
    print(f"\nsaved {OUT_PATH}")


if __name__ == "__main__":
    main()