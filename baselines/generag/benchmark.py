import pandas as pd

from baselines.adaptive_knn.benchmark import RESULTS, gene_abstained, gene_matches, load, score

MODELS = ["qwen", "llama"]
RUNS = {"B6": "b6", "B8": "b8_generag"}
OUT_PATH = f"{RESULTS}/b8_generag/benchmark_summary.csv"

SHOWN = [
    "n",
    "classification_acc",
    "motif_acc",
    "gene_acc_known",
    "abstention_acc",
    "gene_acc_B",
    "abstention_B",
    "lookup_gene_acc_B",
    "lookup_abstain_B",
    "lookup_wrong_gene_B",
    "llm_caught_wrong_B",
    "avg_calls",
    "faithful_gene",
    "hallucinated_cls",
]
COUNTS = {"n", "hallucinated_cls", "lookup_wrong_gene_B"}


def lookup_matches(row):
    if pd.isna(row["annlookup_raw_gene"]):
        return False
    return str(row["expected_gene"]).lower() in str(row["annlookup_raw_gene"]).lower()


def type_b_metrics(df):
    b = df[df["type"] == "B"]
    known = b[b["expected_gene"].notna()]
    unseen = b[b["expected_gene"].isna()]

    out = {
        "gene_acc_B": known.apply(gene_matches, axis=1).mean(),
        "abstention_B": unseen.apply(gene_abstained, axis=1).mean(),
        "lookup_gene_acc_B": known.apply(lookup_matches, axis=1).mean(),
        "lookup_abstain_B": (unseen["annlookup_abstained"] == True).mean(),
    }

    wrong = known[known["annlookup_raw_gene"].notna() & ~known.apply(lookup_matches, axis=1)]
    out["lookup_wrong_gene_B"] = len(wrong)
    out["llm_caught_wrong_B"] = wrong.apply(gene_abstained, axis=1).mean() if len(wrong) else None
    return out


def untouched_agreement(b6, b8):
    m = b6.merge(b8, on="id", suffixes=("_b6", "_b8"))
    m = m[m["type_b6"] != "B"]
    out = {}
    for col in ["classification", "motif"]:
        a = m[f"{col}_b6"].fillna("").astype(str).str.lower().str.strip()
        c = m[f"{col}_b8"].fillna("").astype(str).str.lower().str.strip()
        out[col] = (a == c).mean()
    return out, len(m)


def fmt(metric, value):
    if value is None or pd.isna(value):
        return "N/A"
    if metric in COUNTS:
        return str(int(value))
    if metric == "avg_calls":
        return f"{value:.2f}"
    return f"{value:.1%}"


def main():
    scores = {}
    frames = {}
    for model in MODELS:
        for baseline, folder in RUNS.items():
            df = load(folder, model)
            if df is None:
                continue
            label = f"{baseline}-{model}"
            frames[label] = df
            scores[label] = {**score(df), **type_b_metrics(df)}

    if not scores:
        print("nothing to score")
        return

    table = pd.DataFrame(scores).loc[SHOWN]
    shown = table.copy().astype(object)
    for metric in shown.index:
        shown.loc[metric] = [fmt(metric, v) for v in table.loc[metric]]

    print("=" * 80)
    print("B8 (GeneRAG lookup swap) vs B6 (CisRAG) — same grading")
    print("=" * 80)
    print(shown.to_string())

    print("\nSanity: answers on questions that never touch GeneRAG (types A, C-1, C-2)")
    for model in MODELS:
        b6, b8 = frames.get(f"B6-{model}"), frames.get(f"B8-{model}")
        if b6 is None or b8 is None:
            continue
        agree, n = untouched_agreement(b6, b8)
        print(f"  {model}: identical classification {agree['classification']:.1%}, "
              f"identical motif {agree['motif']:.1%}  (n={n})")

    table.to_csv(OUT_PATH)
    print(f"\nsaved {OUT_PATH}")


if __name__ == "__main__":
    main()