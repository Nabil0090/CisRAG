import pandas as pd

from baselines.adaptive_knn.benchmark import (
    RESULTS,
    classification_correct,
    classification_faithful,
    fmt,
    load,
    print_routing,
    score,
)

RUNS = {"B6": "b6", "B7": "b7_datta_knn"}
MODEL = "llama"
OUT_PATH = f"{RESULTS}/b7_datta_knn/llama_benchmark_summary.csv"


def overrides(df):
    rows = df[df["seqcls_raw_label"].notna() & df["classification"].notna()].copy()
    rows = rows[rows["is_promoter"].notna() | rows["is_enhancer"].notna()]
    rows["faithful"] = rows.apply(classification_faithful, axis=1)
    rows["correct"] = rows.apply(classification_correct, axis=1).astype(bool)
    return rows[~rows["faithful"]]


def main():
    scores = {}
    for baseline, folder in RUNS.items():
        df = load(folder, MODEL)
        if df is None:
            continue
        label = f"{baseline}-{MODEL}"
        scores[label] = score(df)

        unf = overrides(df)
        scores[label]["overrides"] = len(unf)
        scores[label]["overrides_right"] = int(unf["correct"].sum())

        if baseline == "B7":
            print_routing(label, df)
        print(f"\n{label}: {len(unf)} overrides — {unf['correct'].sum()} right, {(~unf['correct']).sum()} wrong")
        print(pd.crosstab(unf["seqcls_raw_label"], unf["classification"]))

    if not scores:
        print("nothing to score")
        return

    table = pd.DataFrame(scores)
    shown = table.copy().astype(object)
    for metric in shown.index:
        shown.loc[metric] = [fmt(metric, v) for v in table.loc[metric]]

    print("\n" + "=" * 70)
    print("B7 (Datta adaptive-kNN swap) vs B6 (CisRAG) — Llama-3.1-8B, T1=0.92")
    print("=" * 70)
    print(shown.to_string())

    table.to_csv(OUT_PATH)
    print(f"\nsaved {OUT_PATH}")


if __name__ == "__main__":
    main()