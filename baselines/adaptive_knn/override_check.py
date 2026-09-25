import pandas as pd

from baselines.adaptive_knn.benchmark import classification_correct, classification_faithful, load

for label, folder in [("B6", "b6"), ("B7", "b7_datta_knn")]:
    df = load(folder, "qwen")
    rows = df[df["seqcls_raw_label"].notna() & df["classification"].notna()].copy()
    rows = rows[rows["is_promoter"].notna() | rows["is_enhancer"].notna()]
    rows["faithful"] = rows.apply(classification_faithful, axis=1)
    rows["correct"] = rows.apply(classification_correct, axis=1).astype(bool)
    unf = rows[~rows["faithful"]]
    print(f"\n{label}: {len(unf)} overrides — {unf['correct'].sum()} right, {(~unf['correct']).sum()} wrong")
    print(pd.crosstab(unf["seqcls_raw_label"], unf["classification"]))