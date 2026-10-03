from baselines.adaptive_knn.benchmark import LABEL_MAP, classification_correct, load

for label, folder in [("B6", "b6"), ("B7", "b7_datta_knn")]:
    df = load(folder, "qwen")
    rows = df[df["seqcls_raw_label"].notna() & (df["is_promoter"].notna() | df["is_enhancer"].notna())].copy()
    rows["classification"] = rows["seqcls_raw_label"].str.lower().map(LABEL_MAP)
    rows["correct"] = rows.apply(classification_correct, axis=1).astype(bool)
    print(f"\n{label} classifier alone (no LLM):")
    print(rows.groupby("type")["correct"].mean().map("{:.1%}".format).to_string())
    print(f"All: {rows['correct'].mean():.1%}")