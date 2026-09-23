import pandas as pd

df = pd.read_csv("experiments/results/b1/qwen_results.csv")
print(len(df))
print(df["type"].value_counts())