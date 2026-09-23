import pandas as pd

df = pd.read_csv("data/processed/knowledge_base_enriched.csv")
promoters = df[df["type"] == "promoter"].sample(2, random_state=1)

for _, row in promoters.iterrows():
    seq = row["sequence"]
    truncated = seq[:11] + "..." + seq[-7:]
    print(f"{row['gene']}  |  {row['type']}  |  {row['chrom']}  |  {truncated}")