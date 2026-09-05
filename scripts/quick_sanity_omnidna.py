import pandas as pd
from cisrag.sources.omni_dna import OmniDNASource

cfg = {
    "promoter_checkpoint": "models/omni_dna/promoter",
    "enhancer_checkpoint": "models/omni_dna/enhancer",
    "max_length": 512,
}

ids = ["item_01637", "item_01485", "item_01648", "item_01300", "item_01587"]
df = pd.read_csv("data/eval/test.csv")
df = df[df["id"].isin(ids)]

src = OmniDNASource(cfg)
for _, r in df.iterrows():
    res = src.classify(r["sequence"])
    m = res.metadata
    print(f"{r['id']}  pro={m['promoter_prob']:.4f}  "
          f"enh={m['enhancer_prob']:.4f}  "
          f"label={res.content}  conf={res.score:.4f}")