import pandas as pd

from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.utils.config import load_all

cfg = load_all()
scanner = MotifScannerSource(cfg["retrieval_motif"])
print(f"\nloaded {len(scanner.motifs)} motifs\n")

kb = pd.read_csv(cfg["paths"]["data_processed"] + "/knowledge_base_enriched.csv")

promoters = kb[kb["type"] == "promoter"].sample(5, random_state=1)
enhancers = kb[kb["type"] == "enhancer"].sample(5, random_state=1)
sample = pd.concat([promoters, enhancers])

for _, row in sample.iterrows():
    result = scanner.scan(row["sequence"])
    hits = result.content

    print("=" * 90)
    print(f"{row['gene']}  ({row['type']}, {row['chrom']}, {len(row['sequence'])}bp)")
    print("=" * 90)

    if not hits:
        print("  no significant motifs found")
    else:
        for h in hits:
            print(f"  {h['tf_name']:<12} motif={h['motif_id']:<12} q={h['q_value']:.2e}")
    print()