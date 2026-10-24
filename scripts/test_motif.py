import time
from pathlib import Path

import pandas as pd

from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.utils.config import load_all


def main():
    cfg = load_all()
    scanner = MotifScannerSource(cfg["retrieval_motif"])
    print(f"memelite scanner ready: {len(scanner.motifs)} JASPAR motifs")

    test = pd.read_csv(Path(cfg["paths"]["data_eval"]) / "test.csv")
    rows = test[test["type"] == "C-2"].head(3)
    for _, row in rows.iterrows():
        t = time.time()
        res = scanner.scan(row["sequence"])
        print(f"\n{row['id']}  ({len(row['sequence'])} bp, {time.time() - t:.1f}s, {res.metadata['n_hits']} motifs hit at p < 1e-4)")
        for h in res.content:
            print(f"  {h['tf_name']:12s} {h['motif_id']:10s} {h['strand']} {h['start']}-{h['stop']}  p={h['p_value']:.2e}")
        if not res.content:
            print("  no motif hit")
    print("\nOK: first call is slow (numba compiles once), later calls are fast.")


if __name__ == "__main__":
    main()
