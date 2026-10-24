import random
import shutil
from pathlib import Path

import pandas as pd

from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.utils.config import load_all

QUESTION = (
    "1. Classify this sequence: promoter, enhancer, or neither?\n"
    "2. Which TF binding motif is present? Options: {options}"
)


def rebuild(df, scanner, seed):
    df = df.copy()
    all_names = sorted({m.tf_name for m in scanner.motifs})
    rows = df.index[df["type"] == "C-2"]
    changed = 0

    for n, i in enumerate(rows, 1):
        rng = random.Random(f"{seed}-{df.at[i, 'id']}")
        res = scanner.scan(df.at[i, "sequence"])
        hits, found = res.content, set(res.metadata.get("hit_tfs", []))
        correct = hits[0]["tf_name"] if hits else "None"

        pool = [t for t in all_names if t not in found]
        options = rng.sample(pool, min(3, len(pool))) + [correct]
        rng.shuffle(options)

        changed += int(str(df.at[i, "expected_motif"]) != correct)
        df.at[i, "expected_motif"] = correct
        df.at[i, "question"] = QUESTION.format(options=", ".join(options))
        if n % 50 == 0:
            print(f"  {n}/{len(rows)} rebuilt")

    return df, len(rows), changed


def main():
    cfg = load_all()
    seed = cfg["project"]["seed"]
    scanner = MotifScannerSource(cfg["retrieval_motif"])
    eval_dir = Path(cfg["paths"]["data_eval"])

    for name in ["val.csv", "test.csv"]:
        path = eval_dir / name
        backup = path.with_name(name.replace(".csv", "_pre_memelite.csv"))
        if not backup.exists():
            shutil.copy(path, backup)
        df = pd.read_csv(backup)
        new, n, changed = rebuild(df, scanner, seed)
        new.to_csv(path, index=False)
        no_hit = (new.loc[new["type"] == "C-2", "expected_motif"] == "None").sum()
        print(f"{name}: {n} C-2 items rebuilt, {changed} gold motifs changed, {no_hit} with no motif hit")


if __name__ == "__main__":
    main()
