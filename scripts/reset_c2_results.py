import shutil
from pathlib import Path

import pandas as pd

from cisrag.utils.config import load_all


def main():
    cfg = load_all()
    test = pd.read_csv(Path(cfg["paths"]["data_eval"]) / "test.csv")
    c2_ids = set(test.loc[test["type"] == "C-2", "id"])

    results = Path(cfg["paths"]["results"])
    for path in sorted(results.glob("*/*_results.csv")):
        if "backup" in path.name or "pre_" in path.name:
            continue
        df = pd.read_csv(path)
        if "id" not in df.columns:
            continue
        keep = df[~df["id"].isin(c2_ids)]
        removed = len(df) - len(keep)
        if removed == 0:
            continue
        backup = path.with_name(path.stem + "_pre_memelite.csv")
        if not backup.exists():
            shutil.copy(path, backup)
        keep.to_csv(path, index=False)
        print(f"{path.relative_to(results)}: removed {removed} C-2 rows (backup: {backup.name})")


if __name__ == "__main__":
    main()
