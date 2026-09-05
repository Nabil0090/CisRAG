from pathlib import Path

import pandas as pd

from cisrag.utils.logging import get_logger

log = get_logger("merge_kb")


def build(cfg):
    paths = cfg["paths"]
    out_dir = Path(paths["data_processed"])

    kb = pd.read_csv(out_dir / "knowledge_base.csv")
    info = pd.read_csv(out_dir / "gene_info.csv")

    info["summary"] = info["summary"].fillna("")
    info = info[["gene", "ncbi_gene_id", "summary"]]

    merged = kb.merge(info, on="gene", how="left")
    merged["summary"] = merged["summary"].fillna("")
    merged["ncbi_gene_id"] = merged["ncbi_gene_id"].fillna("")

    n_with_summary = (merged["summary"] != "").sum()
    log.info(
        "merged: %d rows, %d unique genes, %d rows have a summary",
        len(merged),
        merged["gene"].nunique(),
        n_with_summary,
    )

    out_path = out_dir / "knowledge_base_enriched.csv"
    merged.to_csv(out_path, index=False)
    log.info("saved %s", out_path)
    return merged


if __name__ == "__main__":
    from cisrag.utils.config import load_all

    build(load_all())