import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from cisrag.utils.logging import get_logger

log = get_logger("fetch_gene_info")

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
CHECKPOINT_EVERY = 500
REQUEST_INTERVAL = 0.11
TIMEOUT = 15


def fetch_gene_summary(gene, api_key, retries=3):
    params_search = {
        "db": "gene",
        "term": f"{gene}[sym] AND human[orgn]",
        "retmax": 1,
        "retmode": "json",
        "api_key": api_key,
    }

    for attempt in range(retries):
        try:
            r = requests.get(ESEARCH, params=params_search, timeout=TIMEOUT)
            r.raise_for_status()
            ids = json.loads(r.text, strict=False)["esearchresult"]["idlist"]
            if not ids:
                return None
            gene_id = ids[0]
            time.sleep(REQUEST_INTERVAL)

            params_summary = {
                "db": "gene",
                "id": gene_id,
                "retmode": "json",
                "api_key": api_key,
            }
            r2 = requests.get(ESUMMARY, params=params_summary, timeout=TIMEOUT)
            r2.raise_for_status()
            doc = json.loads(r2.text, strict=False)["result"][gene_id]
            summary = doc.get("summary", "").strip()
            time.sleep(REQUEST_INTERVAL)
            return {"ncbi_gene_id": gene_id, "summary": summary}
        except Exception as e:
            log.warning("fetch failed for %s (%d/%d): %s", gene, attempt + 1, retries, type(e).__name__)
            time.sleep(1)
    return None


def build(cfg, genes=None):
    load_dotenv()
    api_key = os.environ.get("NCBI_API_KEY")
    if not api_key:
        raise RuntimeError("NCBI_API_KEY not found in .env")

    paths = cfg["paths"]
    out_dir = Path(paths["data_processed"])
    out_path = out_dir / "gene_info.csv"

    if genes is None:
        kb = pd.read_csv(out_dir / "knowledge_base.csv")
        genes = sorted(kb["gene"].unique())

    if out_path.exists():
        existing = pd.read_csv(out_path)
        existing["summary"] = existing["summary"].fillna("")
        existing = existing[existing["summary"] != ""]
        done_genes = set(existing["gene"])
        log.info("resuming: %d genes already fetched successfully", len(done_genes))
    else:
        existing = pd.DataFrame(columns=["gene", "ncbi_gene_id", "summary"])
        done_genes = set()

    remaining = [g for g in genes if g not in done_genes]
    log.info("fetching gene info for %d genes", len(remaining))

    rows = existing.to_dict("records")
    for i, gene in enumerate(remaining, 1):
        result = fetch_gene_summary(gene, api_key)
        if result:
            rows.append({"gene": gene, **result})
        else:
            rows.append({"gene": gene, "ncbi_gene_id": None, "summary": ""})

        if i % CHECKPOINT_EVERY == 0:
            pd.DataFrame(rows).to_csv(out_path, index=False)
            n_ok = sum(1 for row in rows if row.get("summary"))
            log.info("checkpoint: %d/%d attempted, %d/%d have real summaries", i, len(remaining), n_ok, len(rows))

    pd.DataFrame(rows).to_csv(out_path, index=False)
    n_ok = sum(1 for row in rows if row.get("summary"))
    log.info("saved gene_info.csv (%d rows, %d with summaries)", len(rows), n_ok)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from cisrag.utils.config import load_all

    build(load_all())