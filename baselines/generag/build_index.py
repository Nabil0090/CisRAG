from pathlib import Path

import faiss
import pandas as pd

from baselines.generag.lookup import DOC_PREFIX, INDEX_DIR, INDEX_PATH, ollama_embed
from cisrag.utils.config import load_all
from cisrag.utils.logging import get_logger

log = get_logger("build_generag_index")


def main():
    cfg = load_all()
    meta_path = Path(cfg["retrieval"]["vectorstore_dir"]) / "kb_metadata.csv"
    kb = pd.read_csv(meta_path)
    kb["summary"] = kb["summary"].fillna("")
    log.info("loaded %s: %d rows", meta_path, len(kb))

    docs = [f"{row.gene} {row.type}. {row.summary}".strip() for row in kb.itertuples()]
    vectors = ollama_embed(docs, DOC_PREFIX, log_every=2000)
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    log.info("saved %s (%d vectors, dim=%d)", INDEX_PATH, index.ntotal, vectors.shape[1])

    check = ollama_embed([docs[0]], DOC_PREFIX)
    faiss.normalize_L2(check)
    self_sim = float(check[0] @ vectors[0])
    log.info("sanity: re-embedded row 0 similarity = %.4f (expect ~1.0000)", self_sim)
    assert self_sim > 0.999, f"embeddings not reproducible: {self_sim}"


if __name__ == "__main__":
    main()