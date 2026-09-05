from itertools import product
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from cisrag.utils.logging import get_logger

log = get_logger("build_index")

BATCH_SIZE = 32
KMER_SIZE = 4
LOG_EVERY = 10000

KMERS = ["".join(p) for p in product("ACGT", repeat=KMER_SIZE)]
KMER_INDEX = {kmer: i for i, kmer in enumerate(KMERS)}


def kmer_vector(sequence, k=KMER_SIZE):
    vec = np.zeros(len(KMERS), dtype="float32")
    seq = sequence.upper()
    for i in range(len(seq) - k + 1):
        idx = KMER_INDEX.get(seq[i : i + k])
        if idx is not None:
            vec[idx] += 1
    total = vec.sum()
    if total > 0:
        vec /= total
    return vec


def embed_sequences_kmer(sequences):
    vectors = np.zeros((len(sequences), len(KMERS)), dtype="float32")
    for i, seq in enumerate(sequences):
        vectors[i] = kmer_vector(seq)
        if (i + 1) % LOG_EVERY == 0:
            log.info("embedded %d/%d sequences", i + 1, len(sequences))
    assert vectors.shape[0] == len(sequences), f"expected {len(sequences)} vectors, got {vectors.shape[0]}"
    return vectors


def embed_text(texts, model_name):
    model = SentenceTransformer(model_name)
    vectors = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return vectors.astype("float32")


def build_faiss_index(vectors):
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def sanity_check(vectors, sequences):
    v0 = vectors[0:1].copy()
    faiss.normalize_L2(v0)
    recomputed = kmer_vector(sequences[0]).reshape(1, -1)
    faiss.normalize_L2(recomputed)
    self_sim = float(np.dot(v0[0], recomputed[0]))
    log.info("sanity: self-similarity of first sequence = %.4f (expect 1.0000)", self_sim)
    assert self_sim > 0.999, f"self-similarity broken: {self_sim}"


def build(cfg, skip_text=False):
    paths = cfg["paths"]
    kcfg = cfg["retrieval"]

    kb_path = Path(paths["data_processed"]) / "knowledge_base_enriched.csv"
    kb = pd.read_csv(kb_path)
    kb["summary"] = kb["summary"].fillna("")
    log.info("loaded KB: %d rows", len(kb))

    out_dir = Path(paths["vectorstore"])
    out_dir.mkdir(parents=True, exist_ok=True)

    sequences = kb["sequence"].tolist()

    log.info("building sequence index (%d-mer composition, dim=%d)", KMER_SIZE, len(KMERS))
    seq_vectors = embed_sequences_kmer(sequences)
    sanity_check(seq_vectors, sequences)

    seq_index = build_faiss_index(seq_vectors)
    faiss.write_index(seq_index, str(out_dir / "kb_sequence.index"))
    log.info("saved kb_sequence.index (%d vectors, dim=%d)", seq_index.ntotal, seq_vectors.shape[1])

    if skip_text:
        log.info("skip_text=True, leaving existing kb_text.index untouched")
        return seq_index, None

    log.info("building text index (gene + type + summary)")
    descriptions = [
        f"{row.gene} {row.type}. {row.summary}".strip() for row in kb.itertuples()
    ]
    text_vectors = embed_text(descriptions, kcfg["embedding_model"])
    text_index = build_faiss_index(text_vectors)
    faiss.write_index(text_index, str(out_dir / "kb_text.index"))
    log.info("saved kb_text.index (%d vectors, dim=%d)", text_index.ntotal, text_vectors.shape[1])

    kb.to_csv(out_dir / "kb_metadata.csv", index=False)
    log.info("saved kb_metadata.csv (row order matches both indices)")

    return seq_index, text_index


if __name__ == "__main__":
    from cisrag.utils.config import load_all

    build(load_all())