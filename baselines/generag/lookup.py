import json
from pathlib import Path

import faiss
import numpy as np
import requests

from cisrag.sources.base import SourceResult
from cisrag.sources.knowledge_base import ABSTAIN, KnowledgeBaseSource
from cisrag.utils.logging import get_logger

log = get_logger("generag_lookup")

OLLAMA_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "nomic-embed-text"
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
BATCH_SIZE = 64

INDEX_DIR = Path("baselines/generag/indices")
INDEX_PATH = INDEX_DIR / "kb_text_nomic.index"
CALIBRATION_PATH = INDEX_DIR / "calibration.json"

MMR_K = 4
MMR_FETCH_K = 20
MMR_LAMBDA = 0.5


def ollama_embed(texts, prefix, log_every=0):
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = [prefix + t for t in texts[start : start + BATCH_SIZE]]
        resp = requests.post(OLLAMA_URL, json={"model": EMBED_MODEL, "input": batch}, timeout=600)
        resp.raise_for_status()
        vectors.extend(resp.json()["embeddings"])
        done = start + len(batch)
        if log_every and done // log_every > start // log_every:
            log.info("embedded %d/%d", done, len(texts))
    return np.array(vectors, dtype="float32")


def mmr(query_vec, cand_vecs, k, lam):
    relevance = cand_vecs @ query_vec
    selected = [int(np.argmax(relevance))]
    while len(selected) < min(k, len(cand_vecs)):
        redundancy = np.max(cand_vecs @ cand_vecs[selected].T, axis=1)
        scores = lam * relevance - (1 - lam) * redundancy
        scores[selected] = -np.inf
        selected.append(int(np.argmax(scores)))
    return selected


class GeneRAGKnowledgeBase(KnowledgeBaseSource):
    def __init__(self, cfg, tau=None):
        super().__init__(cfg)
        if not INDEX_PATH.exists():
            raise FileNotFoundError(f"{INDEX_PATH} missing, run baselines.generag.build_index first")
        self.text_index = faiss.read_index(str(INDEX_PATH))
        if self.text_index.ntotal != len(self.metadata):
            raise ValueError(f"text index ({self.text_index.ntotal}) != metadata rows ({len(self.metadata)})")
        if tau is None:
            tau = json.loads(CALIBRATION_PATH.read_text())["tau"]
        self.tau = tau

    def retrieve(self, query_text):
        qvec = ollama_embed([query_text], QUERY_PREFIX)
        faiss.normalize_L2(qvec)
        _, indices = self.text_index.search(qvec, MMR_FETCH_K)
        cand_idx = [int(i) for i in indices[0] if i >= 0]
        cand_vecs = np.stack([self.text_index.reconstruct(i) for i in cand_idx])
        order = mmr(qvec[0], cand_vecs, MMR_K, MMR_LAMBDA)
        return [
            {
                "row": cand_idx[j],
                "gene": self.metadata.iloc[cand_idx[j]]["gene"],
                "score": float(cand_vecs[j] @ qvec[0]),
            }
            for j in order
        ]

    def search_gene(self, query_text):
        if not query_text or not query_text.strip():
            return SourceResult(
                content=ABSTAIN,
                score=0.0,
                source_name=self.name,
                metadata={"abstained": True, "reason": "empty_query", "modality": "gene"},
            )

        hits = self.retrieve(query_text)
        best = hits[0]

        if best["score"] < self.tau:
            return SourceResult(
                content=ABSTAIN,
                score=best["score"],
                source_name=self.name,
                metadata={"abstained": True, "reason": "below_threshold", "modality": "gene", "mmr_hits": hits},
            )

        return SourceResult(
            content=self._row_to_annotation(best["row"]),
            score=best["score"],
            source_name=self.name,
            metadata={"abstained": False, "modality": "gene", "mmr_hits": hits},
        )