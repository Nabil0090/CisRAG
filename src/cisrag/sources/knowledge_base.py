import re
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from cisrag.data.build_index import kmer_vector
from cisrag.sources.base import Source, SourceResult

ABSTAIN = None
GENE_SYMBOL_PATTERN = re.compile(r"\b[A-Z][A-Z0-9]{1,9}\b")


class KnowledgeBaseSource(Source):
    name = "knowledge_base"

    def __init__(self, cfg, model_cfg=None):
        vs_dir = Path(cfg["vectorstore_dir"])

        self.seq_index = faiss.read_index(str(vs_dir / "kb_sequence.index"))
        self.metadata = pd.read_csv(vs_dir / "kb_metadata.csv")
        self.metadata["summary"] = self.metadata["summary"].fillna("")

        if len(self.metadata) != self.seq_index.ntotal:
            raise ValueError(
                f"metadata rows ({len(self.metadata)}) != sequence index ({self.seq_index.ntotal})"
            )

        self.top_k = cfg.get("top_k", 5)
        self.t2_sequence = cfg.get("t2_sequence", 0.95)

        self._gene_lookup = {}
        for gene, group in self.metadata.groupby("gene"):
            self._gene_lookup[gene.upper()] = group.index.tolist()

    def is_available(self) -> bool:
        return self.seq_index.ntotal > 0

    def _embed_sequence(self, sequence):
        vec = kmer_vector(sequence).reshape(1, -1).astype("float32")
        faiss.normalize_L2(vec)
        return vec

    def _row_to_annotation(self, idx):
        row = self.metadata.iloc[idx]
        return {
            "gene": row["gene"],
            "type": row["type"],
            "chrom": row["chrom"],
            "summary": row["summary"],
        }

    def extract_gene_symbol(self, text):
        candidates = GENE_SYMBOL_PATTERN.findall(text.upper())
        for c in candidates:
            if c in self._gene_lookup:
                return c
        return candidates[0] if candidates else None

    def search_sequence(self, sequence):
        if not sequence or not sequence.strip():
            return SourceResult(
                content=ABSTAIN,
                score=0.0,
                source_name=self.name,
                metadata={"abstained": True, "reason": "empty_query", "modality": "sequence"},
            )

        vec = self._embed_sequence(sequence)
        scores, indices = self.seq_index.search(vec, self.top_k)
        best_score = float(scores[0][0])
        best_idx = int(indices[0][0])

        if best_idx < 0 or best_score < self.t2_sequence:
            return SourceResult(
                content=ABSTAIN,
                score=best_score,
                source_name=self.name,
                metadata={"abstained": True, "reason": "below_threshold", "modality": "sequence"},
            )

        neighbours = [
            {"rank": r, "score": float(scores[0][r]), **self._row_to_annotation(int(indices[0][r]))}
            for r in range(len(indices[0]))
            if indices[0][r] >= 0
        ]
        return SourceResult(
            content=self._row_to_annotation(best_idx),
            score=best_score,
            source_name=self.name,
            metadata={"abstained": False, "modality": "sequence", "neighbours": neighbours},
        )

    def search_gene(self, query_text):
        gene = self.extract_gene_symbol(query_text)

        if gene is None:
            return SourceResult(
                content=ABSTAIN,
                score=0.0,
                source_name=self.name,
                metadata={"abstained": True, "reason": "no_gene_symbol_found", "modality": "gene"},
            )

        row_indices = self._gene_lookup.get(gene)
        if not row_indices:
            return SourceResult(
                content=ABSTAIN,
                score=0.0,
                source_name=self.name,
                metadata={"abstained": True, "reason": "gene_not_in_kb", "modality": "gene", "queried_gene": gene},
            )

        entries = [self._row_to_annotation(i) for i in row_indices]
        primary = entries[0]

        return SourceResult(
            content=primary,
            score=1.0,
            source_name=self.name,
            metadata={"abstained": False, "modality": "gene", "queried_gene": gene, "all_entries": entries},
        )

    def query(self, input_data: str) -> SourceResult:
        if _looks_like_sequence(input_data):
            return self.search_sequence(input_data)
        return self.search_gene(input_data)


def _looks_like_sequence(text, min_length=20, purity=0.9):
    if not text:
        return False
    stripped = "".join(text.split()).upper()
    if len(stripped) < min_length:
        return False
    acgt = sum(1 for c in stripped if c in "ACGTN")
    return acgt / len(stripped) >= purity