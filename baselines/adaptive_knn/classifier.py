from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from cisrag.sources.base import Source, SourceResult
from cisrag.sources.omni_dna import FUSION_TABLE
from cisrag.data.build_index import kmer_vector

DEFAULT_INITIAL_K = 5
DEFAULT_MAX_K = 25
DEFAULT_K_STEP = 5
DEFAULT_SIM_THRESHOLD = 0.75


def _handcrafted_features(sequence):
    seq = sequence.upper()
    n = len(seq)
    g, c = seq.count("G"), seq.count("C")
    a, t = seq.count("A"), seq.count("T")
    gc_content = (g + c) / n if n else 0.0
    at_gc_ratio = (a + t) / (g + c) if (g + c) else 0.0
    gc_skew = (g - c) / (g + c) if (g + c) else 0.0
    at_skew = (a - t) / (a + t) if (a + t) else 0.0
    return np.array([gc_content, at_gc_ratio, gc_skew, at_skew], dtype="float32")


def hybrid_vector(sequence):
    kmer = kmer_vector(sequence)
    extra = _handcrafted_features(sequence)
    kmer = kmer / (np.linalg.norm(kmer) + 1e-8)
    extra = extra / (np.linalg.norm(extra) + 1e-8)
    return np.concatenate([kmer, extra]).astype("float32")


@dataclass
class KNNHeadOutput:
    positive_prob: float
    predicted: int
    k_used: int


class _AdaptiveKNNHead:
    def __init__(self, index_path, labels_path, cfg):
        if not Path(index_path).exists() or not Path(labels_path).exists():
            raise FileNotFoundError(f"index/labels missing: {index_path} / {labels_path}. Run build_index.py first.")
        self.index = faiss.read_index(str(index_path))
        self.labels = np.load(labels_path)
        self.initial_k = cfg.get("initial_k", DEFAULT_INITIAL_K)
        self.max_k = cfg.get("max_k", DEFAULT_MAX_K)
        self.k_step = cfg.get("k_step", DEFAULT_K_STEP)
        self.sim_threshold = cfg.get("sim_threshold", DEFAULT_SIM_THRESHOLD)

    def predict(self, sequence):
        vec = hybrid_vector(sequence).reshape(1, -1)
        faiss.normalize_L2(vec)

        k = self.initial_k
        while True:
            similarities, indices = self.index.search(vec, k)
            similarities, indices = similarities[0], indices[0]
            if float(np.mean(similarities)) >= self.sim_threshold or k >= self.max_k:
                break
            k = min(k + self.k_step, self.max_k)

        weights = 1.0 / (1.0 + np.exp(-similarities))
        pos_weight = float(sum(w for w, lbl in zip(weights, self.labels[indices]) if lbl == 1))
        total_weight = float(np.sum(weights))
        positive_prob = pos_weight / total_weight if total_weight else 0.0
        return KNNHeadOutput(positive_prob=positive_prob, predicted=int(positive_prob > 0.5), k_used=k)


class DattaAdaptiveKNNSource(Source):
    name = "datta_adaptive_knn"

    def __init__(self, cfg):
        self.t1 = cfg.get("t1", 0.85)
        self.promoter_head = _AdaptiveKNNHead(cfg["promoter_index"], cfg["promoter_labels"], cfg)
        self.enhancer_head = _AdaptiveKNNHead(cfg["enhancer_index"], cfg["enhancer_labels"], cfg)

    def is_available(self):
        return True

    def classify(self, sequence):
        p = self.promoter_head.predict(sequence)
        e = self.enhancer_head.predict(sequence)
        label = FUSION_TABLE[(p.predicted, e.predicted)]

        if label == "pro":
            confidence = p.positive_prob
        elif label == "enh":
            confidence = e.positive_prob
        elif label == "nei":
            confidence = min(1 - p.positive_prob, 1 - e.positive_prob)
        else:
            confidence = min(p.positive_prob, e.positive_prob)

        escalate = (label == "dual") or (confidence < self.t1)

        return SourceResult(
            content=label,
            score=confidence,
            source_name=self.name,
            metadata={
                "escalate": escalate,
                "promoter_prob": p.positive_prob,
                "enhancer_prob": e.positive_prob,
                "promoter_k_used": p.k_used,
                "enhancer_k_used": e.k_used,
            },
        )

    def query(self, input_data):
        return self.classify(input_data)