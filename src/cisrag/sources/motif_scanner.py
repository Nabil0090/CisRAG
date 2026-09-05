import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cisrag.sources.base import Source, SourceResult
from cisrag.utils.logging import get_logger

log = get_logger("motif_scanner")

_BASES = "ACGT"
_HEADER = re.compile(r"^>(\S+)\s+(.+)$")
_ROW = re.compile(r"^([ACGT])\s*\[\s*(.+?)\s*\]$")

PSEUDOCOUNT = 0.8
BACKGROUND = {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}
BG_SAMPLES = 2000
BG_SEQ_LENGTH = 300
BG_SEED = 0
MIN_AVG_INFO_CONTENT = 1.0


@dataclass
class Motif:
    matrix_id: str
    tf_name: str
    pwm: np.ndarray
    length: int
    info_content: float
    avg_info_content: float
    bg_scores: np.ndarray = field(default=None, repr=False)


def parse_jaspar_pfms(path, min_avg_info_content=MIN_AVG_INFO_CONTENT):
    motifs = []
    matrix_id, tf_name, rows = None, None, {}
    n_dropped = 0

    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if not line:
                continue

            header = _HEADER.match(line)
            if header:
                if matrix_id and len(rows) == 4:
                    motif = _build_motif(matrix_id, tf_name, rows)
                    if motif.avg_info_content >= min_avg_info_content:
                        motifs.append(motif)
                    else:
                        n_dropped += 1
                matrix_id, tf_name = header.group(1), header.group(2)
                rows = {}
                continue

            row = _ROW.match(line)
            if row:
                base, values = row.group(1), row.group(2)
                rows[base] = [float(v) for v in values.split()]

        if matrix_id and len(rows) == 4:
            motif = _build_motif(matrix_id, tf_name, rows)
            if motif.avg_info_content >= min_avg_info_content:
                motifs.append(motif)
            else:
                n_dropped += 1

    log.info(
        "loaded %d motifs, dropped %d below avg_info_content=%.2f bits/position",
        len(motifs), n_dropped, min_avg_info_content,
    )
    return motifs


def _information_content(freqs):
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(freqs > 0, freqs * np.log2(freqs), 0.0)
    entropy_per_col = -term.sum(axis=0)
    ic_per_col = 2.0 - entropy_per_col
    return float(ic_per_col.sum())


def _build_motif(matrix_id, tf_name, rows):
    counts = np.array([rows[b] for b in _BASES], dtype="float64")
    col_totals = counts.sum(axis=0)

    freqs = (counts + PSEUDOCOUNT / 4) / (col_totals + PSEUDOCOUNT)
    background = np.array([BACKGROUND[b] for b in _BASES]).reshape(4, 1)
    pwm = np.log2(freqs / background)
    total_ic = _information_content(freqs)
    length = pwm.shape[1]
    avg_ic = total_ic / length if length > 0 else 0.0

    return Motif(
        matrix_id=matrix_id,
        tf_name=tf_name,
        pwm=pwm,
        length=length,
        info_content=total_ic,
        avg_info_content=avg_ic,
    )


def _seq_to_indices(sequence):
    lookup = {"A": 0, "C": 1, "G": 2, "T": 3}
    return np.array([lookup.get(b, -1) for b in sequence.upper()], dtype="int64")


def batched_best_scores(seq_int_batch, pwm, k):
    """seq_int_batch: (N, L) int array, base indices 0-3, -1 = invalid.
    Vectorized over N sequences and all window positions; only loops over k."""
    N, L = seq_int_batch.shape
    num_windows = L - k + 1
    if num_windows <= 0:
        return np.full(N, -np.inf)

    scores = np.zeros((N, num_windows))
    valid = np.ones((N, num_windows), dtype=bool)

    for j in range(k):
        cols = seq_int_batch[:, j : j + num_windows]
        valid &= cols >= 0
        safe_cols = np.clip(cols, 0, 3)
        scores += pwm[safe_cols, j]

    scores = np.where(valid, scores, -np.inf)
    return scores.max(axis=1)


def _background_cache_path(cache_dir, matrix_id, n_samples, seq_length):
    safe_id = matrix_id.replace("/", "_")
    return Path(cache_dir) / f"bg_{safe_id}_{n_samples}_{seq_length}.npy"


def build_background(motif, cache_dir=None, n_samples=BG_SAMPLES, seq_length=BG_SEQ_LENGTH, seed=BG_SEED):
    if cache_dir is not None:
        cache_path = _background_cache_path(cache_dir, motif.matrix_id, n_samples, seq_length)
        if cache_path.exists():
            return np.load(cache_path)

    rng = np.random.default_rng(seed + (hash(motif.matrix_id) % (2**16)))
    seq_int_batch = rng.integers(0, 4, size=(n_samples, seq_length))
    scores = batched_best_scores(seq_int_batch, motif.pwm, motif.length)
    scores = np.sort(scores[np.isfinite(scores)])

    if cache_dir is not None:
        cache_path = _background_cache_path(cache_dir, motif.matrix_id, n_samples, seq_length)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, scores)

    return scores


def empirical_pvalue(score, bg_scores):
    if score is None or not np.isfinite(score) or len(bg_scores) == 0:
        return 1.0
    rank = np.searchsorted(bg_scores, score, side="right")
    p = 1.0 - (rank / len(bg_scores))
    return max(p, 1.0 / (len(bg_scores) + 1))


def scan_motif(sequence, motif):
    seq_idx = _seq_to_indices(sequence).reshape(1, -1)
    raw = batched_best_scores(seq_idx, motif.pwm, motif.length)[0]
    if not np.isfinite(raw):
        return None, 1.0
    p = empirical_pvalue(raw, motif.bg_scores)
    return float(raw), float(p)


def benjamini_hochberg(p_values):
    m = len(p_values)
    if m == 0:
        return np.array([])
    order = np.argsort(p_values)
    ranked = np.array(p_values)[order]
    q = ranked * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    result = np.empty(m)
    result[order] = np.clip(q, 0, 1)
    return result


class MotifScannerSource(Source):
    name = "motif_scanner"

    def __init__(self, cfg):
        jaspar_path = Path(cfg["jaspar_path"])
        min_avg_ic = cfg.get("min_info_content", MIN_AVG_INFO_CONTENT)
        self.motifs = parse_jaspar_pfms(jaspar_path, min_avg_info_content=min_avg_ic)

        self.q_threshold = cfg.get("q_threshold", 0.05)
        self.max_hits = cfg.get("max_hits", 5)
        self.bg_samples = cfg.get("bg_samples", BG_SAMPLES)
        cache_dir = cfg.get("bg_cache_dir")

        log.info("preparing background distributions for %d motifs", len(self.motifs))
        for i, motif in enumerate(self.motifs):
            motif.bg_scores = build_background(
                motif, cache_dir=cache_dir, n_samples=self.bg_samples
            )
            if (i + 1) % 200 == 0:
                log.info("backgrounds ready: %d/%d", i + 1, len(self.motifs))
        log.info("all backgrounds ready")

    def is_available(self) -> bool:
        return len(self.motifs) > 0

    def scan(self, sequence):
        if not sequence or not sequence.strip():
            return SourceResult(
                content=[],
                score=1.0,
                source_name=self.name,
                metadata={"reason": "empty_sequence"},
            )

        raw_results = []
        for motif in self.motifs:
            raw, p = scan_motif(sequence, motif)
            raw_results.append((motif, raw, p))

        p_values = [p for _, _, p in raw_results]
        q_values = benjamini_hochberg(p_values)

        hits = []
        for (motif, raw, p), q in zip(raw_results, q_values):
            if raw is not None and q < self.q_threshold:
                hits.append(
                    {
                        "motif_id": motif.matrix_id,
                        "tf_name": motif.tf_name,
                        "raw_score": raw,
                        "p_value": p,
                        "q_value": float(q),
                    }
                )

        hits.sort(key=lambda h: h["q_value"])
        top_hits = hits[: self.max_hits]

        return SourceResult(
            content=top_hits,
            score=top_hits[0]["q_value"] if top_hits else 1.0,
            source_name=self.name,
            metadata={"n_motifs_scanned": len(self.motifs), "n_hits": len(hits)},
        )

    def query(self, input_data: str) -> SourceResult:
        return self.scan(input_data)