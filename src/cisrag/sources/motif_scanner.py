import re
from dataclasses import dataclass

import numpy as np
from memelite import fimo

from cisrag.sources.base import Source, SourceResult
from cisrag.utils.logging import get_logger

log = get_logger("motif_scanner")

_BASES = "ACGT"
_HEADER = re.compile(r"^>(\S+)\s+(.+)$")
_ROW = re.compile(r"^([ACGT])\s*\[\s*(.+?)\s*\]$")

PSEUDOCOUNT = 0.8
MIN_AVG_INFO_CONTENT = 1.0
SITE_THRESHOLD = 1e-4


@dataclass
class Motif:
    matrix_id: str
    tf_name: str
    probs: np.ndarray
    length: int
    avg_info_content: float


def _avg_info_content(counts):
    freqs = (counts + PSEUDOCOUNT / 4) / (counts.sum(axis=0) + PSEUDOCOUNT)
    entropy = -(freqs * np.log2(freqs)).sum(axis=0)
    return float((2.0 - entropy).mean())


def parse_jaspar(path, min_avg_info_content=MIN_AVG_INFO_CONTENT):
    motifs, dropped = [], 0
    matrix_id, tf_name, rows = None, None, {}

    def flush():
        nonlocal dropped
        if matrix_id and len(rows) == 4:
            counts = np.array([rows[b] for b in _BASES], dtype="float64")
            ic = _avg_info_content(counts)
            if ic >= min_avg_info_content:
                probs = (counts / counts.sum(axis=0)).astype("float32")
                motifs.append(Motif(matrix_id, tf_name, probs, counts.shape[1], ic))
            else:
                dropped += 1

    with open(path) as f:
        for line in f:
            line = line.strip()
            header = _HEADER.match(line)
            if header:
                flush()
                matrix_id, tf_name, rows = header.group(1), header.group(2).strip(), {}
                continue
            row = _ROW.match(line)
            if row:
                rows[row.group(1)] = [float(v) for v in row.group(2).split()]
    flush()

    log.info("loaded %d JASPAR motifs, dropped %d below %.1f bits/position", len(motifs), dropped, min_avg_info_content)
    return motifs


def one_hot(sequence):
    seq = sequence.strip().upper()
    x = np.zeros((1, 4, len(seq)), dtype="float32")
    for j, c in enumerate(seq):
        k = _BASES.find(c)
        if k >= 0:
            x[0, k, j] = 1.0
    return x


class MotifScannerSource(Source):
    name = "motif_scanner"

    def __init__(self, cfg):
        self.motifs = parse_jaspar(cfg["jaspar_path"], cfg.get("min_info_content", MIN_AVG_INFO_CONTENT))
        self.max_hits = cfg.get("max_hits", 5)
        self.site_threshold = cfg.get("site_threshold", SITE_THRESHOLD)
        self._pwms = {f"{m.matrix_id} {m.tf_name}": m.probs for m in self.motifs}
        self._by_key = {f"{m.matrix_id} {m.tf_name}": m for m in self.motifs}
        self._cache = {}

    def is_available(self) -> bool:
        return len(self.motifs) > 0

    def _best_sites(self, sequence):
        best = {}
        for df in fimo(self._pwms, one_hot(sequence), threshold=self.site_threshold):
            for rec in df.to_dict("records"):
                key, p = rec["motif_name"], float(rec["p-value"])
                if key not in best or p < best[key]["site_p_value"]:
                    best[key] = {
                        "start": int(rec["start"]) + 1,
                        "stop": int(rec["end"]),
                        "strand": rec["strand"],
                        "raw_score": float(rec["score"]),
                        "site_p_value": p,
                    }
        return best

    def scan(self, sequence):
        if not sequence or not str(sequence).strip():
            return SourceResult(content=[], score=1.0, source_name=self.name, metadata={"reason": "empty_sequence"})

        seq = str(sequence).strip().upper()
        if seq in self._cache:
            return self._cache[seq]

        hits = []
        for key, site in self._best_sites(seq).items():
            m = self._by_key[key]
            p = max(site["site_p_value"], 0.25 ** m.length)
            hits.append({"motif_id": m.matrix_id, "tf_name": m.tf_name, **site, "p_value": p})
        hits.sort(key=lambda h: (h["p_value"], -h["raw_score"], h["motif_id"]))

        result = SourceResult(
            content=hits[: self.max_hits],
            score=hits[0]["p_value"] if hits else 1.0,
            source_name=self.name,
            metadata={
                "n_motifs_scanned": len(self._pwms),
                "n_hits": len(hits),
                "hit_tfs": sorted({h["tf_name"] for h in hits}),
                "tool": "memelite",
            },
        )
        self._cache[seq] = result
        return result

    def query(self, input_data: str) -> SourceResult:
        return self.scan(input_data)
