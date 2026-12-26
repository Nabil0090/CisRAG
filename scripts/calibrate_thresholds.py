import pandas as pd

from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.omni_dna import OmniDNASource
from cisrag.utils.config import load_all
from cisrag.utils.logging import get_logger

log = get_logger("calibrate")

LABEL_MAP = {"pro": "promoter", "enh": "enhancer", "nei": "neither", "dual": "dual"}


def precompute(val, omni_dna, kb):
    """Run SeqCls and the AnnLookup sequence-path ONCE per row, unconditionally,
    regardless of confidence. This lets every candidate T1/T2 be evaluated
    against the same cached outputs without re-running any model or search."""
    rows = []
    for i, (_, row) in enumerate(val.iterrows()):
        sequence = row.get("sequence")
        has_seq = isinstance(sequence, str) and sequence.strip() != ""

        seqcls_label, seqcls_conf, ann_type, ann_sim = None, None, None, None

        if has_seq:
            result = omni_dna.classify(sequence)
            seqcls_label = result.content
            seqcls_conf = result.score

            ann_result = kb.search_sequence(sequence)
            ann_sim = ann_result.score
            if not ann_result.metadata.get("abstained", True):
                ann_type = ann_result.content.get("type")

        rows.append(
            {
                "id": row["id"],
                "type": row["type"],
                "is_promoter": row["is_promoter"],
                "is_enhancer": row["is_enhancer"],
                "expected_gene": row["expected_gene"],
                "seqcls_label": seqcls_label,
                "seqcls_conf": seqcls_conf,
                "ann_type": ann_type,
                "ann_sim": ann_sim,
            }
        )
        if (i + 1) % 100 == 0:
            log.info("precomputed %d/%d", i + 1, len(val))

    return pd.DataFrame(rows)


def resolve_label(row, t1):
    """Deterministic version of the escalation + dual-resolution policy:
    escalate if dual or confidence < t1; if escalated and AnnLookup has a
    real match, resolve to that; otherwise keep the raw label."""
    raw = LABEL_MAP.get(row["seqcls_label"])
    if raw is None:
        return None

    escalate = (raw == "dual") or (row["seqcls_conf"] < t1)
    if escalate and pd.notna(row["ann_type"]):
        return row["ann_type"]
    return raw


def classification_correct(row, resolved):
    if resolved is None:
        return None
    if row["is_promoter"] == 1:
        return resolved in ("promoter", "dual")
    if row["is_promoter"] == 0:
        return resolved not in ("promoter", "dual")
    if row["is_enhancer"] == 1:
        return resolved in ("enhancer", "dual")
    if row["is_enhancer"] == 0:
        return resolved not in ("enhancer", "dual")
    return None


def sweep_t1(cached, t1_grid):
    seq_rows = cached[cached["seqcls_label"].notna()].copy()
    print(f"\n{'T1':<8}{'accuracy':<12}{'escalation rate':<18}{'avg calls (seq rows)':<22}")
    print("-" * 60)
    for t1 in t1_grid:
        resolved = seq_rows.apply(lambda r: resolve_label(r, t1), axis=1)
        correct = [classification_correct(r, res) for (_, r), res in zip(seq_rows.iterrows(), resolved)]
        correct = [c for c in correct if c is not None]
        acc = sum(correct) / len(correct) if correct else 0

        escalate = (seq_rows["seqcls_label"] == "dual") | (seq_rows["seqcls_conf"] < t1)
        esc_rate = escalate.mean()
        avg_calls = 1 + esc_rate  # SeqCls always + AnnLookup only if escalated

        print(f"{t1:<8.2f}{acc:<12.1%}{esc_rate:<18.1%}{avg_calls:<22.2f}")


def sweep_t2(cached, t2_grid):
    known = cached[cached["expected_gene"].notna() & cached["ann_sim"].notna()]
    unseen = cached[cached["expected_gene"].isna() & cached["ann_sim"].notna()]

    print(f"\n{'T2':<8}{'in-KB match rate':<20}{'held-out abstain rate':<24}")
    print("-" * 52)
    for t2 in t2_grid:
        in_kb_rate = (known["ann_sim"] >= t2).mean() if len(known) else float("nan")
        abstain_rate = (unseen["ann_sim"] < t2).mean() if len(unseen) else float("nan")
        print(f"{t2:<8.2f}{in_kb_rate:<20.1%}{abstain_rate:<24.1%}")


if __name__ == "__main__":
    cfg = load_all()

    val = pd.read_csv(cfg["paths"]["data_eval"] + "/val.csv")
    log.info("loaded val.csv: %d rows", len(val))

    log.info("loading Omni-DNA")
    omni_dna = OmniDNASource(cfg["model"])
    log.info("loading knowledge base")
    kb = KnowledgeBaseSource(cfg["retrieval"])

    cache_path = cfg["paths"]["results"] + "/calibration_cache.csv"
    import os

    if os.path.exists(cache_path):
        cached = pd.read_csv(cache_path)
        log.info("loaded cached precomputation: %d rows", len(cached))
    else:
        cached = precompute(val, omni_dna, kb)
        cached.to_csv(cache_path, index=False)
        log.info("saved cache to %s", cache_path)

    t1_grid = [0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]
    sweep_t1(cached, t1_grid)

    t2_grid = [0.85, 0.88, 0.90, 0.92, 0.95, 0.97, 0.99]
    sweep_t2(cached, t2_grid)

    print("\nPick T1: highest accuracy at the lowest escalation rate that still")
    print("closes most of the B4-vs-B6 gap. Pick T2: highest row where both")
    print("columns stay high — the same evidence-based logic used earlier.")