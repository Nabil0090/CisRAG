SEQCLS = "SeqCls"
ANNLOOKUP = "AnnLookup"
MOTIFSCAN = "MotifScan"


def has_sequence(sequence):
    return isinstance(sequence, str) and sequence.strip() != ""


def decompose(question, sequence=None):
    """Stage 1: map the query's own template to the capabilities it needs.
    Rule-based over the fixed question grammar in build_eval.py — no
    threshold participates in this decision, only the question's wording."""
    q = question.lower()
    capabilities = []

    if "classify this sequence" in q:
        capabilities.append(SEQCLS)

    if "which gene" in q or "regulatory role of gene" in q or "belong to" in q:
        capabilities.append(ANNLOOKUP)

    if "tf binding motif" in q or "which motif" in q:
        capabilities.append(MOTIFSCAN)

    x = sequence if has_sequence(sequence) else None
    return capabilities, x