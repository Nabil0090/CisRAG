from cisrag.routing.decompose import ANNLOOKUP, MOTIFSCAN, SEQCLS, decompose

ESCALATION_BUDGET = 1


def route(question, sequence, omni_dna, kb, motif_scanner, budget=ESCALATION_BUDGET):
    """Two-stage routing: Stage 1 (decompose) decides which capabilities the
    question needs; Stage 2 runs each source and may escalate to AnnLookup
    when SeqCls flags low confidence or a dual signal. Returns the evidence
    collected and the final capability set actually used (for logging
    routing accuracy in Stage 8)."""
    capabilities, x = decompose(question, sequence)
    K = list(capabilities)
    b = 0

    evidence = {"seqcls": None, "annlookup": None, "motifscan": None}

    if SEQCLS in K:
        seqcls_result = omni_dna.classify(x)
        evidence["seqcls"] = seqcls_result

        escalate = seqcls_result.metadata.get("escalate", False)
        if escalate and b < budget and ANNLOOKUP not in K:
            K.append(ANNLOOKUP)
            b += 1

    if ANNLOOKUP in K:
        if x is not None:
            annlookup_result = kb.search_sequence(x)
        else:
            annlookup_result = kb.search_gene(question)
        evidence["annlookup"] = annlookup_result

    if MOTIFSCAN in K:
        motifscan_result = motif_scanner.scan(x)
        evidence["motifscan"] = motifscan_result

    return evidence, K, b