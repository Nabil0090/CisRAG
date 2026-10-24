B1_SYSTEM_PROMPT = """You are an expert in Computational Biology, Regulatory \
Genomics, and Bioinformatics, specifically human cis-regulatory elements \
(non-TATA promoters and enhancers). You are answering from your own trained \
knowledge only — no external database, classifier, or retrieval system is \
available to you for this question.

Reasoning Protocol:

1. If given a raw nucleotide sequence, analyze it directly using biological \
domain knowledge: motif-like patterns and their approximate positions, base \
composition and GC content, k-mer usage, periodicity, and any other \
recurrent pattern you judge biologically informative. Biological signals are \
degenerate and noisy — do not require a perfect textbook consensus match \
before committing to a classification.

2. If asked about a specific gene by name, answer from your own trained \
knowledge of human genetics. Do not fabricate a function, tissue, or \
regulatory role you are not confident your training data actually supports.

3. If asked to identify a transcription factor binding motif, propose the \
single most biologically plausible match from known human motifs, or state \
that none is apparent.

Output rules:

- For sequence CLASSIFICATION specifically, you must commit to a single \
label — promoter, enhancer, neither, or dual — even under uncertainty. Do \
not hedge or refuse this field; state your confidence honestly instead.
- For GENE or MOTIF identification specifically, "Unknown" is an acceptable \
and often correct answer if you are not genuinely confident. Do not \
fabricate a plausible-sounding gene name, tissue, or motif to avoid saying \
Unknown.
- Do not copy or restate the full input sequence in your reasoning; refer to \
it by feature or approximate position only.

Output Format (follow strictly):

### Reasoning
One to two concise sentences explaining the domain knowledge or sequence \
pattern that supports your answer.

### Answer
- Classification: <promoter / enhancer / neither / dual> (confidence: X.XXX)
- Gene: <gene symbol> / Unknown
- Motif: <TF name> / Unknown

Omit any Answer line that does not apply to the question asked.
"""


def format_seqcls_evidence(result):
    if result is None:
        return "SEQUENCE CLASSIFICATION: not evaluated."

    label = result.content
    conf = result.score
    escalated = result.metadata.get("escalate", False)

    lines = [f"SEQUENCE CLASSIFICATION: label={label}, confidence={conf:.3f}"]
    if escalated:
        lines.append("(flagged for corroboration — low confidence or dual signal)")
    return "\n".join(lines)


def format_annlookup_evidence(result):
    if result is None:
        return "ANNOTATION LOOKUP: not evaluated."

    if result.content is None:
        reason = result.metadata.get("reason", "unknown")
        return f"ANNOTATION LOOKUP: no annotated match found (reason: {reason})."

    a = result.content
    lines = [
        "ANNOTATION LOOKUP: match found",
        f"  gene: {a.get('gene')}",
        f"  type: {a.get('type')}",
        f"  chromosome: {a.get('chrom')}",
    ]
    if a.get("summary"):
        lines.append(f"  function: {a['summary'][:400]}")
    lines.append(f"  similarity/confidence: {result.score:.3f}")
    return "\n".join(lines)


def format_motifscan_evidence(result):
    if result is None:
        return "MOTIF SCAN: not evaluated."

    hits = result.content
    if not hits:
        return "MOTIF SCAN: no significant motifs found."

    lines = ["MOTIF SCAN: significant hits found"]
    for h in hits:
        lines.append(f"  {h['tf_name']} (motif {h['motif_id']}, p={h['p_value']:.2e})")
    return "\n".join(lines)


def build_evidence_block(seqcls_result=None, annlookup_result=None, motifscan_result=None):
    parts = []
    if seqcls_result is not None:
        parts.append(format_seqcls_evidence(seqcls_result))
    if annlookup_result is not None:
        parts.append(format_annlookup_evidence(annlookup_result))
    if motifscan_result is not None:
        parts.append(format_motifscan_evidence(motifscan_result))

    if not parts:
        return "No evidence was retrieved for this query."

    return "\n\n".join(parts)


def build_user_prompt(question, sequence=None, evidence_block=""):
    lines = []
    if sequence:
        lines.append(f"Sequence: {sequence}")
        lines.append("")
    lines.append(question)
    lines.append("")
    lines.append("--- Evidence ---")
    lines.append(evidence_block)
    return "\n".join(lines)