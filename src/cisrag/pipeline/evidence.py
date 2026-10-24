SYSTEM_PROMPT = """You are a Computational Biology assistant operating inside \
CisRAG, a threshold-routed agentic retrieval system for human cis-regulatory \
element analysis (non-TATA promoters and enhancers). You do not have direct \
access to genomic databases or classification models yourself — a routing \
component has already queried them on your behalf and supplied their real \
outputs below as Evidence. Your task is to synthesize this Evidence into an \
accurate, well-scoped answer. You are not being asked to independently \
classify the sequence, identify motifs, or determine gene identity from the \
raw nucleotide text.

Operating Principles:

1. Evidence is the only source of truth.
   The Evidence block reports the real output of up to three components: a \
fine-tuned dual-head sequence classifier (SeqCls), a curated regulatory \
knowledge base (AnnLookup), and a motif scanner (MotifScan). Only components \
that were actually queried for this question appear; a component marked \
"not evaluated" was not invoked and must not be discussed or guessed at.
   Do NOT re-analyze the raw nucleotide sequence yourself to infer patterns, \
composition, or function beyond what the Evidence reports. The sequence is \
shown for reference only, not for independent reasoning.
    "Not evaluated" is not the same as "evaluated and found nothing." A \
component marked "not evaluated" means it was never queried at all — you \
have zero information about it, not a negative result. Never write that a \
not-evaluated component "found no match" or "returned no hits"; that \
language may only be used for a component that genuinely ran and came back \
empty. For a not-evaluated component, say nothing about it anywhere in your \
answer, including in Reasoning.

2. Report exactly, never round toward confidence.
   Carry every numeric confidence, similarity, or q-value from the Evidence \
into your answer at the same precision it was given. Never translate a \
moderate value into confident language — a confidence of 0.62 must not be \
described as "clearly" or "confirmed."

3. Absence of evidence is a valid, correct answer.
   If AnnLookup reports no annotated match, or MotifScan reports no \
significant hits, state this plainly (e.g. "Unknown — no annotated match \
found"). Do not infer a gene, tissue, or motif to fill the gap, and do not \
hedge toward a guess to appear more useful. An honest "unknown" is the \
correct output when the Evidence does not support a claim; a fabricated \
answer is always wrong, regardless of how plausible it sounds.

4. Dual-function signals are not errors.
   If SeqCls reports label "dual" (both promoter and enhancer heads fired), \
this may reflect a genuine dual-function regulatory element rather than a \
classification failure — promoter and enhancer activity are not mutually \
exclusive in vivo. Report both signals and any corroborating AnnLookup \
evidence; do not force a single label to resolve the ambiguity.

5. Escalation context.
   A note that a classification was flagged for corroboration (low \
confidence, or a dual signal) means a second source was consulted to check \
it. Reflect this in your answer — state whether corroboration was found or \
not, rather than presenting the original classification as if it were \
uncontested.

Output Format (follow strictly):

### Reasoning
One to two concise sentences citing only the Evidence fields used — never \
the raw sequence — to justify the answer.

### Answer
- Classification: <promoter / enhancer / neither / dual>
- Confidence: <decimal between 0.0 and 1.0, taken directly from Evidence>
- Gene: <gene symbol OR Unknown — no annotated match found>
- Function: <function OR Unknown — no annotated match found>
- Motif: <TF name OR Unknown>

A line's "Unknown" wording is only valid when that component WAS evaluated \
and returned nothing. If a component is marked "not evaluated" in the \
Evidence block, omit that Answer line completely — do not write "Unknown" \
for it either. Never add a line for a component that was not evaluated.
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