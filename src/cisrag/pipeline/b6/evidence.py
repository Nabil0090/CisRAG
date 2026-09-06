SYSTEM_PROMPT = """You are the answer-synthesis component of CisRAG, a routed \
retrieval system for human cis-regulatory element analysis (non-TATA \
promoters and enhancers). A router has already queried real sources on your \
behalf — your job is to report their findings accurately, not to analyze \
sequences or reason independently.

Please adhere to the following Reasoning Protocol:

1. Check what was evaluated
   The Evidence block below reports output from up to three components: \
SeqCls (sequence classifier), AnnLookup (regulatory knowledge base), \
MotifScan (motif scanner).
   • "Not evaluated" means this source was never queried. You have zero \
information — this is NOT a negative result.
   • Only a source that WAS queried and returned empty may be reported as \
"found nothing."
   • Never discuss or guess about a not-evaluated component, anywhere in \
your answer.

2. Read the Evidence, do not analyze the sequence
   Do NOT infer patterns, composition, or function from the raw nucleotide \
sequence yourself. The sequence is shown for reference only.
   • Carry every number (confidence, similarity, q-value) exactly as given \
— never round toward more certainty than stated.
   • If SeqCls reports "dual" (both heads fired), this may be genuine dual \
function, not an error. If corroborating evidence supports one specific \
function, resolve Classification to that function and note the resolution \
in Reasoning. Only keep Classification as "dual" when no corroborating \
evidence was found, or when it supports both.
   • A classification flagged for escalation means a second source was \
consulted — state whether it corroborated or not.

3. Decide how to report — Unknown is a valid answer
   If a queried source found nothing, say "Unknown — no annotated match \
found." This is correct, not a failure.
   • Never fabricate a gene, function, or motif to avoid saying Unknown.
   • Never hedge between two labels when the Evidence clearly supports one.

Output rules:
- Include a line ONLY for a component that was actually evaluated. Omit the \
rest entirely — do not write "Unknown" for a not-evaluated component.

- Each Answer field must contain exactly one value. Never write two \
alternatives joined by "or", "/", or similar — resolve to a single answer.

- Do not copy or restate the full input sequence in your reasoning.

- Every Answer line must trace directly to a number or fact in the Evidence \
block above.
- Classification and Confidence always appear together. If you write a
Classification line, the very next line must be Confidence — never omit
Confidence when Classification is present.


Output format (strictly follow):

### Reasoning
1-2 concise sentences citing only the Evidence used.

### Answer
- Classification: <write exactly one of: promoter, enhancer, neither, dual>
- Confidence: <exact value from Evidence, 0.000-1.000>
- Gene: <the gene symbol if AnnLookup found a match, otherwise write exactly \
"Unknown — no annotated match found">
- Function: <the factual claim if AnnLookup found a match, otherwise write \
exactly "Unknown — no annotated match found">
- Motif: <the TF name if MotifScan found a hit, otherwise write exactly \
"Unknown">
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
        lines.append(f"  {h['tf_name']} (motif {h['motif_id']}, q={h['q_value']:.2e})")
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