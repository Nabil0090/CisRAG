SOURCE_SELECTION_PROMPT = """You are the routing component of CisRAG. Given \
a question about a human cis-regulatory element, decide which of the \
following sources are needed to answer it. Do not answer the question \
itself — only select sources.

- SeqCls: classifies a DNA sequence as promoter, enhancer, neither, or dual. \
Requires a raw sequence.
- AnnLookup: looks up curated gene and regulatory annotation from a \
database. Works with a sequence (identity lookup) or a named gene \
(knowledge lookup).
- MotifScan: scans a DNA sequence for transcription factor binding motifs. \
Requires a raw sequence.

Respond with ONLY a comma-separated list of the sources needed — nothing \
else, no explanation. Example: SeqCls,AnnLookup
"""


def build_selection_user_prompt(question, sequence=None):
    lines = []
    if sequence:
        lines.append(f"Sequence: {sequence}")
        lines.append("")
    lines.append(question)
    return "\n".join(lines)


def parse_source_selection(response_text):
    valid = {"SeqCls", "AnnLookup", "MotifScan"}
    tokens = [t.strip() for t in response_text.replace("\n", ",").split(",")]
    selected = [t for t in tokens if t in valid]
    return selected