# B4 must use the IDENTICAL prompt as B6 — this is the decisive
# always-query vs. adaptive-routing comparison, and routing behavior has
# to be the only thing that differs between them. Re-exporting instead of
# duplicating means the two can never silently drift out of sync: any
# future fix to b6/evidence.py applies to both automatically.

from cisrag.pipeline.b6.evidence import (
    SYSTEM_PROMPT,
    build_evidence_block,
    build_user_prompt,
    format_annlookup_evidence,
    format_motifscan_evidence,
    format_seqcls_evidence,
)

__all__ = [
    "SYSTEM_PROMPT",
    "build_evidence_block",
    "build_user_prompt",
    "format_annlookup_evidence",
    "format_motifscan_evidence",
    "format_seqcls_evidence",
]