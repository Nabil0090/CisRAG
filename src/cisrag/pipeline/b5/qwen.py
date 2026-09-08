from pathlib import Path

from cisrag.pipeline.b5.selection_prompt import (
    SOURCE_SELECTION_PROMPT,
    build_selection_user_prompt,
    parse_source_selection,
)
from cisrag.pipeline.b6.evidence import SYSTEM_PROMPT, build_evidence_block, build_user_prompt
from cisrag.pipeline.llm import OllamaLLM
from cisrag.pipeline.parsing import parse_structured_answer
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.sources.omni_dna import OmniDNASource
from cisrag.utils.logging import get_logger

log = get_logger("b5_qwen")

MODEL_NAME = "qwen2.5:7b-instruct"
CHECKPOINT_EVERY = 50


def run_b5_qwen(row, llm, omni_dna, kb, motif_scanner):
    sequence = row.get("sequence")
    has_sequence = isinstance(sequence, str) and sequence.strip() != ""
    x = sequence if has_sequence else None

    selection_user = build_selection_user_prompt(row["question"], sequence=sequence)
    selection_response = llm.generate(
        system_prompt=SOURCE_SELECTION_PROMPT, user_prompt=selection_user
    )
    proposed = parse_source_selection(selection_response)

    seqcls_result = omni_dna.classify(x) if ("SeqCls" in proposed and x is not None) else None
    motifscan_result = motif_scanner.scan(x) if ("MotifScan" in proposed and x is not None) else None

    annlookup_result = None
    if "AnnLookup" in proposed:
        if x is not None:
            annlookup_result = kb.search_sequence(x)
        else:
            annlookup_result = kb.search_gene(row["question"])

    K = []
    if seqcls_result is not None:
        K.append("SeqCls")
    if annlookup_result is not None:
        K.append("AnnLookup")
    if motifscan_result is not None:
        K.append("MotifScan")

    evidence_block = build_evidence_block(
        seqcls_result=seqcls_result,
        annlookup_result=annlookup_result,
        motifscan_result=motifscan_result,
    )
    user = build_user_prompt(row["question"], sequence=sequence, evidence_block=evidence_block)

    response = llm.generate(system_prompt=SYSTEM_PROMPT, user_prompt=user)
    parsed = parse_structured_answer(response)

    if seqcls_result is None:
        parsed["classification"] = None
        parsed["confidence"] = None
    if annlookup_result is None:
        parsed["gene"] = None
        parsed["function"] = None
    if motifscan_result is None:
        parsed["motif"] = None

    seqcls_raw_label = seqcls_result.content if seqcls_result else None
    seqcls_raw_confidence = seqcls_result.score if seqcls_result else None

    ann_abstained = annlookup_result.metadata.get("abstained", True) if annlookup_result else None
    ann_raw_gene = (
        annlookup_result.content.get("gene")
        if annlookup_result and not ann_abstained
        else None
    )
    ann_raw_type = (
        annlookup_result.content.get("type")
        if annlookup_result and not ann_abstained
        else None
    )
    ann_raw_similarity = annlookup_result.score if annlookup_result else None

    motif_raw_top = None
    if motifscan_result and motifscan_result.content:
        motif_raw_top = motifscan_result.content[0]["tf_name"]

    return {
        "id": row["id"],
        "type": row["type"],
        "mode": "B5",
        "model": MODEL_NAME,
        "question": row["question"],
        "proposed_sources": ",".join(proposed),
        "capabilities_used": ",".join(K),
        "escalations_used": 0,
        "raw_response": response,
        "classification": parsed["classification"],
        "confidence": parsed["confidence"],
        "gene": parsed["gene"],
        "function": parsed["function"],
        "motif": parsed["motif"],
        "seqcls_raw_label": seqcls_raw_label,
        "seqcls_raw_confidence": seqcls_raw_confidence,
        "annlookup_abstained": ann_abstained,
        "annlookup_raw_gene": ann_raw_gene,
        "annlookup_raw_type": ann_raw_type,
        "annlookup_raw_similarity": ann_raw_similarity,
        "motifscan_raw_top_hit": motif_raw_top,
    }


if __name__ == "__main__":
    import pandas as pd

    from cisrag.utils.config import load_all

    cfg = load_all()
    llm = OllamaLLM({**cfg["pipeline"], "model": MODEL_NAME})

    log.info("loading Omni-DNA")
    omni_dna = OmniDNASource(cfg["model"])
    log.info("loading knowledge base")
    kb = KnowledgeBaseSource(cfg["retrieval"])
    log.info("loading motif scanner")
    motif_scanner = MotifScannerSource(cfg["retrieval_motif"])

    test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")

    out_dir = Path(cfg["paths"]["results"]) / "b5"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "qwen_results.csv"

    if out_path.exists():
        existing = pd.read_csv(out_path)
        done_ids = set(existing["id"])
        results = existing.to_dict("records")
        log.info("resuming: %d items already done", len(done_ids))
    else:
        done_ids = set()
        results = []

    remaining = test[~test["id"].isin(done_ids)]
    log.info("running B5 (%s) on %d remaining items (of %d total)", MODEL_NAME, len(remaining), len(test))

    for i, (_, row) in enumerate(remaining.iterrows(), 1):
        result = run_b5_qwen(row, llm, omni_dna, kb, motif_scanner)
        results.append(result)

        if i % CHECKPOINT_EVERY == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)
            log.info("checkpoint: %d/%d done this run (%d total saved)", i, len(remaining), len(results))

    pd.DataFrame(results).to_csv(out_path, index=False)
    log.info("saved %s (%d rows total)", out_path, len(results))