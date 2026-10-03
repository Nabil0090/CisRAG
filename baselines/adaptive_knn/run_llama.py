from pathlib import Path

from cisrag.pipeline.b6.evidence import SYSTEM_PROMPT, build_evidence_block, build_user_prompt
from cisrag.pipeline.llm import OllamaLLM
from cisrag.pipeline.parsing import parse_structured_answer
from cisrag.routing.router import route
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.motif_scanner import MotifScannerSource
from baselines.adaptive_knn.classifier import DattaAdaptiveKNNSource
from cisrag.utils.logging import get_logger

log = get_logger("b7_llama")

MODEL_NAME = "llama3.1:8b"
CHECKPOINT_EVERY = 50


def run_b7_llama(row, llm, adaptive_knn, kb, motif_scanner):
    sequence = row.get("sequence")

    evidence, K, escalations_used = route(
        question=row["question"],
        sequence=sequence,
        omni_dna=adaptive_knn,
        kb=kb,
        motif_scanner=motif_scanner,
    )

    seqcls_result = evidence["seqcls"]
    annlookup_result = evidence["annlookup"]
    motifscan_result = evidence["motifscan"]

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
        annlookup_result.content.get("gene") if annlookup_result and not ann_abstained else None
    )
    ann_raw_type = (
        annlookup_result.content.get("type") if annlookup_result and not ann_abstained else None
    )
    ann_raw_similarity = annlookup_result.score if annlookup_result else None

    motif_raw_top = None
    if motifscan_result and motifscan_result.content:
        motif_raw_top = motifscan_result.content[0]["tf_name"]

    return {
        "id": row["id"],
        "type": row["type"],
        "mode": "B7_datta_knn",
        "model": MODEL_NAME,
        "question": row["question"],
        "raw_response": response,
        "classification": parsed["classification"],
        "confidence": parsed["confidence"],
        "gene": parsed["gene"],
        "function": parsed["function"],
        "motif": parsed["motif"],
        "capabilities_used": ",".join(K),
        "escalations_used": escalations_used,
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

    log.info("loading Datta adaptive-k classifier")
    adaptive_knn = DattaAdaptiveKNNSource({
        "promoter_index": "baselines/adaptive_knn/indices/promoter.index",
        "promoter_labels": "baselines/adaptive_knn/indices/promoter_labels.npy",
        "enhancer_index": "baselines/adaptive_knn/indices/enhancer.index",
        "enhancer_labels": "baselines/adaptive_knn/indices/enhancer_labels.npy",
        "t1": cfg["model"]["t1"],
    })
    log.info("loading knowledge base")
    kb = KnowledgeBaseSource(cfg["retrieval"])
    log.info("loading motif scanner")
    motif_scanner = MotifScannerSource(cfg["retrieval_motif"])

    test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")

    out_dir = Path(cfg["paths"]["results"]) / "b7_datta_knn"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "llama_results.csv"

    if out_path.exists():
        existing = pd.read_csv(out_path)
        done_ids = set(existing["id"])
        results = existing.to_dict("records")
        log.info("resuming: %d items already done", len(done_ids))
    else:
        done_ids = set()
        results = []

    remaining = test[~test["id"].isin(done_ids)]
    log.info("running B7 (datta adaptive-knn, %s) on %d remaining items (of %d total)", MODEL_NAME, len(remaining), len(test))

    for i, (_, row) in enumerate(remaining.iterrows(), 1):
        result = run_b7_llama(row, llm, adaptive_knn, kb, motif_scanner)
        results.append(result)

        if i % CHECKPOINT_EVERY == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)
            log.info("checkpoint: %d/%d done this run (%d total saved)", i, len(remaining), len(results))

    pd.DataFrame(results).to_csv(out_path, index=False)
    log.info("saved %s (%d rows total)", out_path, len(results))