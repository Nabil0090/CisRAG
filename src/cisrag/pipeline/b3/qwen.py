from pathlib import Path

from cisrag.pipeline.evidence import SYSTEM_PROMPT, build_evidence_block, build_user_prompt
from cisrag.pipeline.llm import OllamaLLM
from cisrag.pipeline.parsing import parse_structured_answer
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.utils.logging import get_logger

log = get_logger("b3_qwen")

MODEL_NAME = "qwen2.5:7b-instruct"
CHECKPOINT_EVERY = 50


def run_b3_qwen(row, llm, kb):
    sequence = row.get("sequence")
    has_sequence = isinstance(sequence, str) and sequence.strip()

    seqcls_result = None
    motifscan_result = None

    if has_sequence:
        annlookup_result = kb.search_sequence(sequence)
    else:
        annlookup_result = kb.search_gene(row["question"])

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

    abstained = annlookup_result.metadata.get("abstained", True)
    raw_gene = annlookup_result.content.get("gene") if not abstained else None
    raw_type = annlookup_result.content.get("type") if not abstained else None

    return {
        "id": row["id"],
        "type": row["type"],
        "mode": "B3",
        "model": MODEL_NAME,
        "question": row["question"],
        "raw_response": response,
        "classification": parsed["classification"],
        "confidence": parsed["confidence"],
        "gene": parsed["gene"],
        "function": parsed["function"],
        "motif": parsed["motif"],
        "annlookup_abstained": abstained,
        "annlookup_raw_gene": raw_gene,
        "annlookup_raw_type": raw_type,
        "annlookup_raw_similarity": annlookup_result.score,
    }


if __name__ == "__main__":
    import pandas as pd

    from cisrag.utils.config import load_all

    cfg = load_all()
    llm = OllamaLLM({**cfg["pipeline"], "model": MODEL_NAME})

    log.info("loading knowledge base")
    kb = KnowledgeBaseSource(cfg["retrieval"])

    test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")

    out_dir = Path(cfg["paths"]["results"]) / "b3"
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
    log.info("running B3 (%s) on %d remaining items (of %d total)", MODEL_NAME, len(remaining), len(test))

    for i, (_, row) in enumerate(remaining.iterrows(), 1):
        result = run_b3_qwen(row, llm, kb)
        results.append(result)

        if i % CHECKPOINT_EVERY == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)
            log.info("checkpoint: %d/%d done this run (%d total saved)", i, len(remaining), len(results))

    pd.DataFrame(results).to_csv(out_path, index=False)
    log.info("saved %s (%d rows total)", out_path, len(results))