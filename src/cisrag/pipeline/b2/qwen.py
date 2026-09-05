from pathlib import Path

from cisrag.pipeline.evidence import SYSTEM_PROMPT, build_evidence_block, build_user_prompt
from cisrag.pipeline.llm import OllamaLLM
from cisrag.pipeline.parsing import parse_structured_answer
from cisrag.sources.omni_dna import OmniDNASource
from cisrag.utils.logging import get_logger

log = get_logger("b2_qwen")

MODEL_NAME = "qwen2.5:3b-instruct"
CHECKPOINT_EVERY = 50


def run_b2_qwen(row, llm, omni_dna):
    sequence = row.get("sequence")

    seqcls_result = omni_dna.classify(sequence) if isinstance(sequence, str) and sequence.strip() else None
    annlookup_result = None
    motifscan_result = None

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

    return {
        "id": row["id"],
        "type": row["type"],
        "mode": "B2",
        "model": MODEL_NAME,
        "question": row["question"],
        "raw_response": response,
        "classification": parsed["classification"],
        "confidence": parsed["confidence"],
        "gene": parsed["gene"],
        "function": parsed["function"],
        "motif": parsed["motif"],
        "seqcls_raw_label": seqcls_result.content if seqcls_result else None,
        "seqcls_raw_confidence": seqcls_result.score if seqcls_result else None,
    }


if __name__ == "__main__":
    import pandas as pd

    from cisrag.utils.config import load_all

    cfg = load_all()
    llm = OllamaLLM({**cfg["pipeline"], "model": MODEL_NAME})

    log.info("loading Omni-DNA (promoter + enhancer heads)")
    omni_dna = OmniDNASource(cfg["model"])

    test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")

    out_dir = Path(cfg["paths"]["results"]) / "b2"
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
    log.info("running B2 (%s) on %d remaining items (of %d total)", MODEL_NAME, len(remaining), len(test))

    for i, (_, row) in enumerate(remaining.iterrows(), 1):
        result = run_b2_qwen(row, llm, omni_dna)
        results.append(result)

        if i % CHECKPOINT_EVERY == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)
            log.info("checkpoint: %d/%d done this run (%d total saved)", i, len(remaining), len(results))

    pd.DataFrame(results).to_csv(out_path, index=False)
    log.info("saved %s (%d rows total)", out_path, len(results))