import csv
from pathlib import Path

import pandas as pd

from baselines.adaptive_knn.classifier import DattaAdaptiveKNNSource
from cisrag.pipeline.b6.evidence import SYSTEM_PROMPT, build_evidence_block, build_user_prompt
from cisrag.pipeline.llm import OllamaLLM
from cisrag.pipeline.parsing import parse_structured_answer
from cisrag.routing.router import route
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.utils.config import load_all
from cisrag.utils.logging import get_logger

log = get_logger("run_b7_datta_knn_qwen")

MODEL_NAME = "qwen2.5:7b-instruct "
OUT_PATH = Path("experiments/results/b7_datta_knn/qwen_results.csv")
CHECKPOINT_EVERY = 50

FIELDNAMES = [
    "id", "type", "mode", "classification", "confidence",
    "gene", "function", "motif", "escalations", "raw_response",
]


def load_done_ids():
    if not OUT_PATH.exists():
        return set()
    done = pd.read_csv(OUT_PATH)
    return set(done["id"].astype(str))


def main():
    cfg = load_all()

    llm = OllamaLLM({**cfg["pipeline"], "model": MODEL_NAME})
    adaptive_knn = DattaAdaptiveKNNSource({
        "promoter_index": "baselines/adaptive_knn/indices/promoter.index",
        "promoter_labels": "baselines/adaptive_knn/indices/promoter_labels.npy",
        "enhancer_index": "baselines/adaptive_knn/indices/enhancer.index",
        "enhancer_labels": "baselines/adaptive_knn/indices/enhancer_labels.npy",
        "t1": cfg["model"]["t1"],
    })
    kb = KnowledgeBaseSource(cfg["retrieval"])
    motif_scanner = MotifScannerSource(cfg["retrieval_motif"])

    test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")

    done_ids = load_done_ids()
    if done_ids:
        log.info(f"resuming — {len(done_ids)} items already done, skipping them")
        test = test[~test["id"].astype(str).isin(done_ids)]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not OUT_PATH.exists()

    buffer = []
    with open(OUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()

        for i, (_, row) in enumerate(test.iterrows(), 1):
            sequence = row.get("sequence")
            evidence, K, escalations_used = route(
                question=row["question"],
                sequence=sequence,
                omni_dna=adaptive_knn,
                kb=kb,
                motif_scanner=motif_scanner,
            )
            evidence_block = build_evidence_block(
                seqcls_result=evidence["seqcls"],
                annlookup_result=evidence["annlookup"],
                motifscan_result=evidence["motifscan"],
            )
            user_prompt = build_user_prompt(row["question"], sequence=sequence, evidence_block=evidence_block)
            response = llm.generate(system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt)
            parsed = parse_structured_answer(response)

            buffer.append({
                "id": row["id"],
                "type": row["type"],
                "mode": "B7_datta_knn",
                "classification": parsed.get("classification"),
                "confidence": parsed.get("confidence"),
                "gene": parsed.get("gene"),
                "function": parsed.get("function"),
                "motif": parsed.get("motif"),
                "escalations": escalations_used,
                "raw_response": response,
            })

            if i % CHECKPOINT_EVERY == 0:
                writer.writerows(buffer)
                f.flush()
                buffer = []
                log.info(f"checkpoint: {i}/{len(test)} done (this run)")

        if buffer:
            writer.writerows(buffer)
            f.flush()

    log.info(f"finished — results written to {OUT_PATH}")


if __name__ == "__main__":
    main()