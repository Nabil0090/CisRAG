import pandas as pd

from cisrag.pipeline.b6.evidence import SYSTEM_PROMPT, build_evidence_block, build_user_prompt
from cisrag.pipeline.llm import OllamaLLM
from cisrag.pipeline.parsing import parse_structured_answer
from cisrag.routing.router import route
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.motif_scanner import MotifScannerSource
from baselines.adaptive_knn.classifier import DattaAdaptiveKNNSource
from cisrag.utils.config import load_all

MODEL_NAME = "qwen2.5:7b-instruct "
N_PER_TYPE = 7
TYPES = ["A", "B", "C-1", "C-2"]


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

    sample = pd.concat([
        test[test["type"] == t].sample(n=min(N_PER_TYPE, len(test[test["type"] == t])), random_state=0)
        for t in TYPES
    ])

    for _, row in sample.iterrows():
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
        user = build_user_prompt(row["question"], sequence=sequence, evidence_block=evidence_block)

        response = llm.generate(system_prompt=SYSTEM_PROMPT, user_prompt=user)
        parsed = parse_structured_answer(response)

        print("=" * 80)
        print(f"id={row['id']}  type={row['type']}  capabilities={K}  escalations={escalations_used}")
        print(f"question: {row['question']}")
        print("--- evidence ---")
        print(evidence_block)
        print("--- raw LLM response ---")
        print(response)
        print("--- parsed ---")
        print(parsed)
        print()


if __name__ == "__main__":
    main()