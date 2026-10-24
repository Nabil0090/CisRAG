import argparse
from pathlib import Path

import pandas as pd

import baselines.adaptive_knn.run_llama as b7
from baselines.adaptive_knn.classifier import DattaAdaptiveKNNSource
from cisrag.pipeline.llm import OllamaLLM
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.utils.config import load_all

MODELS = {"qwen": "qwen2.5:7b-instruct", "llama": "llama3.1:8b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    args = ap.parse_args()

    b7.MODEL_NAME = MODELS[args.model]
    cfg = load_all()
    llm = OllamaLLM({**cfg["pipeline"], "model": b7.MODEL_NAME})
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
    out_path = Path(cfg["paths"]["results"]) / "b7_datta_knn" / f"{args.model}_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    done = {r["id"] for r in results}
    remaining = test[~test["id"].isin(done)]
    print(f"B7 {b7.MODEL_NAME}: {len(remaining)} remaining of {len(test)}")

    for i, (_, row) in enumerate(remaining.iterrows(), 1):
        results.append(b7.run_b7_llama(row, llm, adaptive_knn, kb, motif_scanner))
        if i % b7.CHECKPOINT_EVERY == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)
            print(f"checkpoint {i}/{len(remaining)}")
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
