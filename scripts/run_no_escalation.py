import argparse
import importlib
from dataclasses import replace
from functools import partial
from pathlib import Path

import pandas as pd

from cisrag.pipeline.llm import OllamaLLM
from cisrag.routing.router import route
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.sources.omni_dna import OmniDNASource
from cisrag.utils.config import load_all

TYPES = ["A", "C-2"]
CHECKPOINT_EVERY = 50


class NoEscalationClassifier:
    def __init__(self, omni_dna):
        self.omni_dna = omni_dna

    def classify(self, sequence):
        result = self.omni_dna.classify(sequence)
        metadata = {**result.metadata, "would_escalate": result.metadata.get("escalate", False), "escalate": False}
        return replace(result, metadata=metadata)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "llama"], required=True)
    args = ap.parse_args()

    b6 = importlib.import_module(f"cisrag.pipeline.b6.{args.model}")
    b6.route = partial(route, budget=0)
    run_one = getattr(b6, f"run_b6_{args.model}")

    cfg = load_all()
    llm = OllamaLLM({**cfg["pipeline"], "model": b6.MODEL_NAME})
    omni_dna = NoEscalationClassifier(OmniDNASource(cfg["model"]))
    kb = KnowledgeBaseSource(cfg["retrieval"])
    motif_scanner = MotifScannerSource(cfg["retrieval_motif"])

    test = pd.read_csv(Path(cfg["paths"]["data_eval"]) / "test.csv")
    test = test[test["type"].isin(TYPES)]

    out_path = Path(cfg["paths"]["results"]) / "b6_no_escalation" / f"{args.model}_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    done = {r["id"] for r in results}
    remaining = test[~test["id"].isin(done)]
    print(f"B6 without escalation ({b6.MODEL_NAME.strip()}): {len(remaining)} remaining of {len(test)}")

    for i, (_, row) in enumerate(remaining.iterrows(), 1):
        out = run_one(row, llm, omni_dna, kb, motif_scanner)
        out["mode"] = "B6-no-escalation"
        results.append(out)
        if i % CHECKPOINT_EVERY == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)
            print(f"checkpoint {i}/{len(remaining)}")

    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
