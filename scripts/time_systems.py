import argparse
import importlib
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from cisrag.pipeline.llm import OLLAMA_URL, OllamaLLM
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.sources.omni_dna import OmniDNASource
from cisrag.utils.config import load_all

SYSTEMS = {"b1": "LLM-Only", "b4": "Retrieve-All", "b5": "LLM-Router", "b6": "CisRAG"}
TYPES = ["A", "B", "C-1", "C-2"]


class Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.source_s = 0.0
        self.source_calls = 0
        self.llm_s = 0.0
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.output_tokens = 0


class TimedSource:
    def __init__(self, source, stats, methods):
        self._source, self._stats, self._methods = source, stats, methods

    def __getattr__(self, name):
        attr = getattr(self._source, name)
        if name not in self._methods:
            return attr

        def timed(*args, **kwargs):
            t0 = time.perf_counter()
            out = attr(*args, **kwargs)
            self._stats.source_s += time.perf_counter() - t0
            self._stats.source_calls += 1
            return out
        return timed


class TimedLLM(OllamaLLM):
    def __init__(self, cfg, stats):
        super().__init__(cfg)
        self.stats = stats

    def generate(self, system_prompt, user_prompt):
        payload = {"model": self.model, "system": system_prompt, "prompt": user_prompt,
                   "stream": False, "options": {"temperature": self.temperature}}
        t0 = time.perf_counter()
        try:
            r = requests.post(OLLAMA_URL, json=payload, timeout=self.timeout)
            r.raise_for_status()
            data = r.json()
        except Exception:
            data = {}
        self.stats.llm_s += time.perf_counter() - t0
        self.stats.llm_calls += 1
        self.stats.prompt_tokens += data.get("prompt_eval_count", 0)
        self.stats.output_tokens += data.get("eval_count", 0)
        return data.get("response", "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "llama"], required=True)
    ap.add_argument("--per-type", type=int, default=25)
    args = ap.parse_args()

    cfg = load_all()
    test = pd.read_csv(Path(cfg["paths"]["data_eval"]) / "test.csv")
    sample = pd.concat([test[test["type"] == t].sample(args.per_type, random_state=42) for t in TYPES])
    type_counts = test["type"].value_counts()

    stats = Stats()
    omni_dna = TimedSource(OmniDNASource(cfg["model"]), stats, {"classify"})
    kb = TimedSource(KnowledgeBaseSource(cfg["retrieval"]), stats, {"search_sequence", "search_gene"})
    motif_scanner = TimedSource(MotifScannerSource(cfg["retrieval_motif"]), stats, {"scan"})

    seq0 = test.loc[test["type"] == "A", "sequence"].iloc[0]
    omni_dna._source.classify(seq0)
    kb._source.search_sequence(seq0)
    motif_scanner._source.scan(seq0)

    rows = []
    for key, name in SYSTEMS.items():
        mod = importlib.import_module(f"cisrag.pipeline.{key}.{args.model}")
        run_one = getattr(mod, f"run_{key}_{args.model}")
        llm = TimedLLM({**cfg["pipeline"], "model": mod.MODEL_NAME}, stats)
        llm.generate("You are a helpful assistant.", "Say OK.")
        print(f"timing {name} ({mod.MODEL_NAME.strip()}) on {len(sample)} questions")

        for _, row in sample.iterrows():
            stats.reset()
            motif_scanner._source._cache.clear()
            t0 = time.perf_counter()
            if key == "b1":
                run_one(row, llm)
            else:
                run_one(row, llm, omni_dna, kb, motif_scanner)
            rows.append({"system": name, "type": row["type"], "id": row["id"],
                         "total_s": time.perf_counter() - t0, "source_s": stats.source_s,
                         "source_calls": stats.source_calls, "llm_s": stats.llm_s,
                         "llm_calls": stats.llm_calls, "prompt_tokens": stats.prompt_tokens,
                         "output_tokens": stats.output_tokens})

    df = pd.DataFrame(rows)
    out_dir = Path(cfg["paths"]["results"]) / "timing"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.model}_timing_{datetime.now():%Y%m%d_%H%M%S}.csv"
    df.to_csv(out_path, index=False)

    cols = ["total_s", "source_s", "llm_s", "llm_calls", "prompt_tokens", "output_tokens"]
    means = df.groupby(["system", "type"])[cols].mean().reset_index()
    weights = means["type"].map(type_counts / type_counts.sum())
    summary = means[cols].mul(weights, axis=0).groupby(means["system"]).sum()
    summary["test_set_hours"] = summary["total_s"] * len(test) / 3600
    summary = summary.loc[list(SYSTEMS.values())]

    pd.set_option("display.width", 200)
    print("\n=== Mean per question, weighted to the 1,680-question test set ===")
    print(summary.round(2).to_string())
    print("\n=== Mean seconds per question by type ===")
    print(df.pivot_table(index="system", columns="type", values="total_s").loc[list(SYSTEMS.values())].round(2).to_string())
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()