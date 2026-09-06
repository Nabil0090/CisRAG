import json
from pathlib import Path

import pandas as pd

from cisrag.pipeline.b6.qwen import run_b6_qwen, MODEL_NAME
from cisrag.pipeline.llm import OllamaLLM
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.sources.omni_dna import OmniDNASource
from cisrag.routing.router import route
from cisrag.utils.config import load_all

cfg = load_all()
llm = OllamaLLM({**cfg["pipeline"], "model": MODEL_NAME})

print("loading Omni-DNA...")
omni_dna = OmniDNASource(cfg["model"])
print("loading knowledge base...")
kb = KnowledgeBaseSource(cfg["retrieval"])
print("loading motif scanner...")
motif_scanner = MotifScannerSource(cfg["retrieval_motif"])

test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")

sample = (
    test.groupby("type", group_keys=False)
    .apply(lambda g: g.sample(5, random_state=3))
    .reset_index(drop=True)
)

print(f"\nsanity check: {len(sample)} items ({MODEL_NAME})\n")

json_records = []

for _, row in sample.iterrows():
    sequence = row.get("sequence")

    evidence, K, escalations_used = route(
        question=row["question"],
        sequence=sequence,
        omni_dna=omni_dna,
        kb=kb,
        motif_scanner=motif_scanner,
    )
    result = run_b6_qwen(row, llm, omni_dna, kb, motif_scanner)

    seqcls_result = evidence["seqcls"]
    annlookup_result = evidence["annlookup"]
    motifscan_result = evidence["motifscan"]

    print("=" * 100)
    print(f"id={result['id']}  type={result['type']}")
    print(f"question: {row['question']}")
    print(f"sequence: {sequence if pd.notna(sequence) else '(none)'}")
    print("-" * 100)
    print(f"ROUTING DECISION -> capabilities used: {K}   escalations: {escalations_used}")
    if seqcls_result is not None:
        print(f"  SeqCls   -> label={seqcls_result.content}  conf={seqcls_result.score:.3f}  "
              f"escalate={seqcls_result.metadata.get('escalate')}")
    if annlookup_result is not None:
        abstained = annlookup_result.metadata.get("abstained", True)
        if abstained:
            print(f"  AnnLookup -> ABSTAINED  score={annlookup_result.score:.3f}  "
                  f"reason={annlookup_result.metadata.get('reason')}")
        else:
            print(f"  AnnLookup -> gene={annlookup_result.content.get('gene')}  "
                  f"type={annlookup_result.content.get('type')}  score={annlookup_result.score:.3f}")
    if motifscan_result is not None:
        hits = motifscan_result.content
        if hits:
            top = hits[0]
            print(f"  MotifScan -> top hit={top['tf_name']}  q={top['q_value']:.2e}  "
                  f"({len(hits)} total hits)")
        else:
            print("  MotifScan -> no significant hits")
    print("-" * 100)
    print(result["raw_response"])
    print("-" * 100)
    print(f"parsed -> classification={result['classification']!r}  confidence={result['confidence']!r}  "
          f"gene={result['gene']!r}  function={result['function']!r}  motif={result['motif']!r}")
    print()

    json_records.append(
        {
            "id": result["id"],
            "type": result["type"],
            "question": row["question"],
            "sequence": sequence if pd.notna(sequence) else None,
            "routing": {
                "capabilities_used": K,
                "escalations_used": escalations_used,
            },
            "raw_evidence": {
                "seqcls": {
                    "label": seqcls_result.content,
                    "confidence": seqcls_result.score,
                    "escalate": seqcls_result.metadata.get("escalate"),
                }
                if seqcls_result is not None
                else None,
                "annlookup": {
                    "abstained": annlookup_result.metadata.get("abstained", True),
                    "gene": annlookup_result.content.get("gene") if not annlookup_result.metadata.get("abstained", True) else None,
                    "type": annlookup_result.content.get("type") if not annlookup_result.metadata.get("abstained", True) else None,
                    "similarity": annlookup_result.score,
                }
                if annlookup_result is not None
                else None,
                "motifscan": {
                    "hits": motifscan_result.content,
                }
                if motifscan_result is not None
                else None,
            },
            "raw_response": result["raw_response"],
            "parsed": {
                "classification": result["classification"],
                "confidence": result["confidence"],
                "gene": result["gene"],
                "function": result["function"],
                "motif": result["motif"],
            },
        }
    )

out_path = Path(cfg["paths"]["results"]) / "b6" / "sanity_check.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump(json_records, f, indent=2)

print(f"\nfull structured record saved to {out_path}")