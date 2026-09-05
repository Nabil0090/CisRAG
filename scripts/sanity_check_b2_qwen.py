import pandas as pd

from cisrag.pipeline.b2.qwen import run_b2_qwen, MODEL_NAME
from cisrag.pipeline.llm import OllamaLLM
from cisrag.sources.omni_dna import OmniDNASource
from cisrag.utils.config import load_all

cfg = load_all()
llm = OllamaLLM({**cfg["pipeline"], "model": MODEL_NAME})

print("loading Omni-DNA...")
omni_dna = OmniDNASource(cfg["model"])

test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")

sample = (
    test.groupby("type", group_keys=False)
    .apply(lambda g: g.sample(5, random_state=3))
    .reset_index(drop=True)
)

print(f"\nsanity check: {len(sample)} items ({MODEL_NAME})\n")

for _, row in sample.iterrows():
    result = run_b2_qwen(row, llm, omni_dna)

    print("=" * 90)
    print(f"id={result['id']}  type={result['type']}")
    print(f"question: {row['question']}")
    if pd.notna(row.get("sequence")):
        print(f"sequence: {row['sequence']}")
    else:
        print("sequence: (none)")
    print("-" * 90)
    print(result["raw_response"])
    print("-" * 90)
    print(f"parsed -> classification={result['classification']!r}  confidence={result['confidence']!r}  "
          f"gene={result['gene']!r}  function={result['function']!r}  motif={result['motif']!r}")
    print()