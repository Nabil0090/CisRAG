import pandas as pd

from cisrag.pipeline.b1.qwen import run_b1_qwen, MODEL_NAME
from cisrag.pipeline.llm import OllamaLLM
from cisrag.utils.config import load_all

cfg = load_all()
llm = OllamaLLM({**cfg["pipeline"], "model": MODEL_NAME})

test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")

sample = (
    test.groupby("type", group_keys=False)
    .apply(lambda g: g.sample(5, random_state=3))
    .reset_index(drop=True)
)

print(f"sanity check: {len(sample)} items ({MODEL_NAME})\n")

for _, row in sample.iterrows():
    result = run_b1_qwen(row, llm)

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
    print(f"parsed -> classification={result['classification']!r}  gene={result['gene']!r}  "
          f"function={result['function']!r}  motif={result['motif']!r}")
    print()