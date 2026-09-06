from pathlib import Path

from cisrag.pipeline.llm import OllamaLLM
from cisrag.pipeline.parsing import parse_structured_answer
from cisrag.pipeline.b1.prompts import B1_SYSTEM_PROMPT, build_b1_user_prompt
from cisrag.utils.logging import get_logger

log = get_logger("b1_qwen")

MODEL_NAME = "qwen2.5:7b-instruct"
CHECKPOINT_EVERY = 50


def run_b1_qwen(row, llm):
    user = build_b1_user_prompt(row["question"], sequence=row.get("sequence"))
    response = llm.generate(system_prompt=B1_SYSTEM_PROMPT, user_prompt=user)
    parsed = parse_structured_answer(response)

    return {
        "id": row["id"],
        "type": row["type"],
        "mode": "B1",
        "model": MODEL_NAME,
        "question": row["question"],
        "raw_response": response,
        "classification": parsed["classification"],
        "confidence": parsed["confidence"],
        "gene": parsed["gene"],
        "function": parsed["function"],
        "motif": parsed["motif"],
    }


if __name__ == "__main__":
    import pandas as pd

    from cisrag.utils.config import load_all

    cfg = load_all()
    llm = OllamaLLM({**cfg["pipeline"], "model": MODEL_NAME})

    test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")

    out_dir = Path(cfg["paths"]["results"]) / "b1"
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
    log.info("running B1 (%s) on %d remaining items (of %d total)", MODEL_NAME, len(remaining), len(test))

    for i, (_, row) in enumerate(remaining.iterrows(), 1):
        result = run_b1_qwen(row, llm)
        results.append(result)

        if i % CHECKPOINT_EVERY == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)
            log.info("checkpoint: %d/%d done this run (%d total saved)", i, len(remaining), len(results))

    pd.DataFrame(results).to_csv(out_path, index=False)
    log.info("saved %s (%d rows total)", out_path, len(results))