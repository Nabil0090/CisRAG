import shutil

import pandas as pd

from baselines.adaptive_knn.classifier import DattaAdaptiveKNNSource
from cisrag.routing.router import route
from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.sources.motif_scanner import MotifScannerSource
from cisrag.utils.config import load_all

MODEL = "qwen"


def raw_fields(evidence, K, escalations_used):
    seqcls_result = evidence["seqcls"]
    annlookup_result = evidence["annlookup"]
    motifscan_result = evidence["motifscan"]

    ann_abstained = annlookup_result.metadata.get("abstained", True) if annlookup_result else None
    motif_raw_top = None
    if motifscan_result and motifscan_result.content:
        motif_raw_top = motifscan_result.content[0]["tf_name"]

    return {
        "capabilities_used": ",".join(K),
        "escalations_used": escalations_used,
        "seqcls_raw_label": seqcls_result.content if seqcls_result else None,
        "seqcls_raw_confidence": seqcls_result.score if seqcls_result else None,
        "annlookup_abstained": ann_abstained,
        "annlookup_raw_gene": annlookup_result.content.get("gene") if annlookup_result and not ann_abstained else None,
        "annlookup_raw_type": annlookup_result.content.get("type") if annlookup_result and not ann_abstained else None,
        "annlookup_raw_similarity": annlookup_result.score if annlookup_result else None,
        "motifscan_raw_top_hit": motif_raw_top,
    }


def main():
    cfg = load_all()
    path = f"{cfg['paths']['results']}/b7_datta_knn/{MODEL}_results.csv"
    backup = path.replace(".csv", "_backup.csv")
    shutil.copy(path, backup)
    print(f"backup saved: {backup}")

    res = pd.read_csv(path)
    test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv").set_index("id")

    adaptive_knn = DattaAdaptiveKNNSource({
        "promoter_index": "baselines/adaptive_knn/indices/promoter.index",
        "promoter_labels": "baselines/adaptive_knn/indices/promoter_labels.npy",
        "enhancer_index": "baselines/adaptive_knn/indices/enhancer.index",
        "enhancer_labels": "baselines/adaptive_knn/indices/enhancer_labels.npy",
        "t1": cfg["model"]["t1"],
    })
    kb = KnowledgeBaseSource(cfg["retrieval"])
    motif_scanner = MotifScannerSource(cfg["retrieval_motif"])

    rows = []
    for i, item_id in enumerate(res["id"], 1):
        row = test.loc[item_id]
        evidence, K, escalations_used = route(
            question=row["question"],
            sequence=row.get("sequence"),
            omni_dna=adaptive_knn,
            kb=kb,
            motif_scanner=motif_scanner,
        )
        rows.append(raw_fields(evidence, K, escalations_used))
        if i % 200 == 0:
            print(f"{i}/{len(res)}")

    raw = pd.DataFrame(rows)
    if "escalations" in res.columns:
        mismatches = (res["escalations"].values != raw["escalations_used"].values).sum()
        print(f"\nescalation mismatches vs original run: {mismatches} / {len(res)}")
        if mismatches:
            print("replay not identical to original run — NOT saving, check before trusting")
            return

    for col in raw.columns:
        res[col] = raw[col].values
    res.to_csv(path, index=False)
    print(f"patched {path}")


if __name__ == "__main__":
    main()