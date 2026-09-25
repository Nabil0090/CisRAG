import faiss
import pandas as pd

from baselines.adaptive_knn.classifier import DattaAdaptiveKNNSource, hybrid_vector
from cisrag.utils.config import load_all


def main():
    cfg = load_all()

    model = DattaAdaptiveKNNSource({
        "promoter_index": "baselines/adaptive_knn/indices/promoter.index",
        "promoter_labels": "baselines/adaptive_knn/indices/promoter_labels.npy",
        "enhancer_index": "baselines/adaptive_knn/indices/enhancer.index",
        "enhancer_labels": "baselines/adaptive_knn/indices/enhancer_labels.npy",
        "t1": cfg["model"]["t1"],
    })

    test = pd.read_csv(cfg["paths"]["data_eval"] + "/test.csv")
    type_a = test[test["type"] == "A"]

    sample = pd.concat([
        type_a[type_a["is_promoter"] == 1].head(3),
        type_a[type_a["is_enhancer"] == 1].head(3),
        type_a[(type_a["is_promoter"] == 0) & (type_a["is_enhancer"] == 0)].head(2),
    ])

    first_row_id = sample.iloc[0]["id"]

    for _, row in sample.iterrows():
        result = model.classify(row["sequence"])
        truth = f"promoter={row['is_promoter']}, enhancer={row['is_enhancer']}"
        print(f"id={row['id']}  pred={result.content}  conf={result.score:.3f}  "
              f"escalate={result.metadata['escalate']}  truth=({truth})")

        if row["id"] == first_row_id:
            head = model.promoter_head if row["is_promoter"] == 1 else model.enhancer_head
            vec = hybrid_vector(row["sequence"]).reshape(1, -1)
            faiss.normalize_L2(vec)
            sims, idx = head.index.search(vec, head.initial_k)
            print("  raw similarities:", sims[0])
            print("  neighbor labels:", head.labels[idx[0]])


if __name__ == "__main__":
    main()