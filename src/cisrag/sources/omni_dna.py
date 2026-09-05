from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cisrag.sources.base import Source, SourceResult

FUSION_TABLE = {
    (1, 0): "pro",
    (0, 1): "enh",
    (0, 0): "nei",
    (1, 1): "dual",
}


@dataclass
class HeadOutput:
    positive_prob: float
    predicted: int


class _BinaryHead:
    def __init__(self, checkpoint_dir: str, device: torch.device, max_length: int):
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint_dir, trust_remote_code=True
        ).to(device)
        self.model.eval()
        self.device = device
        self.max_length = max_length

    @torch.no_grad()
    def predict(self, sequence: str) -> HeadOutput:
        inputs = self.tokenizer(
            sequence,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        inputs.pop("token_type_ids", None)

        logits = self.model(**inputs).logits.squeeze(0)
        probs = F.softmax(logits, dim=-1)
        positive_prob = probs[1].item()
        predicted = int(positive_prob > 0.5)
        return HeadOutput(positive_prob=positive_prob, predicted=predicted)


class OmniDNASource(Source):
    name = "omni_dna"

    def __init__(self, cfg: dict):
        promoter_dir = cfg["promoter_checkpoint"]
        enhancer_dir = cfg["enhancer_checkpoint"]

        if not Path(promoter_dir).exists() or not Path(enhancer_dir).exists():
            raise FileNotFoundError(
                f"checkpoints missing: {promoter_dir} / {enhancer_dir}"
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = cfg["max_length"]
        self.t1 = cfg.get("t1", 0.85)

        self.promoter_head = _BinaryHead(promoter_dir, self.device, self.max_length)
        self.enhancer_head = _BinaryHead(enhancer_dir, self.device, self.max_length)

    def is_available(self) -> bool:
        return True

    def classify(self, sequence: str) -> SourceResult:
        p = self.promoter_head.predict(sequence)
        e = self.enhancer_head.predict(sequence)

        label = FUSION_TABLE[(p.predicted, e.predicted)]

        if label == "pro":
            confidence = p.positive_prob
        elif label == "enh":
            confidence = e.positive_prob
        elif label == "nei":
            confidence = min(1 - p.positive_prob, 1 - e.positive_prob)
        else:
            confidence = min(p.positive_prob, e.positive_prob)

        escalate = (label == "dual") or (confidence < self.t1)

        return SourceResult(
            content=label,
            score=confidence,
            source_name=self.name,
            metadata={
                "escalate": escalate,
                "promoter_prob": p.positive_prob,
                "enhancer_prob": e.positive_prob,
            },
        )

    def query(self, input_data: str) -> SourceResult:
        return self.classify(input_data)