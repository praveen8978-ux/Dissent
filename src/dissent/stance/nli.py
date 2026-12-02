from dataclasses import asdict

import numpy as np
from sentence_transformers import CrossEncoder

from dissent.stance.base import NEUTRAL, REFUTES, SUPPORTS, StanceResult
from dissent.stance.cache import StanceCache

NLI_TO_STANCE = {"entailment": SUPPORTS, "contradiction": REFUTES, "neutral": NEUTRAL}


class NLIStanceClassifier:
    def __init__(self, model_name: str, cache: StanceCache | None = None, batch_size: int = 16):
        self.model_name = model_name
        self.model = CrossEncoder(model_name)
        self.cache = cache
        self.batch_size = batch_size
        config = getattr(self.model, "config", None) or self.model.model.config
        self.labels = [NLI_TO_STANCE[config.id2label[i].lower()] for i in range(len(config.id2label))]

    def classify(self, pairs: list[tuple[str, str]]) -> list[StanceResult]:
        """pairs = [(claim, passage), ...]"""
        results: list[StanceResult | None] = [None] * len(pairs)
        todo = []
        for i, (claim, passage) in enumerate(pairs):
            cached = self.cache.get(StanceCache.key(self.model_name, claim, passage)) if self.cache else None
            if cached:
                results[i] = StanceResult(**cached)
            else:
                todo.append(i)

        if todo:
            # NLI convention: premise first (the passage), hypothesis second (the claim)
            logits = self.model.predict(
                [(pairs[i][1], pairs[i][0]) for i in todo],
                batch_size=self.batch_size,
                show_progress_bar=len(todo) > 50,
            )
            logits = np.asarray(logits, dtype=float)
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)

            new_entries = {}
            for row, i in zip(probs, todo):
                best = int(row.argmax())
                result = StanceResult(
                    label=self.labels[best],
                    confidence=float(row[best]),
                    probs={label: float(p) for label, p in zip(self.labels, row)},
                )
                results[i] = result
                if self.cache:
                    claim, passage = pairs[i]
                    new_entries[StanceCache.key(self.model_name, claim, passage)] = asdict(result)
            if self.cache:
                self.cache.put_many(new_entries)

        return results