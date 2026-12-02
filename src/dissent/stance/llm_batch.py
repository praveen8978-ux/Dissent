import json
import time
from dataclasses import asdict

from groq import RateLimitError

from dissent.stance.base import NEUTRAL, StanceResult
from dissent.stance.cache import StanceCache
from dissent.stance.llm_judge import SYSTEM_PROMPT, LLMStanceJudge, parse_response

BATCH_PROMPT_VERSION = "batch-v1"

BATCH_TEMPLATE = """Claim: {claim}

Passages:
{passages}

For EACH passage, decide whether it SUPPORTS the claim, REFUTES the claim, or is NEUTRAL (unrelated, or not enough to decide).
Judge each passage on its own, only from its text. A passage supports the claim if it reports findings that back it, even if worded differently.
Reply with JSON only:
{{"stances": [{{"id": 1, "label": "SUPPORTS" or "REFUTES" or "NEUTRAL", "confidence": a number from 0 to 1}}, ...]}}
Include every passage id exactly once."""


def parse_batch(text: str, n: int) -> tuple[list[StanceResult], bool]:
    """Returns (one result per passage, whether anything was missing or malformed)."""
    results = [StanceResult(NEUTRAL, 0.0, {}, "missing") for _ in range(n)]
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return results, True
    items = data.get("stances") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return results, True

    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("id")) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < n:
            parsed = parse_response(json.dumps(item))
            if parsed.reason != "parse_error":
                results[idx] = StanceResult(parsed.label, parsed.confidence, {}, "")
    incomplete = any(r.reason == "missing" for r in results)
    return results, incomplete


class BatchLLMStanceJudge(LLMStanceJudge):
    """Labels all passages for one claim in a single API call."""

    def __init__(self, model: str, cache: StanceCache | None = None, min_interval: float = 2.1):
        super().__init__(model, cache, min_interval)
        self.cache_name = f"{model}|{BATCH_PROMPT_VERSION}"
        self.incomplete = 0
        self.tokens = 0

    def _call_batch(self, claim: str, passages: list[str]):
        wait = self.min_interval - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()
        self.calls += 1
        numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=2000,
            response_format={"type": "json_object"},
            extra_body={"reasoning_effort": "low"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": BATCH_TEMPLATE.format(claim=claim, passages=numbered)},
            ],
        )
        if response.usage:
            self.tokens += response.usage.total_tokens
        return parse_batch(response.choices[0].message.content, len(passages))

    def classify_claim(self, claim: str, passages: list[str]) -> list[StanceResult]:
        key = StanceCache.key(self.cache_name, claim, "\x1e".join(passages))
        cached = self.cache.get(key) if self.cache else None
        if cached:
            return [StanceResult(**r) for r in cached["results"]]
        try:
            results, incomplete = self._call_batch(claim, passages)
        except RateLimitError:
            raise SystemExit(
                f"\nGroq daily limit reached after {self.calls} calls ({self.tokens} tokens) this run. "
                "Progress is cached; rerun the same command later to continue."
            )
        if incomplete:
            self.incomplete += 1  # not cached, so it is retried on the next run
        elif self.cache:
            self.cache.put_many({key: {"results": [asdict(r) for r in results]}})
        return results