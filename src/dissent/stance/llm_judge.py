import json
import os
import time
from dataclasses import asdict

from groq import Groq

from dissent.stance.base import NEUTRAL, REFUTES, STANCES, SUPPORTS, StanceResult
from dissent.stance.cache import StanceCache

# Bump this if you ever change the prompt, so old cached answers aren't reused
PROMPT_VERSION = "v1"

SYSTEM_PROMPT = "You are a careful scientific fact-checker. You decide the stance of a passage toward a claim."

USER_TEMPLATE = """Claim: {claim}

Passage: {passage}

Does the passage SUPPORT the claim, REFUTE the claim, or is it NEUTRAL (unrelated, or not enough to decide)?
Judge only from the passage. A passage supports the claim if it reports findings that back it, even if worded differently.
Reply with JSON only:
{{"label": "SUPPORTS" or "REFUTES" or "NEUTRAL", "confidence": a number from 0 to 1, "reason": "one short sentence"}}"""


def parse_response(text: str) -> StanceResult:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return StanceResult(NEUTRAL, 0.0, {}, "parse_error")

    label = str(data.get("label", "")).upper().strip()
    label = {"SUPPORT": SUPPORTS, "REFUTE": REFUTES}.get(label, label)
    if label not in STANCES:
        return StanceResult(NEUTRAL, 0.0, {}, "parse_error")

    try:
        confidence = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = min(max(confidence, 0.0), 1.0)
    return StanceResult(label, confidence, {}, str(data.get("reason", ""))[:300])


class LLMStanceJudge:
    def __init__(self, model: str, cache: StanceCache | None = None, min_interval: float = 2.1):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set. See the setup steps.")
        self.client = Groq(api_key=api_key, max_retries=5)
        self.model = model
        self.cache_name = f"{model}|{PROMPT_VERSION}"
        self.cache = cache
        self.min_interval = min_interval
        self._last_call = 0.0
        self.calls = 0

    def _call(self, claim: str, passage: str) -> StanceResult:
        wait = self.min_interval - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()
        self.calls += 1
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=1000,  # reasoning models need room to think before the JSON
            response_format={"type": "json_object"},
            extra_body={"reasoning_effort": "low"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(claim=claim, passage=passage)},
            ],
        )
        return parse_response(response.choices[0].message.content)

    def classify(self, pairs: list[tuple[str, str]]) -> list[StanceResult]:
        results = []
        for i, (claim, passage) in enumerate(pairs, start=1):
            key = StanceCache.key(self.cache_name, claim, passage)
            cached = self.cache.get(key) if self.cache else None
            if cached:
                results.append(StanceResult(**cached))
                continue
            result = self._call(claim, passage)
            if self.cache:
                self.cache.put_many({key: asdict(result)})  # save immediately
            results.append(result)
            if i % 25 == 0:
                print(f"  {i}/{len(pairs)} done ({self.calls} API calls this run)")
        return results