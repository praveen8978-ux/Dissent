import json
import time

from groq import RateLimitError

from dissent.data.labels import NOT_ENOUGH_INFO, REFUTED, SUPPORTED
from dissent.stance.cache import StanceCache
from dissent.stance.llm_judge import LLMStanceJudge

BASELINE_PROMPT_VERSION = "baseline-v1"

BASELINE_SYSTEM = "You answer questions using the retrieved passages provided."

BASELINE_TEMPLATE = """Passages:
{passages}

Given these passages, is the following claim true?
Claim: {claim}

Answer YES, NO, or UNSURE.
Reply with JSON only: {{"answer": "YES" or "NO" or "UNSURE"}}"""

ANSWER_TO_VERDICT = {"YES": SUPPORTED, "NO": REFUTED, "UNSURE": NOT_ENOUGH_INFO}


def parse_answer(text: str) -> str | None:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    return ANSWER_TO_VERDICT.get(str(data.get("answer", "")).upper().strip())


class SingleAnswerRAG(LLMStanceJudge):
    """Standard RAG: one prompt, one answer, no stance labelling."""

    def __init__(self, model: str, cache: StanceCache | None = None, min_interval: float = 2.1):
        super().__init__(model, cache, min_interval)
        self.cache_name = f"{model}|{BASELINE_PROMPT_VERSION}"
        self.tokens = 0
        self.incomplete = 0

    def answer(self, claim: str, passages: list[str]) -> str:
        key = StanceCache.key(self.cache_name, claim, "\x1e".join(passages))
        cached = self.cache.get(key) if self.cache else None
        if cached:
            return cached["verdict"]

        wait = self.min_interval - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()
        self.calls += 1
        numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                max_tokens=1000,
                response_format={"type": "json_object"},
                extra_body={"reasoning_effort": "low"},
                messages=[
                    {"role": "system", "content": BASELINE_SYSTEM},
                    {"role": "user", "content": BASELINE_TEMPLATE.format(claim=claim, passages=numbered)},
                ],
            )
        except RateLimitError:
            raise SystemExit(
                f"\nGroq daily limit reached after {self.calls} calls ({self.tokens} tokens) this run. "
                "Progress is cached; rerun the same command later to continue."
            )
        if response.usage:
            self.tokens += response.usage.total_tokens

        verdict = parse_answer(response.choices[0].message.content)
        if verdict is None:
            self.incomplete += 1  # not cached, retried next run
            return NOT_ENOUGH_INFO
        if self.cache:
            self.cache.put_many({key: {"verdict": verdict}})
        return verdict