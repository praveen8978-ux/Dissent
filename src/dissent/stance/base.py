from dataclasses import dataclass, field

SUPPORTS = "SUPPORTS"
REFUTES = "REFUTES"
NEUTRAL = "NEUTRAL"
STANCES = [SUPPORTS, REFUTES, NEUTRAL]

# SciFact gold labels -> our stance labels
SCIFACT_TO_STANCE = {"SUPPORT": SUPPORTS, "CONTRADICT": REFUTES}


@dataclass
class StanceResult:
    label: str
    confidence: float
    probs: dict[str, float] = field(default_factory=dict)
    reason: str = ""