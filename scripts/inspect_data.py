from collections import Counter

from dissent.data.scifact import load_claims, load_corpus

docs = load_corpus()
print(f"Corpus: {len(docs)} abstracts")

for split in ["train", "dev"]:
    claims = load_claims(split)
    counts = Counter(c.verdict for c in claims)
    print(f"{split}: {len(claims)} claims -> {dict(counts)}")

example = next(c for c in load_claims("dev") if c.evidence)
print("\nExample claim:", example.text)
print("Gold evidence docs:", example.evidence)