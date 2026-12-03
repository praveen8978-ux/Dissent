<div align="center">

# Dissent

**Claim verification that shows where the evidence disagrees, instead of hiding it.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-dense%20retrieval-0467DF)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-sentence--transformers-FFD21E?logo=huggingface&logoColor=black)
![Groq](https://img.shields.io/badge/LLM-gpt--oss--20b%20on%20Groq-F55036)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

</div>

---

## The problem

A normal RAG system retrieves a few passages and asks an LLM *"is this claim true?"*. It gets **one answer back**, even when the sources disagree with each other. On real topics where the evidence is split, it still confidently picks a side.

**Dissent** labels every retrieved passage as **supports**, **refutes** or **neutral**, adds up the evidence on each side, and returns one of four verdicts:

| Verdict | Meaning |
|---|---|
| ✅ `SUPPORTED` | The evidence mostly backs the claim |
| ❌ `REFUTED` | The evidence mostly goes against the claim |
| ⚖️ `CONTESTED` | Strong evidence on **both** sides |
| ❔ `NOT_ENOUGH_INFO` | Not enough relevant evidence to decide |

## Headline results

All numbers are measured, with 95% bootstrap confidence intervals in [`results/metrics.csv`](results/metrics.csv). Every threshold was tuned on a training or tuning split, then applied **once** to the held-out split.

- **Says "contested" when sources really disagree.** On Climate-FEVER claims where the evidence is disputed, single-answer RAG picks a side **72.7%** of the time; Dissent does so **57.1%** of the time. That is **15.6 points fewer** (95% CI 3.9 to 28.6). The baseline never outputs "contested" at all; Dissent's contested label has **65.8% precision**.
- **Higher macro-F1 on disputed data:** **0.461 vs 0.306** for single-answer RAG on Climate-FEVER (200 test claims).
- **Same accuracy as standard RAG on clean data.** On SciFact the two are statistically tied (macro-F1 0.722 vs 0.697, difference not significant). But the baseline gives a definite yes/no on claims that have *no* real evidence **16.1 points more often** (95% CI 8.0 to 25.0).
- **Calibration fixes the cheap model.** Calibrating the free NLI stance model raised its macro-F1 from **0.581 to 0.744**.
- **Cost/accuracy dial.** A hybrid that sends only the claims the NLI model is unsure about to the LLM gets **0.691 macro-F1 with 36% fewer LLM calls**.

## How it works

```mermaid
flowchart LR
    A[Claim] --> B[Retrieve<br/>BGE-small + FAISS]
    B --> C[Top-5 passages]
    C --> D{Stance per passage}
    D -->|cheap| E[DeBERTa-v3 NLI<br/>+ calibration]
    D -->|accurate| F[gpt-oss-20b<br/>one batched call]
    E --> G[Weigh evidence<br/>support vs refute]
    F --> G
    G --> H[SUPPORTED / REFUTED /<br/>CONTESTED / NOT_ENOUGH_INFO]
```

1. **Chunk the corpus** into 3-sentence windows that overlap by one sentence.
2. **Retrieve** with four options benchmarked: BM25, dense (`BAAI/bge-small-en-v1.5` + FAISS), hybrid (reciprocal rank fusion), and hybrid + cross-encoder rerank.
3. **Label each passage's stance** with either:
   - `cross-encoder/nli-deberta-v3-base`, calibrated with per-class biases learned on the train split (free, no API calls), or
   - an LLM judge (`openai/gpt-oss-20b` on Groq) that labels all 5 passages in **one batched JSON call**, with caching, rate limiting and safe handling of malformed output.
4. **Aggregate.** Sum the support mass `S` and refute mass `R`. If there is too little evidence the verdict is `NOT_ENOUGH_INFO`. If the evidence is evenly split, meaning conflict score `1 − |S − R| / (S + R)` is high and both sides are strong enough, the verdict is `CONTESTED`. Otherwise the larger side wins.

## Detailed results

### Retrieval: SciFact dev (188 claims)

| Method | Recall@5 | Recall@10 | MRR | Latency / query |
|---|---:|---:|---:|---:|
| BM25 | 0.837 | 0.916 | 0.751 | 38 ms |
| **Dense (chosen)** | **0.942** | **0.978** | 0.846 | **25 ms** |
| Hybrid (RRF) | 0.926 | 0.957 | 0.840 | 80 ms |
| Hybrid + rerank | 0.931 | 0.967 | **0.873** | 1,240 ms |

Dense retrieval was chosen on the **train** split. Reranking matched it on recall but was about **50× slower**.

### Stance labelling: SciFact dev (323 claim–passage pairs)

| Model | Macro-F1 | LLM calls |
|---|---:|---:|
| DeBERTa-v3 NLI (raw) | 0.581 | 0 |
| DeBERTa-v3 NLI (calibrated) | 0.744 | 0 |
| gpt-oss-20b judge | **0.867** | 1 per pair |

### Verdicts: SciFact dev (300 claims)

| System | Macro-F1 | Accuracy | LLM calls per 1,000 claims |
|---|---:|---:|---:|
| Dissent: NLI only | 0.577 | 0.593 | 0 |
| Dissent: hybrid router | 0.691 | 0.710 | 637 |
| **Dissent: LLM batch** | **0.722** | **0.740** | 1,000 |
| Single-answer RAG baseline | 0.697 | 0.710 | 1,000 |

<p align="center">
  <img src="results/plots/hybrid_curve.png" width="560" alt="Verdict macro-F1 vs share of claims sent to the LLM">
</p>

The hybrid router sends the claims the NLI model is least sure about to the LLM. Its threshold was picked on train so that F1 stays within 0.02 of pure-LLM, then applied once to dev.

### Disputed evidence: Climate-FEVER (200 test claims, 77 disputed)

| System | Macro-F1 | Picks a side on disputed claims ↓ | Contested precision | Contested recall |
|---|---:|---:|---:|---:|
| Single-answer RAG | 0.306 | 72.7% | n/a (never says contested) | 0.0% |
| Dissent: NLI | 0.356 | 51.9% | 48.2% | 16.9% |
| **Dissent: LLM batch** | **0.461** | 57.1% | **65.8%** | **32.5%** |

## Project structure

```
src/dissent/
├── retrieval/    # chunking, BM25, dense (FAISS), RRF fusion, cross-encoder rerank, stance-diverse top-k
├── stance/       # NLI classifier, calibration, LLM judge, batched LLM judge, SQLite cache
├── verdict/      # evidence aggregation → SUPPORTED / REFUTED / CONTESTED / NOT_ENOUGH_INFO
├── baseline/     # single-answer RAG baseline for comparison
└── evaluation/   # metrics, bootstrap confidence intervals, results logging
scripts/          # data download + one evaluation script per experiment
results/          # metrics.csv, tuned parameters, plots
tests/            # pytest unit tests
```

## Run it yourself

```bash
git clone https://github.com/praveen8978-ux/Dissent.git
cd Dissent
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

# Data
python scripts/download_data.py            # SciFact
python scripts/download_climate_fever.py   # Climate-FEVER

# LLM judge (free Groq API key)
export GROQ_API_KEY=your_key               # Windows: set GROQ_API_KEY=your_key

# Experiments
python scripts/eval_retrieval.py
python scripts/calibrate_nli.py
python scripts/eval_stance.py
python scripts/eval_verdict.py
python scripts/eval_verdict_llm.py
python scripts/eval_hybrid.py
python scripts/eval_baseline.py
python scripts/eval_verdict_cf_llm.py

# Tests
pytest
```

All models are free and download from Hugging Face on first run. The LLM judge runs on Groq's free tier. Stance labels are cached in SQLite, so re-running an experiment does not repeat API calls.

## What I learned

- **Calibration matters more than model size.** A few bias terms learned on train turned a weak NLI model into a usable one.
- **Measure before you add complexity.** The fancier hybrid + rerank retriever did not beat plain dense retrieval enough to justify being 50× slower.
- **Honest evaluation.** Every threshold is fixed on train or tune data before touching the test split, and every claim above comes with a confidence interval, including the result where Dissent only **ties** the baseline.

## Author

**Praveen Reddy** · B.Tech CSE, VIT-AP
[LinkedIn](https://www.linkedin.com/in/praveen-beeram-2a9276298/) · [GitHub](https://github.com/praveen8978-ux)
