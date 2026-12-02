from pathlib import Path

# src/dissent/config.py -> parents[2] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
SCIFACT_DIR = DATA_DIR / "scifact"
RESULTS_DIR = PROJECT_ROOT / "results"
INDEX_DIR = DATA_DIR / "index"

SEED = 42

# Chunking: groups of 3 sentences, overlapping by 1
CHUNK_SIZE = 3
CHUNK_OVERLAP = 1

# Models (all free, downloaded from Hugging Face on first run)
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieval settings
RETRIEVAL_POOL = 200   # how many chunks each retriever returns
RRF_K = 60             # standard constant for reciprocal rank fusion
RERANK_TOP = 50        # how many fused chunks the cross-encoder rescores

# Chosen on train split (Stage 1): dense ties rerank at ~45x lower latency
RETRIEVER_METHOD = "dense"

# Stance
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
STANCE_CACHE = DATA_DIR / "cache" / "stance.sqlite"

# LLM judge (Groq free tier)
LLM_MODEL = "openai/gpt-oss-20b"
LLM_MIN_INTERVAL = 2.1   # seconds between calls (~28 per minute, under the free limit)
# Verdict
VERDICT_TOP_K = 5   # passages per claim that get a stance label

# Climate-FEVER
CLIMATE_FEVER_DIR = DATA_DIR / "climate_fever"
CLIMATE_FEVER_URL = "https://raw.githubusercontent.com/tdiggelm/climate-fever-dataset/main/dataset/climate-fever.jsonl"
CF_TUNE_FRACTION = 0.5   # Climate-FEVER ships one split; we make tune/test ourselves