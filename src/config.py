from pathlib import Path

# -------------------------
# FOLDERS (NO CLI ARGS)
# -------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "input_pdfs"
OUTPUT_DIR = PROJECT_ROOT / "output"

# -------------------------
# CHUNKING MODE:
# "heading_paragraph"  OR  "heading_semantic"
# -------------------------
CHUNK_MODE = "heading_paragraph"
#CHUNK_MODE = "heading_semantic"

# -------------------------
# Chunk sizing (rough token estimation)
# -------------------------
TARGET_TOKENS = 600
MAX_TOKENS = 1400
MIN_TOKENS = 50

# -------------------------
# Semantic chunk settings
# -------------------------
SEMANTIC_EMBED_MODEL = "BAAI/bge-m3"
SEMANTIC_SIM_THRESHOLD = 0.55       # lower => more splits
SEMANTIC_MAX_SENTENCES_PER_CHUNK = 80

# -------------------------
# Q&A generation (offline via Ollama)
# -------------------------
ENABLE_QA_GENERATION = True
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "llama3.1:8b"  # change to your local model
QA_PER_CHUNK = 6                      # how many QAs to generate per chunk
MAX_CHUNKS_FOR_QA = 999999            # limit if you want (e.g., 200)

# Output formats
WRITE_JSONL = True
WRITE_CSV = True

