"""
Complete Configuration
"""
import os
from typing import Dict

# ==================== DATABASE CREDENTIALS ====================

DATABASE_CREDENTIALS = {
    "tenant_1": {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", 5432)),
        "database": os.getenv("DB_NAME", "querymax_demo"),
        "user": os.getenv("DB_USER", "postgres"),
        "password": os.getenv("DB_PASSWORD", "Karthik@1234"),
        "tenant_id": "tenant_1"
    },
    "tenant_2": {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", 5432)),
        "database": os.getenv("DB_NAME", "querymax_demo"),
        "user": os.getenv("DB_USER", "postgres"),
        "password": os.getenv("DB_PASSWORD", "Karthik@1234"),
        "tenant_id": "tenant_2"
    }
}
# ==================== LLM SETTINGS ====================

QWEN_MODEL = "qwen2.5:3b-instruct"
OLLAMA_BASE_URL = "http://localhost:11434"

# ==================== EMBEDDINGS ====================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# ==================== CACHE SETTINGS ====================

SEMANTIC_CACHE_THRESHOLD = 0.85  # 85% similarity for cache hit
CACHE_MAX_SIZE = 10000
CACHE_TTL_HOURS = 24

# ==================== REDIS ====================

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = 0

# ==================== SCHEMA RAG ====================

AUTO_EXTRACT_SCHEMA = True
SCHEMA_REFRESH_HOURS = 168  # 7 days

# ==================== SECURITY ====================

MAX_QUERY_LENGTH = 2000
MAX_RESULT_ROWS = 10000
STATEMENT_TIMEOUT_SECONDS = 30

# ==================== API ====================

API_HOST = "0.0.0.0"
API_PORT = 8000
API_RELOAD = True  # Dev mode