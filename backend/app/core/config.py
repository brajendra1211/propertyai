from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    # --- Database ---
    database_url: str = "postgresql://propertyai:propertyai@127.0.0.1:5432/propertyai"

    # --- Claude ---
    # From .env; if empty, the SDK falls back to the ANTHROPIC_API_KEY env var / `ant auth login` profile.
    anthropic_api_key: str | None = None
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "low"  # low | medium | high | xhigh | max  (thinking tokens are billed as output)
    llm_max_tokens: int = 16000
    answer_max_tokens: int = 6000   # Q&A answers are short; caps the cost of one answer
    # Used only when the local (Python) query understanding finds nothing in the library.
    rewrite_model: str = "claude-haiku-5-5"
    # Same question + same sources -> stored answer, no Claude call. 0 = off.
    answer_cache_days: int = 30
    # Upper limit on source text sent with one question (~4 characters per token).
    max_context_chars: int = 24000
    ocr_model: str = "claude-opus-5-5"  # scanned-page transcription

    # --- Embeddings ---
    embedding_provider: str = "local"  # local | fake (tests only)
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    # --- Retrieval ---
    retrieval_top_k: int = 8
    retrieval_candidates: int = 30  # per search leg, before fusion
    # Chunks below this cosine similarity are not sent to Claude. Calibrated for bge-m3 on a
    # small sample; re-tune with evals/run_eval.py once the real acts are loaded.
    retrieval_min_similarity: float = 0.50
    reranker_enabled: bool = True
    # Rewrite Hinglish / everyday questions into legal search queries before retrieval (one small Claude call).
    query_rewrite_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # --- Chunking ---
    chunk_max_chars: int = 3000
    chunk_overlap_chars: int = 300

    # --- Auth ---
    # Comma separated "api_key:tenant_id" pairs, e.g. "k_abc123:firm_a,k_def456:firm_b"
    api_keys: str = ""
    # Admin panel at /admin. Empty = admin panel disabled.
    admin_password: str = ""
    admin_session_hours: int = 12

    # --- Website sign-in (mobile number + OTP) ---
    # fixed: no SMS is sent and the code is always OTP_FIXED_CODE (testing only: anyone can sign in
    # to any number). Add a real SMS provider before giving the site to clients.
    otp_provider: str = "fixed"
    otp_fixed_code: str = "123456"
    otp_secret: str = ""            # HMAC key for stored codes; derived from ADMIN_PASSWORD if empty
    signup_enabled: bool = True     # new numbers can register themselves
    signup_daily_limit: int = 10    # questions + reviews per day for self-registered users

    upload_dir: Path = ROOT_DIR / "data" / "uploads"

    def api_key_map(self) -> dict[str, str]:
        pairs = [p.strip() for p in self.api_keys.split(",") if p.strip()]
        return dict(p.split(":", 1) for p in pairs)


@lru_cache
def get_settings() -> Settings:
    return Settings()
