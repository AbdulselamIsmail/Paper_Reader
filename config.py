import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from rate_limiter import ModelLimits

# Load environment variables from .env file
load_dotenv(Path(__file__).resolve().parent / ".env")

# ----------------------------- CONFIG ---------------------------------
CLASSIFIER_MODEL = "gemini-3.1-flash-lite"
EXTRACTOR_MODEL = "gemini-3.6-flash"
VERIFIER_MODEL = "gemini-3.6-flash"  # capable model with 1,500 RPD quota
MAX_RETRIES = 3
DEFAULT_WORKERS = 2  # default parallel workers, overridable via CLI --workers

PDF_DIR = Path("papers")
PROMPT_DIR = Path("prompts")
OUT_DIR = Path("output")
LOG_DIR = OUT_DIR / "logs"
RESULTS_FILE = OUT_DIR / "results.jsonl"
REVIEW_FILE = OUT_DIR / "needs_review.jsonl"

# Per-model rate limits (free tier defaults — adjust to your tier).
# Check your actual limits at: https://aistudio.google.com/rate-limit
RATE_LIMITS: dict[str, ModelLimits] = {
    "gemini-3.6-flash":      ModelLimits(
        rpm=int(os.environ.get("RATE_LIMIT_3_6_FLASH_RPM", 5)),
        rpd=int(os.environ.get("RATE_LIMIT_3_6_FLASH_RPD", 20)),
    ),
    "gemini-3.8-flash":      ModelLimits(
        rpm=int(os.environ.get("RATE_LIMIT_3_8_RPM", 5)),
        rpd=int(os.environ.get("RATE_LIMIT_3_8_RPD", 20)),
    ),
    "gemini-3.5-flash-lite": ModelLimits(
        rpm=int(os.environ.get("RATE_LIMIT_3_5_RPM", 30)),
        rpd=int(os.environ.get("RATE_LIMIT_3_5_RPD", 1500)),
    ),
    "gemini-3.1-flash-lite": ModelLimits(
        rpm=int(os.environ.get("RATE_LIMIT_3_1_RPM", 30)),
        rpd=int(os.environ.get("RATE_LIMIT_3_1_RPD", 1500)),
    ),
}


def get_api_keys() -> list[str]:
    """Load all available API keys from environment.

    Reads GEMINI_API_KEYS (comma-separated) first.
    Falls back to single GEMINI_API_KEY / GOOGLE_API_KEY.
    """
    multi = os.environ.get("GEMINI_API_KEYS", "")
    if multi.strip():
        keys = [k.strip() for k in multi.split(",") if k.strip()]
        if keys:
            return keys
    # Fallback to single key
    single = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if single:
        return [single]
    raise ValueError(
        "No API keys found.\n"
        "Set GEMINI_API_KEYS=key1,key2,... (comma-separated) in .env for parallel processing,\n"
        "or GEMINI_API_KEY=your_key for single-key mode."
    )


def create_client(api_key: str) -> genai.Client:
    """Create a new genai Client with the given key (process-safe)."""
    return genai.Client(api_key=api_key)
