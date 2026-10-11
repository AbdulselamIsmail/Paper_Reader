import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Load environment variables from .env file
load_dotenv(Path(__file__).resolve().parent / ".env")

# ----------------------------- CONFIG ---------------------------------
CLASSIFIER_MODEL = "gemini-3.1-flash-lite"
EXTRACTOR_MODEL = "gemini-3.5-flash-lite"
VERIFIER_MODEL = "gemini-3.7-flash"  # stronger reasoning model for verification
MAX_RETRIES = 3

PDF_DIR = Path("papers")
PROMPT_DIR = Path("prompts")
OUT_DIR = Path("output")
LOG_DIR = OUT_DIR / "logs"
RESULTS_FILE = OUT_DIR / "results.jsonl"
REVIEW_FILE = OUT_DIR / "needs_review.jsonl"

_client = None


def get_client() -> genai.Client:
    """Return a lazily-initialized Google GenAI client."""
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable is not set.\n"
                "Please add it to the .env file (GEMINI_API_KEY=your_key) or set it via: $env:GEMINI_API_KEY = 'your_key'"
            )
        _client = genai.Client(api_key=api_key)
    return _client


def __getattr__(name: str):
    if name == "client":
        return get_client()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
