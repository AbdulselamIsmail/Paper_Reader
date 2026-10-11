import re
import unicodedata
from pathlib import Path

import pymupdf as fitz



def norm(s: str) -> str:
    """Normalise text so quote matching survives PDF quirks."""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u00ad", "")
    s = re.sub(r"-\s*\n\s*", "", s)  # de-hyphenate line breaks
    s = re.sub(r"\s*\[[\d,;\s]+\]", "", s)  # strip citation refs like [51] or [1, 2]
    s = s.replace("\u00d7", " ").replace("\u00b7", " ")  # × and · to space
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\s+", " ", s)
    return s.lower().strip()


def load_paper(pdf: Path):
    """Return (text with page markers for the LLM, list of normalised page texts)."""
    doc = fitz.open(pdf)
    pages = [p.get_text() for p in doc]
    llm_text = "\n".join(f"[[PAGE {i + 1}]]\n{t}" for i, t in enumerate(pages))
    return llm_text, [norm(t) for t in pages]


def find_page(quote: str, pages_norm: list[str]):
    q = norm(quote)
    for i, p in enumerate(pages_norm):
        if q and q in p:
            return i + 1
    return None


def programmatic_check(rows: list, pages_norm: list[str]):
    """Cheap, deterministic hallucination filter: every quote must exist in the paper."""
    full = " ".join(pages_norm)
    errors = []
    for i, row in enumerate(rows):
        for field, ev in row:
            if not ev.quote.strip():
                errors.append(f"Row {i}: field '{field}' has no supporting quote.")
            elif norm(ev.quote) not in full:
                errors.append(
                    f"Row {i}: quote for '{field}' was NOT found verbatim in the paper: "
                    f"\"{ev.quote[:120]}\". Quote exactly or correct the value."
                )
    return errors
