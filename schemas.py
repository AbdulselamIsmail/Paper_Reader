import re
from pathlib import Path
from pydantic import BaseModel, create_model


# ------------------- SCHEMA: base models -------------------
class Evidence(BaseModel):
    value: str  # the extracted value
    quote: str  # VERBATIM text from the paper supporting the value


class ExtractionResult(BaseModel):
    rows: list  # will be overridden per-label with the correct Row type


class ClassifyResult(BaseModel):
    label: str  # "attack" | "defense" | "both"
    justification: str


class RowVerdict(BaseModel):
    row_index: int
    supported: bool
    issue: str  # empty if supported, otherwise specific and actionable


class VerifyResult(BaseModel):
    verdicts: list[RowVerdict]
    missed_methods: list[str]  # methods present in the paper but absent from rows


# ------------------- DYNAMIC ROW BUILDER -------------------
_row_cache: dict[str, type[BaseModel]] = {}
_extraction_cache: dict[str, type[BaseModel]] = {}


def _slugify(header: str) -> str:
    """Turn a table header like 'Visual/Audio Metrics' into 'visual_audio_metrics'."""
    s = header.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def parse_columns_from_prompt(prompt_path: Path) -> list[tuple[str, str]]:
    """Extract (field_name, display_header) pairs from the markdown table in a prompt file.
    
    Looks for the first line starting with '|' that has content (not just
    separators like :--- ). Returns slugified field names paired with
    the original header text.
    """
    text = prompt_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        # Skip separator lines (| :--- | :--- | ...)
        if re.match(r"^\|[\s:_\-|]+\|$", line):
            continue
        # Check this is the header line (contains actual text, not placeholder examples)
        headers = [h.strip() for h in line.strip("|").split("|")]
        # The example/template row typically has [ ] brackets — skip it
        if any(h.startswith("[") for h in headers):
            continue
        return [(_slugify(h), h) for h in headers if h]
    raise ValueError(f"Could not find a table header in {prompt_path}")


def get_row_model(label: str, prompt_dir: Path = None) -> type[BaseModel]:
    """Return (or create & cache) a dynamic Pydantic Row model for this label."""
    if label in _row_cache:
        return _row_cache[label]

    if prompt_dir is None:
        from config import PROMPT_DIR
        prompt_dir = PROMPT_DIR

    prompt_path = prompt_dir / f"{label}.txt"
    columns = parse_columns_from_prompt(prompt_path)

    # Build field definitions: each column is an Evidence field
    fields = {slug: (Evidence, ...) for slug, _display in columns}

    RowModel = create_model(f"Row_{label}", **fields)
    _row_cache[label] = RowModel
    return RowModel


def get_extraction_model(label: str, prompt_dir: Path = None) -> type[BaseModel]:
    """Return (or create & cache) a dynamic ExtractionResult model for this label."""
    if label in _extraction_cache:
        return _extraction_cache[label]

    RowModel = get_row_model(label, prompt_dir)
    ExtModel = create_model(
        f"ExtractionResult_{label}",
        rows=(list[RowModel], ...),
    )
    _extraction_cache[label] = ExtModel
    return ExtModel


def get_column_headers(label: str, prompt_dir: Path = None) -> list[tuple[str, str]]:
    """Return the (field_name, display_header) pairs for a label."""
    if prompt_dir is None:
        from config import PROMPT_DIR
        prompt_dir = PROMPT_DIR
    return parse_columns_from_prompt(prompt_dir / f"{label}.txt")
