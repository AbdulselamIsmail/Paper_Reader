"""
SLR extraction pipeline: classify -> extract -> verify -> retry -> export.

Setup:
    pip install anthropic pymupdf pydantic pandas openpyxl tabulate
    export ANTHROPIC_API_KEY=sk-...

Layout:
    papers/            your ~70 PDFs
    prompts/attack.txt your attack extraction prompt
    prompts/defense.txt your defense extraction prompt
    output/            results, logs, review queue (created automatically)

Run:  python slr_pipeline.py
Re-running resumes: papers already processed are skipped.
"""
import json
import re
import unicodedata
from pathlib import Path

import fitz  # pymupdf
import pandas as pd
from anthropic import Anthropic
from pydantic import BaseModel

# ----------------------------- CONFIG ---------------------------------
CLASSIFIER_MODEL = "claude-haiku-5-5"
EXTRACTOR_MODEL = "claude-sonnet-5-5"
VERIFIER_MODEL = "claude-opus-5-5"  # different from extractor on purpose
MAX_RETRIES = 3

PDF_DIR = Path("papers")
PROMPT_DIR = Path("prompts")
OUT_DIR = Path("output")
LOG_DIR = OUT_DIR / "logs"
RESULTS_FILE = OUT_DIR / "results.jsonl"
REVIEW_FILE = OUT_DIR / "needs_review.jsonl"

client = Anthropic()


# ------------------- SCHEMA: EDIT THESE FIELDS TO MATCH YOUR TABLE -------------------
class Evidence(BaseModel):
    value: str  # the extracted value
    quote: str  # VERBATIM text from the paper supporting the value


class Row(BaseModel):
    # <-- replace with your real columns. Every field is Evidence (value + quote).
    method_name: Evidence
    technique_description: Evidence
    dataset: Evidence
    evaluation_metric: Evidence
    reported_result: Evidence
    limitation: Evidence


class ExtractionResult(BaseModel):
    rows: list[Row]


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


# ----------------------------- HELPERS --------------------------------
def call_tool(model, system, user, model_cls, max_tokens=8000):
    """Force structured output by making the model call a single tool."""
    name = model_cls.__name__
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        tools=[{
            "name": name,
            "description": "Return the result in this schema.",
            "input_schema": model_cls.model_json_schema(),
        }],
        tool_choice={"type": "tool", "name": name},
    )
    for block in resp.content:
        if block.type == "tool_use":
            return model_cls.model_validate(block.input)
    raise RuntimeError("Model returned no tool call")


def norm(s: str) -> str:
    """Normalise text so quote matching survives PDF quirks."""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u00ad", "")
    s = re.sub(r"-\s*\n\s*", "", s)  # de-hyphenate line breaks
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


def programmatic_check(rows: list[Row], pages_norm: list[str]):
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


# ----------------------------- AGENTS ---------------------------------
def classify(text: str) -> ClassifyResult:
    system = (
        "You classify security/ML papers for a systematic literature review. "
        "'attack' = the paper's main contribution is an attack/threat/exploit. "
        "'defense' = main contribution is a defense/detection/mitigation. "
        "'both' = it substantially contributes both (e.g. proposes an attack AND a defense)."
    )
    return call_tool(CLASSIFIER_MODEL, system, f"Paper start:\n\n{text[:12000]}", ClassifyResult, 500)


def extract(text: str, label: str, feedback: str | None) -> ExtractionResult:
    base_prompt = (PROMPT_DIR / f"{label}.txt").read_text()
    system = (
        base_prompt
        + "\n\nOUTPUT RULES:\n"
        "- Return one row per method as specified above.\n"
        "- For EVERY field give a value AND a VERBATIM quote copied exactly from the paper "
        "(no paraphrasing, no ellipses) that supports it.\n"
        "- If the paper does not state a field, set value to 'not reported' and quote to the "
        "closest relevant sentence, or 'N/A' only if there is truly none.\n"
        "- Never invent numbers."
    )
    user = f"PAPER:\n\n{text}"
    if feedback:
        user += f"\n\nYOUR PREVIOUS ATTEMPT WAS REJECTED. Fix every issue below:\n{feedback}"
    return call_tool(EXTRACTOR_MODEL, system, user, ExtractionResult, 12000)


def llm_verify(text: str, label: str, rows: list[Row]) -> VerifyResult:
    base_prompt = (PROMPT_DIR / f"{label}.txt").read_text()
    system = (
        "You are a strict verifier for data extracted from a research paper for a systematic "
        "literature review. Be skeptical. For each row check that (1) each quote really supports "
        "its value, (2) numbers, dataset names and metrics match the paper exactly, (3) the row "
        "describes a method actually proposed/evaluated in the paper (not merely cited related work). "
        "Also list any methods the extraction instructions would require that are missing from the rows. "
        "Give specific, actionable issues (what is wrong and where the correct info is). "
        f"\n\nThe extraction instructions were:\n{base_prompt}"
    )
    rows_json = json.dumps([r.model_dump() for r in rows], indent=2)
    user = f"PAPER:\n\n{text}\n\nEXTRACTED ROWS:\n{rows_json}"
    return call_tool(VERIFIER_MODEL, system, user, VerifyResult, 4000)


# ----------------------------- LOOP -----------------------------------
def process(pdf: Path, label: str, text: str, pages_norm: list[str]):
    feedback, attempts_log = None, []
    for attempt in range(1, MAX_RETRIES + 1):
        result = extract(text, label, feedback)
        issues = programmatic_check(result.rows, pages_norm)

        if not issues:  # only pay for the LLM judge if quotes are real
            v = llm_verify(text, label, result.rows)
            issues += [f"Row {x.row_index}: {x.issue}" for x in v.verdicts if not x.supported]
            issues += [f"Missing method not extracted: {m}" for m in v.missed_methods]

        attempts_log.append({
            "attempt": attempt,
            "rows": [r.model_dump() for r in result.rows],
            "issues": issues,
        })
        if not issues:
            return result.rows, attempt, attempts_log
        feedback = "\n".join(f"- {i}" for i in issues)

    return None, MAX_RETRIES, attempts_log


def flatten(paper: str, label: str, row: Row, pages_norm, retries: int) -> dict:
    out = {"paper": paper, "type": label}
    first_page = None
    for field, ev in row:
        out[field] = ev.value
        out[f"{field}_quote"] = ev.quote
        first_page = first_page or find_page(ev.quote, pages_norm)
    out["page"] = first_page
    out["retries"] = retries - 1
    return out


def append_jsonl(path: Path, obj):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def already_done() -> set:
    done = set()
    for p in (RESULTS_FILE, REVIEW_FILE):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                d = json.loads(line)
                done.add((d["paper"], d["type"]))
    return done


def export():
    if not RESULTS_FILE.exists():
        return
    df = pd.read_json(RESULTS_FILE, lines=True)
    with pd.ExcelWriter(OUT_DIR / "slr_table.xlsx") as xw:
        for t in ("attack", "defense"):
            sub = df[df["type"] == t]
            sub.to_excel(xw, sheet_name=t, index=False)
            # Markdown version without the long quote columns
            slim = sub[[c for c in sub.columns if not c.endswith("_quote")]]
            (OUT_DIR / f"{t}_table.md").write_text(slim.to_markdown(index=False), encoding="utf-8")
        if REVIEW_FILE.exists():
            pd.read_json(REVIEW_FILE, lines=True).to_excel(xw, sheet_name="needs_review", index=False)
    print(f"Exported to {OUT_DIR}/slr_table.xlsx and *_table.md")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    done = already_done()

    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        text, pages_norm = load_paper(pdf)
        cls = classify(text)
        labels = ["attack", "defense"] if cls.label == "both" else [cls.label]
        print(f"{pdf.name}: {cls.label} ({cls.justification[:80]})")

        for label in labels:
            if (pdf.name, label) in done:
                continue
            rows, n, log = process(pdf, label, text, pages_norm)
            (LOG_DIR / f"{pdf.stem}__{label}.json").write_text(
                json.dumps({"classification": cls.model_dump(), "attempts": log}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if rows is not None:
                for r in rows:
                    append_jsonl(RESULTS_FILE, flatten(pdf.name, label, r, pages_norm, n))
                print(f"  [{label}] OK after {n} attempt(s), {len(rows)} rows")
            else:
                append_jsonl(REVIEW_FILE, {
                    "paper": pdf.name, "type": label,
                    "last_issues": "; ".join(log[-1]["issues"]),
                    "classifier_justification": cls.justification,
                })
                print(f"  [{label}] FAILED -> needs manual review")

    export()


if __name__ == "__main__":
    main()