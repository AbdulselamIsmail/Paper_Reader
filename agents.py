import json
import random
import re
import time
from pathlib import Path
from google.genai import errors, types

from config import CLASSIFIER_MODEL, EXTRACTOR_MODEL, VERIFIER_MODEL, MAX_RETRIES, PROMPT_DIR, get_client
from schemas import ClassifyResult, VerifyResult, get_row_model, get_extraction_model
from pdf_utils import programmatic_check


def call_gemini(model: str, system: str, user: str, model_cls: type, max_tokens: int = 8000, max_api_retries: int = 5):
    """Call Gemini model with structured output and automatic retry on transient server/rate errors."""
    client = get_client()
    config = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",
        response_schema=model_cls,
        max_output_tokens=max_tokens,
    )

    last_error = None
    for attempt in range(1, max_api_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=user,
                config=config,
            )
            if not response.text:
                raise RuntimeError(f"Gemini returned an empty response. Candidates: {response.candidates}")
            text = response.text.strip()
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)
            return model_cls.model_validate_json(text)
        except errors.APIError as e:
            last_error = e
            status_code = getattr(e, "code", None)
            if status_code in (429, 500, 502, 503, 504) and attempt < max_api_retries:
                wait_time = (2 ** attempt) + random.uniform(0.5, 2.0)
                print(f"    [API {status_code}] Model '{model}' busy or rate limited. Retrying in {wait_time:.1f}s (attempt {attempt}/{max_api_retries})...")
                time.sleep(wait_time)
                continue
            raise
        except Exception as e:
            last_error = e
            # Catch transient network glitches
            if attempt < max_api_retries and ("connection" in str(e).lower() or "timeout" in str(e).lower()):
                wait_time = (2 ** attempt) + random.uniform(0.5, 2.0)
                print(f"    [Network error] {e}. Retrying in {wait_time:.1f}s (attempt {attempt}/{max_api_retries})...")
                time.sleep(wait_time)
                continue
            raise

    raise RuntimeError(f"Exceeded {max_api_retries} API attempts for model '{model}'. Last error: {last_error}")


call_tool = call_gemini


def classify(text: str) -> ClassifyResult:
    print(f"\n[Classifier] Calling {CLASSIFIER_MODEL}...")
    system = (
        "You classify security/ML papers for a systematic literature review. "
        "'attack' = the paper's main contribution is an attack/threat/exploit. "
        "'defense' = main contribution is a defense/detection/mitigation. "
        "'both' = it substantially contributes both (e.g. proposes an attack AND a defense)."
    )
    res = call_gemini(CLASSIFIER_MODEL, system, f"Paper start:\n\n{text[:12000]}", ClassifyResult, 500)
    print(f"[Classifier Output]")
    print(f"  * Label: {res.label}")
    print(f"  * Justification: {res.justification}")
    return res


def extract(text: str, label: str, feedback: str | None):
    print(f"\n  [Extractor] Calling {EXTRACTOR_MODEL} for label '{label}'...")
    if feedback:
        print("  [Extractor] Prompting with feedback from previous attempt:")
        for line in feedback.splitlines():
            print(f"    {line}")
    base_prompt = (PROMPT_DIR / f"{label}.txt").read_text(encoding="utf-8")
    system = (
        base_prompt
        + "\n\nOUTPUT RULES:\n"
        "- Return one row per method/configuration as specified above.\n"
        "- For EVERY field provide the extracted value AND a supporting quote, table reference, or text snippet from the paper.\n"
        "- If the paper does not state or report a field, set value to 'Not Reported' and quote to 'N/A' or the closest relevant mention.\n"
        "- Do not hallucinate or invent numbers."
    )
    user = f"PAPER:\n\n{text}"
    if feedback:
        user += f"\n\nYOUR PREVIOUS ATTEMPT WAS REJECTED. Fix every issue below:\n{feedback}"
    ExtModel = get_extraction_model(label)
    res = call_gemini(EXTRACTOR_MODEL, system, user, ExtModel, 12000)
    print(f"\n  [Extractor Output] Extracted {len(res.rows)} row(s):")
    for idx, row in enumerate(res.rows, 1):
        print(f"    +-- Row {idx}")
        for field, ev in row:
            quote_display = ev.quote.strip().replace("\n", " ")
            if len(quote_display) > 100:
                quote_display = quote_display[:97] + "..."
            print(f"    |  * {field}: {ev.value}")
            print(f"    |    Quote: \"{quote_display}\"")
        print(f"    +-----------------------------")
    return res


def llm_verify(text: str, label: str, rows: list) -> VerifyResult:
    print(f"\n  [LLM Judge] Calling {VERIFIER_MODEL} to evaluate {len(rows)} row(s)...")
    base_prompt = (PROMPT_DIR / f"{label}.txt").read_text(encoding="utf-8")
    system = (
        "You are an expert evaluator and LLM-as-a-judge for data extracted from a research paper for a systematic literature review.\n"
        "Your task is to judge whether the extracted values and rows are accurate and faithfully represent the paper.\n\n"
        "EVALUATION CRITERIA:\n"
        "1. Correctness: The extracted values must be accurate based on the paper's findings, text, tables, or figures. "
        "Do NOT require a 100% exact verbatim character-for-character match to the text. Papers use varied phrasing, tables, formatting, and mathematical notation. Judge whether the extracted values and facts are conceptually and factually correct.\n"
        "2. Missing/Unreported Fields: Values like 'Not Reported', 'N/A', or 'None' are valid and correct when the paper does not report the relevant metric/attribute.\n"
        "3. Scope: Ensure each row represents an actual method/technique proposed or evaluated in the paper, rather than merely passing citations of prior work.\n"
        "4. Completeness: Flag any major proposed/evaluated methods that are required by the prompt instructions but missing from the rows.\n\n"
        "OUTPUT REQUIREMENTS:\n"
        "- For each row (0-indexed matching row_index), return supported=True if the extracted values are substantively correct and supported by the paper.\n"
        "- Return supported=False ONLY if a value is factually wrong, hallucinated, or seriously misrepresents the paper. When supported=False, provide a specific, actionable description of the issue in the 'issue' field.\n"
        f"\nExtraction schema instructions:\n{base_prompt}"
    )
    rows_with_indices = [{"row_index": i, **r.model_dump()} for i, r in enumerate(rows)]
    rows_json = json.dumps(rows_with_indices, indent=2)
    user = f"PAPER:\n\n{text}\n\nEXTRACTED ROWS TO EVALUATE:\n{rows_json}"
    res = call_gemini(VERIFIER_MODEL, system, user, VerifyResult, 4000)
    print(f"  [LLM Judge Output]:")
    for v in res.verdicts:
        status = "[PASSED]" if v.supported else f"[REJECTED] {v.issue}"
        print(f"    * Row {v.row_index}: {status}")
    if res.missed_methods:
        print(f"    * Missed methods flagged: {', '.join(res.missed_methods)}")
    else:
        print(f"    * Missed methods: None")
    return res


def process(pdf: Path, label: str, text: str, pages_norm: list[str]):
    feedback, attempts_log = None, []

    for attempt in range(1, MAX_RETRIES + 1):
        print(f"\n  ==================================================")
        print(f"  [{pdf.name}] Starting Attempt {attempt}/{MAX_RETRIES} for '{label}'")
        print(f"  ==================================================")
        result = extract(text, label, feedback)

        # Call LLM-as-a-judge to evaluate whether extracted values are correct
        v = llm_verify(text, label, result.rows)

        verified_issues = []
        accepted_this_attempt = []
        for verdict in v.verdicts:
            idx = verdict.row_index
            if 0 <= idx < len(result.rows):
                if verdict.supported:
                    accepted_this_attempt.append(result.rows[idx])
                else:
                    verified_issues.append(f"Row {idx}: {verdict.issue}")
            elif 1 <= idx <= len(result.rows):
                if verdict.supported:
                    accepted_this_attempt.append(result.rows[idx - 1])
                else:
                    verified_issues.append(f"Row {idx - 1}: {verdict.issue}")

        missed = [f"Missing method not extracted: {m}" for m in v.missed_methods]
        issues = verified_issues + missed

        attempts_log.append({
            "attempt": attempt,
            "rows": [r.model_dump() for r in result.rows],
            "issues": issues,
            "accepted_count": len(accepted_this_attempt),
        })

        if not issues:
            print(f"\n  [OK] Attempt {attempt} SUCCEEDED! All rows approved by LLM judge.")
            return result.rows, attempt, attempts_log

        print(f"\n  [!] Attempt {attempt} had issues:")
        for iss in issues:
            print(f"    - {iss}")

        feedback = "\n".join(f"- {i}" for i in issues)

    # If attempts exhausted, save any rows that the judge approved in the final attempt
    if accepted_this_attempt:
        print(f"\n  [~] All {MAX_RETRIES} attempts finished: returning {len(accepted_this_attempt)} approved row(s).")
        return accepted_this_attempt, MAX_RETRIES, attempts_log

    print(f"\n  [!] All {MAX_RETRIES} attempts exhausted for '{label}'. Marked for manual review.")
    return None, MAX_RETRIES, attempts_log

