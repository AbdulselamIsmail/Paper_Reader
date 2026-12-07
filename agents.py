import json
import random
import re
import time
from pathlib import Path
from pydantic import ValidationError
from google.genai import errors, types

from config import CLASSIFIER_MODEL, EXTRACTOR_MODEL, VERIFIER_MODEL, MAX_RETRIES, PROMPT_DIR
from schemas import ClassifyResult, VerifyResult, get_row_model, get_extraction_model
from pdf_utils import programmatic_check


def call_gemini(client, model: str, system: str, user: str, model_cls: type, max_tokens: int = 8000, max_api_retries: int = 5, rate_limiter=None, api_key_id=None):
    """Call Gemini model with structured output and automatic retry on transient server/rate/parse errors."""
    current_max_tokens = max_tokens
    config = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",
        response_schema=model_cls,
        max_output_tokens=current_max_tokens,
    )

    last_error = None
    for attempt in range(1, max_api_retries + 1):
        # Proactive rate limiting & dynamic key selection from pool
        active_key = api_key_id
        if rate_limiter:
            active_key = rate_limiter.acquire(model, preferred_key=api_key_id)

        # Resolve active genai.Client (supports dict of clients or single client)
        if isinstance(client, dict):
            active_client = client.get(active_key) or next(iter(client.values()))
        else:
            active_client = client

        try:
            config.max_output_tokens = current_max_tokens
            response = active_client.models.generate_content(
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
            err_msg = str(e).lower()
            if status_code == 429 and rate_limiter and active_key:
                # Only mark daily exhausted if the API error explicitly mentions daily limits,
                # NOT ordinary per-minute rate limits (which also contain "RESOURCE_EXHAUSTED" and "quota").
                is_rpm = "per_minute" in err_msg or "per minute" in err_msg or "requests_per_minute" in err_msg
                is_rpd = "per_day" in err_msg or "per day" in err_msg or "requests_per_day" in err_msg or "daily_requests" in err_msg
                if is_rpd and not is_rpm:
                    rate_limiter.mark_daily_exhausted(active_key, model)
            if status_code in (429, 500, 502, 503, 504) and attempt < max_api_retries:
                wait_time = (2 ** attempt) + random.uniform(0.5, 2.0)
                print(f"    [API {status_code}] Model '{model}' busy or rate limited. Retrying in {wait_time:.1f}s (attempt {attempt}/{max_api_retries})...")
                time.sleep(wait_time)
                continue
            raise
        except Exception as e:
            last_error = e
            err_str = str(e).lower()
            is_network = "connection" in err_str or "timeout" in err_str
            is_parse_or_truncated = (
                isinstance(e, (ValidationError, json.JSONDecodeError, ValueError))
                or "json_invalid" in err_str
                or "eof while parsing" in err_str
                or "invalid json" in err_str
            )
            if attempt < max_api_retries and (is_network or is_parse_or_truncated):
                wait_time = (2 ** attempt) + random.uniform(0.5, 2.0)
                if is_parse_or_truncated:
                    # Bump tokens on truncation/parse error
                    current_max_tokens = min(current_max_tokens * 2, 65536)
                    print(
                        f"    [JSON Parse/Truncation Error] Output incomplete or invalid JSON ({e}). "
                        f"Bumping max_tokens to {current_max_tokens} and retrying in {wait_time:.1f}s (attempt {attempt}/{max_api_retries})..."
                    )
                else:
                    print(f"    [Network error] {e}. Retrying in {wait_time:.1f}s (attempt {attempt}/{max_api_retries})...")
                time.sleep(wait_time)
                continue
            raise

    raise RuntimeError(f"Exceeded {max_api_retries} API attempts for model '{model}'. Last error: {last_error}")


call_tool = call_gemini


def classify(client, text: str, rate_limiter=None, api_key_id=None) -> ClassifyResult:
    print(f"\n[Classifier] Calling {CLASSIFIER_MODEL}...")
    system = (
        "You classify security/ML papers for a systematic literature review. "
        "'attack' = the paper's main contribution is an attack/threat/exploit. "
        "'defense' = main contribution is a defense/detection/mitigation. "
        "'both' = it substantially contributes both (e.g. proposes an attack AND a defense)."
    )
    res = call_gemini(client, CLASSIFIER_MODEL, system, f"Paper start:\n\n{text[:12000]}", ClassifyResult, 500, rate_limiter=rate_limiter, api_key_id=api_key_id)
    print(f"[Classifier Output]")
    print(f"  * Label: {res.label}")
    print(f"  * Justification: {res.justification}")
    return res


def extract(client, text: str, label: str, feedback: str | None, rate_limiter=None, api_key_id=None):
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
        "- CRITICAL: Keep quotes concise (1-2 sentences or table cell reference only). Do NOT copy large paragraphs or entire sections.\n"
        "- If the paper does not state or report a field, set value to 'Not Reported' and quote to 'N/A' or the closest relevant mention.\n"
        "- Do not hallucinate or invent numbers."
    )
    user = f"PAPER:\n\n{text}"
    if feedback:
        user += f"\n\nYOUR PREVIOUS ATTEMPT WAS REJECTED. Fix every issue below:\n{feedback}"
    ExtModel = get_extraction_model(label)
    res = call_gemini(client, EXTRACTOR_MODEL, system, user, ExtModel, 24000, rate_limiter=rate_limiter, api_key_id=api_key_id)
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


def llm_verify(client, text: str, label: str, rows: list, rate_limiter=None, api_key_id=None) -> VerifyResult:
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
    res = call_gemini(client, VERIFIER_MODEL, system, user, VerifyResult, 4000, rate_limiter=rate_limiter, api_key_id=api_key_id)
    print(f"  [LLM Judge Output]:")
    for v in res.verdicts:
        status = "[PASSED]" if v.supported else f"[REJECTED] {v.issue}"
        print(f"    * Row {v.row_index}: {status}")
    if res.missed_methods:
        print(f"    * Missed methods flagged: {', '.join(res.missed_methods)}")
    else:
        print(f"    * Missed methods: None")
    return res


def process(client, pdf: Path, label: str, text: str, pages_norm: list[str], rate_limiter=None, api_key_id=None):
    feedback, attempts_log = None, []
    accepted_this_attempt = []

    for attempt in range(1, MAX_RETRIES + 1):
        print(f"\n  ==================================================")
        print(f"  [{pdf.name}] Starting Attempt {attempt}/{MAX_RETRIES} for '{label}'")
        print(f"  ==================================================")
        try:
            result = extract(client, text, label, feedback, rate_limiter=rate_limiter, api_key_id=api_key_id)
        except Exception as e:
            print(f"\n  [!] Extraction attempt {attempt} failed: {e}")
            attempts_log.append({
                "attempt": attempt,
                "rows": [],
                "issues": [f"Extraction failed: {e}"],
                "accepted_count": 0,
            })
            feedback = "Your previous extraction was truncated or invalid. Please provide a concise, strictly valid JSON response."
            continue

        # Call LLM-as-a-judge to evaluate whether extracted values are correct
        try:
            v = llm_verify(client, text, label, result.rows, rate_limiter=rate_limiter, api_key_id=api_key_id)
        except Exception as e:
            print(f"\n  [!] LLM verification attempt {attempt} failed: {e}")
            attempts_log.append({
                "attempt": attempt,
                "rows": [r.model_dump() for r in result.rows],
                "issues": [f"Verifier failed: {e}"],
                "accepted_count": 0,
            })
            continue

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
