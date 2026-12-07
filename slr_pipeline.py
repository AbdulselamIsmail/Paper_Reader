"""
SLR extraction pipeline: classify -> extract -> verify -> retry -> export.

Setup:
    pip install -r requirements.txt
    Add API keys to .env:
      GEMINI_API_KEYS=key1,key2,key3   (comma-separated for parallel)
      or GEMINI_API_KEY=single_key     (sequential fallback)

Layout:
    papers/            your PDFs
    prompts/attack.txt your attack extraction prompt
    prompts/defense.txt your defense extraction prompt
    output/            results, logs, review queue (created automatically)

Run:
    python slr_pipeline.py                  # use DEFAULT_WORKERS from config
    python slr_pipeline.py --workers 4      # 4 parallel workers
    python slr_pipeline.py -w 1             # sequential (useful for debugging)

Re-running resumes: papers already processed are skipped.
"""
import argparse
import json
import multiprocessing
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from config import (
    OUT_DIR, LOG_DIR, PDF_DIR, RESULTS_FILE, REVIEW_FILE,
    DEFAULT_WORKERS, RATE_LIMITS, get_api_keys, create_client,
)
from schemas import ClassifyResult
from rate_limiter import RateLimiter
from pdf_utils import load_paper
from agents import classify, process
from export import already_done, review_done, flatten, append_jsonl, export


def _get_cached_classification(pdf: Path) -> ClassifyResult | None:
    """Read classification from an existing log file to avoid calling 3.1-flash-lite again."""
    stem = pdf.stem
    for log_file in LOG_DIR.glob(f"{stem}__*.json"):
        try:
            data = json.loads(log_file.read_text(encoding="utf-8"))
            cls_info = data.get("classification")
            if cls_info and isinstance(cls_info, dict) and "label" in cls_info:
                label = cls_info["label"]
                if label in ("attack", "defense", "both"):
                    return ClassifyResult(
                        label=label,
                        justification=cls_info.get("justification", "Reused from cached log"),
                    )
        except Exception:
            continue
    return None


def is_paper_fully_done(pdf: Path, done: set, rev_done: set) -> bool:
    """Check if all required labels for this paper have already been completed."""
    # If the paper was already reviewed as non-extractable (scanned/metadata), it's done
    rev_labels = {r[1] for r in rev_done if r[0] == pdf.name}
    if rev_labels.intersection({"unknown", "null", "none", "neither"}):
        return True

    cached_cls = _get_cached_classification(pdf)
    if not cached_cls:
        return False
    labels = ["attack", "defense"] if cached_cls.label == "both" else [cached_cls.label]
    finished = done | rev_done
    return all((pdf.name, lbl) in finished for lbl in labels)


def _worker_fn(task: dict) -> list[dict]:
    """Process a single paper. Runs in its own process with its own genai.Client.

    Args:
        task: dict with keys 'pdf_path', 'api_key', 'done' (set of already-done (paper, label) pairs).

    Returns:
        List of result dicts, one per label processed.
    """
    # Ensure UTF-8 output in worker processes on Windows
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    pdf = Path(task["pdf_path"])
    api_keys = task.get("api_keys", [])
    if not api_keys and "api_key" in task:
        api_keys = [task["api_key"]]
    done = task["done"]
    worker_id = task.get("worker_id", "?")
    limiter = task.get("limiter")  # shared RateLimiter (may be None)

    try:
        clients = {k: create_client(k) for k in api_keys}

        print(f"\n{'#' * 70}")
        print(f"[Worker-{worker_id}] Processing Paper: {pdf.name}")
        print(f"{'#' * 70}")

        # Check for cached classification first (0 API calls)
        cached_cls = _get_cached_classification(pdf)
        if cached_cls:
            cls = cached_cls
            print(f"  [Classifier] Reusing cached label: '{cls.label}' (0 API calls)")
            text, pages_norm = load_paper(pdf)
        else:
            text, pages_norm = load_paper(pdf)
            cls = classify(clients, text, rate_limiter=limiter)

        # If the paper is not an attack or defense paper, log to review and skip extraction
        if cls.label not in ("attack", "defense", "both"):
            print(f"\n  [Worker-{worker_id}] [SKIP] Paper classified as '{cls.label}' (neither attack nor defense): {cls.justification}")
            return [{
                "pdf_name": pdf.name,
                "pdf_stem": pdf.stem,
                "label": cls.label,
                "attempts": 0,
                "log": [{"attempt": 0, "rows": [], "issues": [f"Non-attack/defense paper: {cls.justification}"]}],
                "classification": cls.model_dump(),
                "pages_norm_count": len(pages_norm),
                "status": "failed",
                "rows": [],
                "flat_rows": [],
                "review_entry": {
                    "paper": pdf.name,
                    "type": cls.label,
                    "last_issues": f"Classified as '{cls.label}': {cls.justification}",
                    "classifier_justification": cls.justification,
                }
            }]

        labels = ["attack", "defense"] if cls.label == "both" else [cls.label]

        results = []
        for label in labels:
            if (pdf.name, label) in done:
                print(f"\n  [Worker-{worker_id}] Skipping [{label}] for {pdf.name} (already processed in previous run).")
                continue

            rows, n, log = process(clients, pdf, label, text, pages_norm, rate_limiter=limiter)

            result_entry = {
                "pdf_name": pdf.name,
                "pdf_stem": pdf.stem,
                "label": label,
                "attempts": n,
                "log": log,
                "classification": cls.model_dump(),
                "pages_norm_count": len(pages_norm),
            }

            if rows is not None:
                # Serialize rows to dicts for cross-process transfer
                result_entry["status"] = "ok"
                result_entry["rows"] = [r.model_dump() for r in rows]
                # Flatten each row for results.jsonl using the actual row objects
                result_entry["flat_rows"] = [flatten(pdf.name, label, r, pages_norm, n) for r in rows]
                print(f"\n  [Worker-{worker_id}] [OK] [{label}] COMPLETED after {n} attempt(s): {len(rows)} row(s)")
            else:
                result_entry["status"] = "failed"
                result_entry["rows"] = []
                result_entry["flat_rows"] = []
                last_issues = "; ".join(log[-1]["issues"]) if log and "issues" in log[-1] else "Max attempts exceeded"
                result_entry["review_entry"] = {
                    "paper": pdf.name, "type": label,
                    "last_issues": last_issues,
                    "classifier_justification": cls.justification,
                }
                print(f"\n  [Worker-{worker_id}] [X] [{label}] FAILED: will be logged for manual review")

            results.append(result_entry)

        return results

    except Exception as e:
        print(f"\n  [Worker-{worker_id}] [CRITICAL ERROR] Failed processing {pdf.name}: {e}")
        return [{
            "pdf_name": pdf.name,
            "pdf_stem": pdf.stem,
            "label": "unknown",
            "attempts": 0,
            "log": [{"attempt": 0, "rows": [], "issues": [str(e)]}],
            "classification": {"label": "error", "justification": str(e)},
            "pages_norm_count": 0,
            "status": "failed",
            "rows": [],
            "flat_rows": [],
            "review_entry": {
                "paper": pdf.name,
                "type": "error",
                "last_issues": f"Worker crashed with exception: {e}",
                "classifier_justification": "",
            }
        }]


def main():
    parser = argparse.ArgumentParser(
        description="SLR Paper Reader Pipeline — parallel paper processing with multiple API keys."
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=None,
        help=f"Number of parallel workers (default: min(DEFAULT_WORKERS={DEFAULT_WORKERS}, num_api_keys))"
    )
    args = parser.parse_args()

    # Setup directories
    OUT_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)

    # Load keys and determine parallelism
    api_keys = get_api_keys()
    num_keys = len(api_keys)

    if args.workers is not None:
        num_workers = args.workers
        if num_workers > num_keys:
            print(
                f"Warning: {num_workers} workers requested but only {num_keys} API key(s) available. "
                f"Some workers will share keys and may hit rate limits faster."
            )
    else:
        num_workers = min(DEFAULT_WORKERS, num_keys)

    num_workers = max(1, num_workers)  # at least 1

    print(f"API keys loaded: {num_keys}")
    print(f"Workers: {num_workers}")

    # Create shared rate limiter with dynamic key pool
    manager = multiprocessing.Manager()
    limiter = RateLimiter(manager, RATE_LIMITS, api_keys)
    print(f"Rate limiter active for models: {', '.join(RATE_LIMITS.keys())}")
    print(f"Dynamic key pool: rotating across {num_keys} key(s)")

    # Build work items
    done = already_done()
    rev_done = review_done()
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"Warning: No PDF files found in '{PDF_DIR}' folder.")
        return

    pending_pdfs = [p for p in pdf_files if not is_paper_fully_done(p, done, rev_done)]
    print(f"Total papers: {len(pdf_files)} ({len(pdf_files) - len(pending_pdfs)} already completed, {len(pending_pdfs)} remaining to process)")

    if not pending_pdfs:
        print("\nAll papers have already been processed! Nothing to do.")
        export()
        return

    tasks = []
    for i, pdf in enumerate(pending_pdfs):
        tasks.append({
            "pdf_path": str(pdf),
            "api_keys": api_keys,
            "done": done,
            "worker_id": (i % num_workers) + 1,
            "limiter": limiter,
        })

    total_ok = 0
    total_failed = 0

    def _save_paper_results(paper_results):
        nonlocal total_ok, total_failed
        for r in paper_results:
            log_path = LOG_DIR / f"{r['pdf_stem']}__{r['label']}.json"
            log_path.write_text(
                json.dumps({
                    "classification": r["classification"],
                    "attempts": r["log"],
                }, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            if r["status"] == "ok":
                for flat_row in r["flat_rows"]:
                    append_jsonl(RESULTS_FILE, flat_row)
                total_ok += len(r["flat_rows"])
                print(f"  [Saved] {r['pdf_name']} [{r['label']}]: {len(r['flat_rows'])} row(s) -> {RESULTS_FILE.name}")
            else:
                append_jsonl(REVIEW_FILE, r["review_entry"])
                total_failed += 1
                print(f"  [Review] {r['pdf_name']} [{r['label']}] -> {REVIEW_FILE.name}")

    # Dispatch and save incrementally as workers finish
    if num_workers == 1:
        print("Running in sequential mode.\n")
        for t in tasks:
            paper_res = _worker_fn(t)
            _save_paper_results(paper_res)
    else:
        print(f"Running in parallel mode with {num_workers} workers.\n")
        with multiprocessing.Pool(processes=num_workers) as pool:
            for paper_res in pool.imap_unordered(_worker_fn, tasks):
                _save_paper_results(paper_res)

    print(f"\n{'=' * 70}")
    print(f"Pipeline complete: {total_ok} row(s) saved, {total_failed} paper(s) need review.")
    print(f"{'=' * 70}")

    export()


if __name__ == "__main__":
    main()