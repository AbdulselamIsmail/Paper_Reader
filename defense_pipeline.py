"""
Defense-only SLR extraction pipeline:
Extracts data ONLY for defensive papers identified in results.jsonl,
skipping the initial classification triage step and saving all results,
logs, review queues, and export tables to separate files.

Setup & Usage:
    # Dry run to preview the detected papers and columns without making API calls:
    python defense_pipeline.py --dry-run

    # Run extraction on all defense papers using default workers:
    python defense_pipeline.py

    # Run on a single paper for quick validation:
    python defense_pipeline.py -p "1-s2.0-S1361841525002208-main.pdf"

    # Specify custom worker count:
    python defense_pipeline.py --workers 2

    # Force re-run all defense papers from scratch (overwrites separate output files):
    python defense_pipeline.py --force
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

import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from config import (
    OUT_DIR, PDF_DIR, RESULTS_FILE, DEFAULT_WORKERS, RATE_LIMITS,
    get_api_keys, create_client,
)
from rate_limiter import RateLimiter
from pdf_utils import load_paper
from agents import process
from export import flatten, append_jsonl
from schemas import parse_columns_from_prompt

# ----------------- DEFAULT SEPARATE FILE PATHS -----------------
DEFENSE_OUT_DIR = OUT_DIR
DEFENSE_RESULTS_FILE = DEFENSE_OUT_DIR / "defense_results.jsonl"
DEFENSE_REVIEW_FILE = DEFENSE_OUT_DIR / "defense_needs_review.jsonl"
DEFENSE_LOG_DIR = DEFENSE_OUT_DIR / "defense_logs"
DEFENSE_MD_FILE = DEFENSE_OUT_DIR / "defense_table_new.md"
DEFENSE_XLSX_FILE = DEFENSE_OUT_DIR / "defense_results.xlsx"
DEFENSE_PROMPT_PATH = Path("prompts/defense.txt")


def _clean_for_excel(val):
    if isinstance(val, str):
        return ILLEGAL_CHARACTERS_RE.sub("", val)
    return val


def get_defense_papers_from_results(results_path: Path) -> list[str]:
    """Extract ordered list of unique PDF filenames categorized as 'defense' in results.jsonl."""
    if not results_path.exists():
        print(f"Warning: Results file '{results_path}' does not exist.")
        return []

    defense_papers = []
    seen = set()
    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if entry.get("type") == "defense":
                    paper = entry.get("paper")
                    if paper and paper not in seen:
                        seen.add(paper)
                        defense_papers.append(paper)
            except Exception:
                continue
    return defense_papers


def get_already_done_defense(results_file: Path, review_file: Path) -> set[str]:
    """Find papers already processed in the defense-specific output files."""
    done = set()
    if results_file.exists():
        for line in results_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    entry = json.loads(line)
                    if "paper" in entry:
                        done.add(entry["paper"])
                except Exception:
                    pass

    if review_file.exists():
        for line in review_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    entry = json.loads(line)
                    if "paper" in entry:
                        done.add(entry["paper"])
                except Exception:
                    pass
    return done


def export_defense_results(results_file: Path, review_file: Path, md_file: Path, xlsx_file: Path):
    """Export defense-specific results to Markdown and Excel files."""
    if not results_file.exists() or results_file.stat().st_size == 0:
        print(f"\nNo results found in '{results_file.name}' to export.")
        return

    try:
        df = pd.read_json(results_file, lines=True)
    except Exception as e:
        print(f"\nCould not read '{results_file}' for export: {e}")
        return

    if df.empty:
        print(f"\n'{results_file.name}' is empty.")
        return

    # 1. Export Markdown table (slim version without quote columns)
    slim_cols = [c for c in df.columns if not c.endswith("_quote")]
    slim_df = df[slim_cols]
    md_file.write_text(slim_df.to_markdown(index=False), encoding="utf-8")
    print(f"\n[Export] Markdown table written to: {md_file}")

    # 2. Export Excel spreadsheet
    clean_df = df.map(_clean_for_excel)
    try:
        with pd.ExcelWriter(xlsx_file) as xw:
            clean_df.to_excel(xw, sheet_name="defense", index=False)
            if review_file.exists() and review_file.stat().st_size > 0:
                try:
                    rev_df = pd.read_json(review_file, lines=True)
                    if not rev_df.empty:
                        clean_rev = rev_df.map(_clean_for_excel)
                        clean_rev.to_excel(xw, sheet_name="needs_review", index=False)
                except Exception:
                    pass
        print(f"[Export] Excel spreadsheet written to: {xlsx_file}")
    except PermissionError:
        print(
            f"\n[Warning] Could not update '{xlsx_file}' because it is open in another application.\n"
            f"Please close the file and re-run export."
        )
    except Exception as e:
        print(f"\n[Error] Excel export failed: {e}")


def _defense_worker_fn(task: dict) -> dict:
    """Worker task that runs extraction and verification directly for label='defense' (skipping classifier)."""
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
    worker_id = task.get("worker_id", "?")
    limiter = task.get("limiter")

    try:
        clients = {k: create_client(k) for k in api_keys}

        print(f"\n{'#' * 70}")
        print(f"[Worker-{worker_id}] Defense Extraction for: {pdf.name}")
        print(f"{'#' * 70}")

        # Directly load paper without calling classifier (skipping first part)
        text, pages_norm = load_paper(pdf)

        # Directly call process agent with label="defense"
        rows, attempts, log = process(clients, pdf, "defense", text, pages_norm, rate_limiter=limiter)

        result_entry = {
            "pdf_name": pdf.name,
            "pdf_stem": pdf.stem,
            "label": "defense",
            "attempts": attempts,
            "log": log,
            "classification": {
                "label": "defense",
                "justification": "Skipped triage: selected from existing defense papers in results.jsonl",
            },
            "pages_norm_count": len(pages_norm),
        }

        if rows is not None:
            result_entry["status"] = "ok"
            result_entry["rows"] = [r.model_dump() for r in rows]
            result_entry["flat_rows"] = [flatten(pdf.name, "defense", r, pages_norm, attempts) for r in rows]
            print(f"\n  [Worker-{worker_id}] [OK] [defense] COMPLETED after {attempts} attempt(s): {len(rows)} row(s)")
        else:
            result_entry["status"] = "failed"
            result_entry["rows"] = []
            result_entry["flat_rows"] = []
            last_issues = "; ".join(log[-1]["issues"]) if log and "issues" in log[-1] else "Max attempts exceeded"
            result_entry["review_entry"] = {
                "paper": pdf.name,
                "type": "defense",
                "last_issues": last_issues,
                "classifier_justification": "Re-run defense verification failed",
            }
            print(f"\n  [Worker-{worker_id}] [X] [defense] FAILED: marked for manual review")

        return result_entry

    except Exception as e:
        print(f"\n  [Worker-{worker_id}] [CRITICAL ERROR] Failed processing {pdf.name}: {e}")
        return {
            "pdf_name": pdf.name,
            "pdf_stem": pdf.stem,
            "label": "defense",
            "attempts": 0,
            "log": [{"attempt": 0, "rows": [], "issues": [str(e)]}],
            "classification": {"label": "defense", "justification": f"Crash: {e}"},
            "pages_norm_count": 0,
            "status": "failed",
            "rows": [],
            "flat_rows": [],
            "review_entry": {
                "paper": pdf.name,
                "type": "defense",
                "last_issues": f"Worker crashed with exception: {e}",
                "classifier_justification": "",
            },
        }


def main():
    parser = argparse.ArgumentParser(
        description="Defense-only SLR extraction pipeline — runs extraction and verification on defensive papers only."
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=None,
        help=f"Number of parallel workers (default: min(DEFAULT_WORKERS={DEFAULT_WORKERS}, num_api_keys))"
    )
    parser.add_argument(
        "--paper", "-p",
        type=str,
        default=None,
        help="Optional: Run only on a single specific paper filename (e.g., -p 1-s2.0-S1361841525002208-main.pdf)"
    )
    parser.add_argument(
        "--source-results",
        type=Path,
        default=RESULTS_FILE,
        help=f"Path to results file to identify defense papers from (default: {RESULTS_FILE})"
    )
    parser.add_argument(
        "--out-results",
        type=Path,
        default=DEFENSE_RESULTS_FILE,
        help=f"Separate output results file (default: {DEFENSE_RESULTS_FILE})"
    )
    parser.add_argument(
        "--out-review",
        type=Path,
        default=DEFENSE_REVIEW_FILE,
        help=f"Separate output review file (default: {DEFENSE_REVIEW_FILE})"
    )
    parser.add_argument(
        "--out-logs",
        type=Path,
        default=DEFENSE_LOG_DIR,
        help=f"Separate output logs directory (default: {DEFENSE_LOG_DIR})"
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=DEFENSE_MD_FILE,
        help=f"Separate markdown table output (default: {DEFENSE_MD_FILE})"
    )
    parser.add_argument(
        "--out-xlsx",
        type=Path,
        default=DEFENSE_XLSX_FILE,
        help=f"Separate Excel spreadsheet output (default: {DEFENSE_XLSX_FILE})"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force re-run on all defensive papers (clears/overwrites previous defense output files)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List detected defense papers and columns without making API calls."
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Export existing defense results to Markdown and Excel without running extraction."
    )
    args = parser.parse_args()

    # Ensure output directories exist
    args.out_results.parent.mkdir(parents=True, exist_ok=True)
    args.out_logs.mkdir(parents=True, exist_ok=True)

    if args.export_only:
        export_defense_results(args.out_results, args.out_review, args.out_md, args.out_xlsx)
        return

    # Display prompt schema details
    try:
        columns = parse_columns_from_prompt(DEFENSE_PROMPT_PATH)
    except Exception as e:
        print(f"Error parsing columns from {DEFENSE_PROMPT_PATH}: {e}")
        return

    print("=" * 70)
    print("DEFENSE-ONLY SLR PIPELINE")
    print(f"Prompt file: {DEFENSE_PROMPT_PATH}")
    print(f"Schema columns ({len(columns)}): {', '.join(slug for slug, _ in columns)}")
    print(f"Separate Results file: {args.out_results}")
    print(f"Separate Review file:  {args.out_review}")
    print(f"Separate Logs folder:  {args.out_logs}")
    print(f"Separate Markdown:     {args.out_md}")
    print(f"Separate Excel:        {args.out_xlsx}")
    print("=" * 70)

    # Identify defense papers from source results
    defense_paper_names = get_defense_papers_from_results(args.source_results)
    if not defense_paper_names:
        print(f"No defense papers found in '{args.source_results}'.")
        return

    if args.paper:
        target_name = Path(args.paper).name
        defense_paper_names = [p for p in defense_paper_names if p == target_name]
        if not defense_paper_names:
            print(f"Error: Specified paper '{target_name}' was not found among defense papers in {args.source_results}.")
            return

    # Verify PDF files exist
    valid_pdfs = []
    missing_pdfs = []
    for name in defense_paper_names:
        pdf_path = PDF_DIR / name
        if pdf_path.exists():
            valid_pdfs.append(pdf_path)
        else:
            missing_pdfs.append(name)

    if missing_pdfs:
        print(f"Warning: {len(missing_pdfs)} PDF(s) not found in '{PDF_DIR}':")
        for m in missing_pdfs:
            print(f"  - {m}")

    print(f"\nDiscovered {len(defense_paper_names)} defense paper(s) in {args.source_results.name} ({len(valid_pdfs)} PDF files found on disk).")

    # Handle force/clean or resume
    if args.force:
        print("\n[--force specified] Clearing existing defense output files to start fresh...")
        if args.out_results.exists():
            args.out_results.unlink()
        if args.out_review.exists():
            args.out_review.unlink()
        already_done = set()
    else:
        already_done = get_already_done_defense(args.out_results, args.out_review)

    pending_pdfs = [p for p in valid_pdfs if p.name not in already_done]
    print(f"Status: {len(already_done)} already completed, {len(pending_pdfs)} pending to extract.")

    if args.dry_run:
        print("\n--- Dry Run Paper List ---")
        for idx, p in enumerate(valid_pdfs, 1):
            status = "[ALREADY DONE]" if p.name in already_done else "[PENDING]"
            print(f"  {idx:2d}. {status} {p.name}")
        print("\nDry run complete. No API calls were made.")
        return

    if not pending_pdfs:
        print("\nAll defense papers have already been processed in separate output files!")
        export_defense_results(args.out_results, args.out_review, args.out_md, args.out_xlsx)
        return

    # Load API keys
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

    num_workers = max(1, num_workers)
    print(f"\nAPI keys loaded: {num_keys}")
    print(f"Workers: {num_workers}")

    # Create RateLimiter
    manager = multiprocessing.Manager()
    limiter = RateLimiter(manager, RATE_LIMITS, api_keys)

    tasks = []
    for i, pdf in enumerate(pending_pdfs):
        tasks.append({
            "pdf_path": str(pdf),
            "api_keys": api_keys,
            "worker_id": (i % num_workers) + 1,
            "limiter": limiter,
        })

    total_ok = 0
    total_failed = 0

    def _save_defense_result(r: dict):
        nonlocal total_ok, total_failed
        log_path = args.out_logs / f"{r['pdf_stem']}__defense.json"
        log_path.write_text(
            json.dumps({
                "classification": r["classification"],
                "attempts": r["log"],
            }, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if r["status"] == "ok":
            for flat_row in r["flat_rows"]:
                append_jsonl(args.out_results, flat_row)
            total_ok += len(r["flat_rows"])
            print(f"  [Saved] {r['pdf_name']}: {len(r['flat_rows'])} row(s) -> {args.out_results.name}")
        else:
            append_jsonl(args.out_review, r["review_entry"])
            total_failed += 1
            print(f"  [Review] {r['pdf_name']} -> {args.out_review.name}")

    # Dispatch tasks
    if num_workers == 1:
        print("Running in sequential mode.\n")
        for t in tasks:
            res = _defense_worker_fn(t)
            _save_defense_result(res)
    else:
        print(f"Running in parallel mode with {num_workers} workers.\n")
        with multiprocessing.Pool(processes=num_workers) as pool:
            for res in pool.imap_unordered(_defense_worker_fn, tasks):
                _save_defense_result(res)

    print(f"\n{'=' * 70}")
    print(f"Defense Pipeline Complete: {total_ok} row(s) saved, {total_failed} paper(s) need review.")
    print(f"{'=' * 70}")

    export_defense_results(args.out_results, args.out_review, args.out_md, args.out_xlsx)


if __name__ == "__main__":
    main()
