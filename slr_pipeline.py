"""
SLR extraction pipeline: classify -> extract -> verify -> retry -> export.

Setup:
    pip install -r requirements.txt
    Add GEMINI_API_KEY to .env (or export GEMINI_API_KEY=...)

Layout:
    papers/            your PDFs
    prompts/attack.txt your attack extraction prompt
    prompts/defense.txt your defense extraction prompt
    output/            results, logs, review queue (created automatically)

Run:  python slr_pipeline.py
Re-running resumes: papers already processed are skipped.
"""
import json
import sys

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from config import OUT_DIR, LOG_DIR, PDF_DIR, RESULTS_FILE, REVIEW_FILE
from pdf_utils import load_paper
from agents import classify, process
from export import already_done, flatten, append_jsonl, export


def main():
    OUT_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    done = already_done()

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"Warning: No PDF files found in '{PDF_DIR}' folder.")

    for pdf in pdf_files:
        print(f"\n" + "#" * 70)
        print(f"Processing Paper: {pdf.name}")
        print("#" * 70)
        text, pages_norm = load_paper(pdf)
        cls = classify(text)
        labels = ["attack", "defense"] if cls.label == "both" else [cls.label]

        for label in labels:
            if (pdf.name, label) in done:
                print(f"\n  Skipping [{label}] for {pdf.name} (already processed in previous run).")
                continue
            rows, n, log = process(pdf, label, text, pages_norm)
            (LOG_DIR / f"{pdf.stem}__{label}.json").write_text(
                json.dumps({"classification": cls.model_dump(), "attempts": log}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if rows is not None:
                for r in rows:
                    append_jsonl(RESULTS_FILE, flatten(pdf.name, label, r, pages_norm, n))
                print(f"\n  [OK] [{label}] COMPLETED after {n} attempt(s): {len(rows)} row(s) saved to {RESULTS_FILE.name}")
            else:
                append_jsonl(REVIEW_FILE, {
                    "paper": pdf.name, "type": label,
                    "last_issues": "; ".join(log[-1]["issues"]),
                    "classifier_justification": cls.justification,
                })
                print(f"\n  [X] [{label}] FAILED: logged to {REVIEW_FILE.name} for manual review")

    export()


if __name__ == "__main__":
    main()