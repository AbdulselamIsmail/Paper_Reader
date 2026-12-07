import json
from pathlib import Path

import pandas as pd

from config import RESULTS_FILE, REVIEW_FILE, OUT_DIR
from pdf_utils import find_page


def flatten(paper: str, label: str, row, pages_norm, retries: int) -> dict:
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
    if RESULTS_FILE.exists():
        for line in RESULTS_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                d = json.loads(line)
                done.add((d["paper"], d["type"]))
    # Also check log files for completed extractions that yielded 0 rows
    from config import LOG_DIR, PDF_DIR
    if LOG_DIR.exists():
        for log_file in LOG_DIR.glob("*__*.json"):
            parts = log_file.stem.rsplit("__", 1)
            if len(parts) == 2:
                stem, label = parts
                try:
                    data = json.loads(log_file.read_text(encoding="utf-8"))
                    attempts = data.get("attempts", [])
                    if attempts and any("rows" in att for att in attempts):
                        for pdf in PDF_DIR.glob(f"{stem}.pdf"):
                            done.add((pdf.name, label))
                except Exception:
                    pass
    return done


def review_done() -> set:
    done = set()
    if REVIEW_FILE.exists():
        for line in REVIEW_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                d = json.loads(line)
                paper = d.get("paper")
                label = d.get("type")
                if paper and label:
                    done.add((paper, label))
    return done


from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE


def _clean_for_excel(val):
    if isinstance(val, str):
        return ILLEGAL_CHARACTERS_RE.sub("", val)
    return val


def export():
    if not RESULTS_FILE.exists() or RESULTS_FILE.stat().st_size == 0:
        print("No results to export (results.jsonl is empty or missing).")
        return
    df = pd.read_json(RESULTS_FILE, lines=True)
    if df.empty or "type" not in df.columns:
        print("results.jsonl does not contain valid extraction data yet.")
        return

    # Always generate Markdown tables first
    for t in ("attack", "defense"):
        sub = df[df["type"] == t]
        slim = sub[[c for c in sub.columns if not c.endswith("_quote")]]
        (OUT_DIR / f"{t}_table.md").write_text(slim.to_markdown(index=False), encoding="utf-8")
    print(f"Exported Markdown tables: {OUT_DIR}/attack_table.md, {OUT_DIR}/defense_table.md")

    # Sanitize control characters (e.g. \x17) extracted from PDFs before writing to Excel
    clean_df = df.map(_clean_for_excel)

    try:
        with pd.ExcelWriter(OUT_DIR / "slr_table.xlsx") as xw:
            for t in ("attack", "defense"):
                sub = clean_df[clean_df["type"] == t]
                sub.to_excel(xw, sheet_name=t, index=False)
            if REVIEW_FILE.exists() and REVIEW_FILE.stat().st_size > 0:
                review_df = pd.read_json(REVIEW_FILE, lines=True)
                if not review_df.empty:
                    clean_review = review_df.map(_clean_for_excel)
                    clean_review.to_excel(xw, sheet_name="needs_review", index=False)
        print(f"Exported Excel spreadsheet: {OUT_DIR}/slr_table.xlsx")
    except PermissionError:
        print(
            f"\n[Warning] Could not update '{OUT_DIR / 'slr_table.xlsx'}' because it is currently open in Excel.\n"
            f"Please close the file in Excel, then run: python -c \"from export import export; export()\""
        )
