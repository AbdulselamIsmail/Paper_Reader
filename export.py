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
    return done


def export():
    if not RESULTS_FILE.exists() or RESULTS_FILE.stat().st_size == 0:
        print("No results to export (results.jsonl is empty or missing).")
        return
    df = pd.read_json(RESULTS_FILE, lines=True)
    if df.empty or "type" not in df.columns:
        print("results.jsonl does not contain valid extraction data yet.")
        return
    with pd.ExcelWriter(OUT_DIR / "slr_table.xlsx") as xw:
        for t in ("attack", "defense"):
            sub = df[df["type"] == t]
            sub.to_excel(xw, sheet_name=t, index=False)
            # Markdown version without the long quote columns
            slim = sub[[c for c in sub.columns if not c.endswith("_quote")]]
            (OUT_DIR / f"{t}_table.md").write_text(slim.to_markdown(index=False), encoding="utf-8")
        if REVIEW_FILE.exists() and REVIEW_FILE.stat().st_size > 0:
            review_df = pd.read_json(REVIEW_FILE, lines=True)
            if not review_df.empty:
                review_df.to_excel(xw, sheet_name="needs_review", index=False)
    print(f"Exported to {OUT_DIR}/slr_table.xlsx and *_table.md")
