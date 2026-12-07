# Paper Reader — Automated SLR Data Extraction Pipeline

An automated pipeline that reads academic PDF papers, classifies them as **attack** or **defense** contributions in the domain of *privacy/security in Federated Learning*, then extracts structured empirical data into a standardized table — verified by an LLM judge — and exports everything to Markdown and Excel.

Built for a Systematic Literature Review (SLR) on **Data Reconstruction Attacks and Defenses in Federated Learning**.

---

## Table of Contents

- [How It Works](#how-it-works)
- [Architecture Overview](#architecture-overview)
- [Pipeline Stages](#pipeline-stages)
  - [Stage 1 — Classification (Triage)](#stage-1--classification-triage)
  - [Stage 2 — Extraction](#stage-2--extraction)
  - [Stage 3 — LLM-as-a-Judge Verification](#stage-3--llm-as-a-judge-verification)
  - [Stage 4 — Retry Loop](#stage-4--retry-loop)
  - [Stage 5 — Export](#stage-5--export)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
  - [Main Pipeline (Full Run)](#main-pipeline-full-run)
  - [Defense-Only Pipeline](#defense-only-pipeline)
  - [Counting & Summary](#counting--summary)
- [Prompt System](#prompt-system)
- [Dynamic Schema System](#dynamic-schema-system)
- [Rate Limiting & Parallelism](#rate-limiting--parallelism)
- [Output Files](#output-files)
- [Resumability](#resumability)

---

## How It Works

```
papers/*.pdf
     │
     ▼
┌─────────────────────────────────┐
│  Stage 1: CLASSIFIER            │  gemini-3.1-flash-lite
│  Reads first ~12k chars         │
│  → "attack" / "defense" / "both"│
└──────────────┬──────────────────┘
               │
     ┌─────────┴─────────┐
     ▼                   ▼
 attack.txt          defense.txt       ← prompt templates
     │                   │
     ▼                   ▼
┌─────────────────────────────────┐
│  Stage 2: EXTRACTOR             │  gemini-3.6-flash
│  Full paper text → structured   │
│  JSON rows with evidence quotes │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Stage 3: LLM JUDGE             │  gemini-3.6-flash
│  Verifies every extracted value │
│  against the original paper     │
└──────────────┬──────────────────┘
               │
          ┌────┴────┐
          │ Issues? │
          └────┬────┘
        No ┌───┘└───┐ Yes
           ▼        ▼
        ✅ ACCEPT   🔄 RETRY (up to 3×)
           │             │ feedback loop
           ▼             └──→ back to Stage 2
   output/results.jsonl
   output/slr_table.xlsx
```

---

## Architecture Overview

| File | Role |
|------|------|
| `slr_pipeline.py` | **Main entry point** — orchestrates the full classify → extract → verify → export pipeline across all papers in `papers/` |
| `defense_pipeline.py` | **Defense-only re-run** — skips classification, re-extracts only defense papers (identified from a prior run) into separate output files |
| `agents.py` | **LLM agents** — `classify()`, `extract()`, `llm_verify()`, and the retry-loop `process()` function; all Gemini API calls go through `call_gemini()` |
| `schemas.py` | **Dynamic Pydantic models** — parses the markdown table in each prompt file and auto-generates typed `Row` and `ExtractionResult` models at runtime |
| `config.py` | **Configuration** — model names, paths, rate limits, API key loading |
| `pdf_utils.py` | **PDF handling** — text extraction via PyMuPDF, page-level normalization, quote verification |
| `rate_limiter.py` | **Cross-process rate limiter** — RPM token bucket + RPD daily counter per (api_key, model) pair with dynamic key rotation |
| `export.py` | **Export** — flattens structured rows into JSONL, generates Markdown tables and Excel spreadsheets |
| `count_papers.py` | **Summary utility** — prints statistics on processed papers, row counts, and missing PDFs |
| `prompts/attack.txt` | Extraction prompt template for attack papers (12 columns) |
| `prompts/defense.txt` | Extraction prompt template for defense papers (11 columns) |

---

## Pipeline Stages

### Stage 1 — Classification (Triage)

**Model:** `gemini-3.1-flash-lite` (cheap & fast)

The classifier reads the first ~12,000 characters of the paper and assigns one of:
- `attack` — the paper's main contribution is an attack/threat/exploit
- `defense` — main contribution is a defense/detection/mitigation
- `both` — substantially contributes both (runs extraction twice, once per label)
- Anything else → paper is skipped and logged to `needs_review.jsonl`

Classifications are cached in log files so re-runs don't repeat this call.

### Stage 2 — Extraction

**Model:** `gemini-3.6-flash`

Based on the classification label, the extractor receives:
- **System prompt:** The domain-specific extraction template from `prompts/{label}.txt` plus standardized output rules requiring a `{value, quote}` pair for every field
- **User prompt:** The full paper text (all pages with `[[PAGE N]]` markers)

The model returns structured JSON conforming to a dynamically-generated Pydantic schema (one `Evidence` object per table column per row).

**Attack schema columns (12):**
`Citation`, `Attack Name`, `Server Assumption`, `Auxiliary Data Used?`, `Modality`, `Target Dataset`, `Input Dimensions`, `Batch Size`, `Threshold Met?`, `Visual/Audio Metrics`, `Text Metrics`, `Execution Time`

**Defense schema columns (11):**
`Citation`, `Mechanism`, `Modality/Dataset`, `Input Dimensions`, `Batch Size`, `Model Architecture`, `Threat Evaluated`, `Baseline Accuracy`, `Defended Accuracy`, `Attacker Fidelity/Privacy Metric`, `System Overhead`

### Stage 3 — LLM-as-a-Judge Verification

**Model:** `gemini-3.6-flash`

A second LLM call receives both the original paper text and the extracted rows, then evaluates each row on:

1. **Correctness** — Are the values factually accurate? (conceptual match, not verbatim)
2. **Missing/Unreported** — Are `Not Reported` / `N/A` values legitimate?
3. **Scope** — Does each row represent an actual proposed method, not just a cited baseline?
4. **Completeness** — Are any major methods from the paper missing from the extraction?

Returns `supported=True/False` per row, plus a list of `missed_methods`.

### Stage 4 — Retry Loop

Up to **3 attempts** (configurable via `MAX_RETRIES`):

1. Extract → Verify
2. If the judge finds issues, the specific error messages are fed back to the extractor as corrective feedback
3. The extractor re-runs with the feedback appended to the user prompt
4. If all attempts are exhausted, any rows that the judge approved on the final attempt are still saved; the rest go to manual review

### Stage 5 — Export

After all papers are processed:
- **JSONL:** One row per extracted data point → `output/results.jsonl`
- **Markdown:** Separate `attack_table.md` and `defense_table.md` (without quote columns for readability)
- **Excel:** `slr_table.xlsx` with sheets for `attack`, `defense`, and `needs_review`
- **Logs:** Per-paper JSON logs with full attempt history → `output/logs/`

---

## Project Structure

```
Paper_Reader/
├── .env                    # API keys (not committed)
├── requirements.txt        # Python dependencies
├── config.py               # Models, paths, rate limits
├── slr_pipeline.py         # Main pipeline entry point
├── defense_pipeline.py     # Defense-only re-extraction pipeline
├── agents.py               # LLM agent functions (classify, extract, verify)
├── schemas.py              # Dynamic Pydantic model generation
├── pdf_utils.py            # PDF text extraction & quote verification
├── rate_limiter.py         # Cross-process rate limiter with key rotation
├── export.py               # JSONL/Markdown/Excel export utilities
├── count_papers.py         # Summary statistics utility
├── prompts/
│   ├── attack.txt          # Attack extraction prompt template
│   └── defense.txt         # Defense extraction prompt template
├── papers/                 # Place your PDF files here
└── output/                 # Auto-created results directory
    ├── results.jsonl       # All extracted rows (main pipeline)
    ├── needs_review.jsonl  # Papers that failed extraction
    ├── attack_table.md     # Markdown export (attacks)
    ├── defense_table.md    # Markdown export (defenses)
    ├── slr_table.xlsx      # Excel workbook with all sheets
    ├── logs/               # Per-paper detailed logs
    ├── defense_results.jsonl     # Defense-only pipeline output
    ├── defense_needs_review.jsonl
    ├── defense_table_new.md
    ├── defense_results.xlsx
    └── defense_logs/
```

---

## Setup

### 1. Install Dependencies

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

pip install -r requirements.txt
```

### 2. Configure API Keys

Create a `.env` file in the project root:

```env
# Single key (sequential processing)
GEMINI_API_KEY=your_api_key_here

# Multiple keys (parallel processing — comma-separated)
GEMINI_API_KEYS=key1,key2,key3

# Optional: Override default rate limits (free tier defaults shown)
RATE_LIMIT_3_6_FLASH_RPM=5
RATE_LIMIT_3_6_FLASH_RPD=20
```

Get your API key(s) from [Google AI Studio](https://aistudio.google.com/apikey). Check your actual rate limits at [aistudio.google.com/rate-limit](https://aistudio.google.com/rate-limit).

### 3. Add Papers

Place your PDF files in the `papers/` directory.

---

## Usage

### Main Pipeline (Full Run)

Processes **all** PDFs in `papers/` through the full classify → extract → verify pipeline:

```bash
# Default workers (auto-scales to number of API keys)
python slr_pipeline.py

# Custom worker count
python slr_pipeline.py --workers 4
python slr_pipeline.py -w 1          # Sequential mode (useful for debugging)
```

Re-running is safe — already-processed papers are automatically skipped.

### Defense-Only Pipeline

Re-runs extraction **only for defense papers** already identified in `output/results.jsonl`, saving to separate output files. Useful when you've updated the defense prompt and want to re-extract without re-classifying.

```bash
# Process all defense papers
python defense_pipeline.py

# Process a single specific paper
python defense_pipeline.py -p "paper_filename.pdf"

# Preview what would run (no API calls)
python defense_pipeline.py --dry-run

# Force re-extraction of a specific paper
python defense_pipeline.py -p "paper_filename.pdf" --force

# Force re-extraction of ALL defense papers
python defense_pipeline.py --force

# Re-export existing results without re-extracting
python defense_pipeline.py --export-only
```

### Counting & Summary

Print statistics on processed papers:

```bash
python count_papers.py
```

Output example:
```
============================================================
           SLR EXTRACTION SUMMARY & PAPER COUNTS
============================================================
Total Rows in results.jsonl:         85
  - Attack Rows:                     52
  - Defense Rows:                    33
------------------------------------------------------------
Unique PDF Files Processed:          40
  - Attack Only:                     25
  - Defense Only:                    12
  - Both Attack & Defense:           3
------------------------------------------------------------
...
```

---

## Prompt System

Extraction prompts live in `prompts/` as plain text files. Each prompt defines:

1. **Domain context** — What to extract and from what perspective
2. **Strict extraction rules** — SOTA-only, row isolation, dataset filtering, missing data handling
3. **Markdown table schema** — The exact columns to populate

The pipeline dynamically reads the table headers from the prompt file and auto-generates matching Pydantic models. **To add a new extraction category**, simply:

1. Create `prompts/newlabel.txt` with your extraction rules and a markdown table header
2. The schema system will auto-generate the corresponding `Row_newlabel` model
3. Add classification logic to route papers to the new label

### Key Extraction Rules

- **SOTA-Only:** Only extract metrics for the paper's novel contribution, not baselines
- **High-Dimensional Filtering:** Reject toy datasets (CIFAR-10/MNIST for vision, single-word for text)
- **Row Isolation:** Separate row for each parameter/configuration variation
- **Evidence Grounding:** Every extracted value requires a supporting quote from the paper

---

## Dynamic Schema System

The schema system (`schemas.py`) automatically builds Pydantic models from prompt files:

```
prompts/defense.txt
  └─ Table header: | Citation | Mechanism | Modality/Dataset | ...
       └─ Slugified: citation, mechanism, modality_dataset, ...
            └─ Row_defense(citation: Evidence, mechanism: Evidence, ...)
                 └─ ExtractionResult_defense(rows: list[Row_defense])
```

Each field uses the `Evidence` type:
```python
class Evidence(BaseModel):
    value: str   # the extracted value (e.g., "82.4%")
    quote: str   # verbatim text from the paper supporting it
```

This means changing the extraction schema is as simple as editing the markdown table in the prompt file — no code changes needed.

---

## Rate Limiting & Parallelism

The pipeline supports **multi-key parallel processing** with a shared cross-process rate limiter:

- **RPM (Requests Per Minute):** Token bucket algorithm — each key refills tokens at the configured rate
- **RPD (Requests Per Day):** Daily counter per (key, model) pair with automatic 24h reset
- **Dynamic Key Rotation:** When making an API call, the limiter picks the best available key:
  1. Skips keys that have exhausted their daily limit
  2. Prefers keys with available RPM tokens, balanced by lowest daily usage
  3. If all keys are RPM-throttled, waits for the shortest refill time
  4. If all keys are daily-exhausted, sleeps until the earliest daily reset

Workers run as separate OS processes via `multiprocessing.Pool`, each with their own `genai.Client` instances. The rate limiter state is shared through `multiprocessing.Manager`.

**API call retry logic** (in `call_gemini`):
- Retries on HTTP 429, 500, 502, 503, 504 with exponential backoff
- Retries on network errors (connection/timeout)
- On JSON parse/truncation errors, automatically doubles `max_output_tokens` and retries

---

## Output Files

### Main Pipeline (`slr_pipeline.py`)

| File | Description |
|------|-------------|
| `output/results.jsonl` | One JSON line per extracted row (all attack + defense rows) |
| `output/needs_review.jsonl` | Papers that failed extraction after all retries |
| `output/attack_table.md` | Markdown table of attack results (without quote columns) |
| `output/defense_table.md` | Markdown table of defense results (without quote columns) |
| `output/slr_table.xlsx` | Excel workbook: `attack`, `defense`, `needs_review` sheets |
| `output/logs/{paper}__attack.json` | Detailed extraction log with all attempts, rows, and issues |
| `output/logs/{paper}__defense.json` | Same for defense extractions |

### Defense-Only Pipeline (`defense_pipeline.py`)

| File | Description |
|------|-------------|
| `output/defense_results.jsonl` | Defense-only extracted rows |
| `output/defense_needs_review.jsonl` | Defense papers that failed |
| `output/defense_table_new.md` | Markdown table |
| `output/defense_results.xlsx` | Excel workbook |
| `output/defense_logs/{paper}__defense.json` | Detailed logs |

Each row in `results.jsonl` contains:
- `paper` — PDF filename
- `type` — `"attack"` or `"defense"`
- One key per schema column (e.g., `citation`, `mechanism`) with the extracted value
- One `{column}_quote` key per column with the supporting evidence quote
- `page` — the page number where the first quote was found
- `retries` — number of retry attempts needed

---

## Resumability

Both pipelines are fully **resumable**:

- `slr_pipeline.py` checks `results.jsonl`, `needs_review.jsonl`, and log files before processing each paper. Already-completed (paper, label) pairs are skipped.
- `defense_pipeline.py` checks its own separate output files (`defense_results.jsonl`, `defense_needs_review.jsonl`).
- Classification results are cached in log files, so re-runs reuse the cached label without an API call.
- Use `--force` to override and re-process papers.

---

## Models Used

| Role | Model | Purpose |
|------|-------|---------|
| Classifier | `gemini-3.1-flash-lite` | Cheap triage — reads first 12k chars to decide attack/defense/both |
| Extractor | `gemini-3.6-flash` | Full paper extraction with structured JSON output (up to 24k output tokens) |
| Verifier | `gemini-3.6-flash` | LLM-as-a-judge — validates extracted values against the paper |

Models are configurable in `config.py`.
