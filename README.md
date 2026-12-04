# Predictive Highlighting: A Study of Reading Salience

**Course:** Natural Language Processing
**Team Name:** Alley Cats  
**Team Members:**
- Hayley Kintner
- Abbey Reith 
- Anthony Dreier

## 1. Overview & Research Questions
This repository contains the data collection, leakage-controlled splitting, modeling, evaluation, and error-audit code for studying automated reading salience detection across classic literature.

1. **Representation Granularity:** To what extent do sparse lexical n-gram representations (TF-IDF) predict highlight-worthy literary passages compared to dense semantic projections (LSA-256 + MLP / Sentence-BERT)?
2. **Narrative Context Integration:** Does incorporating surrounding narrative context ($\pm 1, \pm 2, \pm 4$ sentences) improve passage discrimination and per-book ranking over evaluating candidate spans in isolation ($\pm 0$)?

---

## 2. Repository Structure

```text
Predictive-Highlighting-Assignment4/
├── dataCollection/
│   ├── README.md                        # Scraper and alignment documentation
│   ├── gutenberg_goodreads_scraper.py   # Goodreads quote scraper (likes > 5)
│   ├── gutenberg_quote_context.py       # Project Gutenberg text search & context extractor
│   └── inspect_and_split.py             # Corpus audit, contamination check & work split
├── src/
│   ├── data_loader.py                   # Pilot corpus loader & book-level splitter
│   ├── baseline_model.py                # Custom NumPy TF-IDF & Logistic Regression
│   ├── evaluator.py                     # Token-level F1 & NDCG@K evaluation engine
│   ├── test_evaluator.py                # Hand-checked analytical unit tests
│   ├── run_pipeline.py                  # Quick 4-book pilot demonstration runner
│   └── run_full_experiments.py          # Full 68-work dataset builder, ablations & CIs
├── data/
│   ├── README.md                        # Schema & dataset provenance notes
│   ├── sample_corpus.json               # 4-book pilot corpus for quick testing
│   ├── split_manifest.csv               # Exact 48/7/13 work-level train/dev/test partition
│   ├── section2_numbers.json            # Full corpus accounting & contamination metrics
│   └── sample_records.csv               # 20-row inspection sample from clean analysis set
├── outputs/
│   ├── evaluator_check.txt              # Verified output from hand-checked unit tests
│   ├── run_log.txt                      # Pilot execution trace
│   ├── predictions.json                 # Pilot structured predictions
│   ├── sandbox_experiment_results.json  # Main 68-work test results & bootstrap 95% CIs
│   └── error_audit_cases.json           # Audited TP, FN, FP & context-rescued test cases
├── FEEDBACK_RESPONSE.md                 # Response to Assignment 3 methodological feedback
├── requirements.txt                     # Python dependencies
└── README.md                            # Setup, reproduction & limitations guide
```

---

## 3. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 4. Reproducing the Results

### Step 1: Verify Evaluator Unit Tests (Hand-Checked Sanity Test)
Runs analytical assertions confirming exact agreement on Token F1 (`0.6154`) and NDCG@3 (`0.9197`):
```bash
python3 src/test_evaluator.py
```

### Step 2: Quick Pilot Demonstration (4 Books, 22 Sentences)
Runs the self-contained pilot pipeline on `data/sample_corpus.json`:
```bash
python3 src/run_pipeline.py
```

### Step 3: Full 68-Work Experiments, Ablations & Bootstrap CIs
When `data/gutenberg_goodreads_quotes_with_context.csv` (or prebuilt `outputs/salience_dataset.csv`) is present, run the full experiment suite across isolated ($w=0$), naive concatenation ($w \in \{1,2,4\}$), separate feature-block fusion ($w \in \{1,2,4\}$), and dense LSA-256 + MLP conditions:
```bash
python3 src/run_full_experiments.py \
  --input-csv data/gutenberg_goodreads_quotes_with_context.csv \
  --dataset-csv outputs/salience_dataset.csv \
  --results-json outputs/experiment_results.json
```
---

## 5. Summary of Untouched Test Results (13 Works, $N = 1,469$)

| Model & Context Condition | Window | Test Acc | Test Macro F1 | 95% Work-Boot CI | ROC-AUC | Macro NDCG@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + LogReg (Isolated Baseline) | $\pm 0$ | 71.07% | 0.7104 | [0.6634, 0.7570] | 0.7835 | 0.8603 |
| TF-IDF + LogReg (Naive Concat) | $\pm 1$ | 63.24% | 0.6324 | [0.5896, 0.6756] | 0.7100 | 0.8342 |
| TF-IDF + LogReg (Separate Context) | $\pm 1$ | 70.66% | 0.7064 | [0.6555, 0.7559] | 0.7771 | **0.8782** |
| **TF-IDF + LogReg (Separate Context)** | **$\pm 4$** | **73.11%** | **0.7311** | **[0.6842, 0.7792]** | **0.8044** | 0.8429 |
| LSA-256 Dense + 2-Layer MLP (Sep. Ctx) | $\pm 2$ | 70.59% | 0.7059 | [0.6735, 0.7320] | 0.7581 | 0.8111 |

---

## 6. Data Access & Known Limitations
* **Data Access:** Raw full-text novels are public-domain texts from Project Gutenberg (`gutenberg.org`), and quotation metadata was collected via `dataCollection/gutenberg_goodreads_scraper.py` (accessed October 29, 2026). To keep the submission archive lightweight, `data/split_manifest.csv`, `data/section2_numbers.json`, and `data/sample_records.csv` are bundled directly; full scraped CSVs can be regenerated using the scripts in `dataCollection/`.
* **Known Limitations:** Negative examples represent *unhighlighted* surrounding sentences rather than verified non-salient prose; Goodreads quotes over-represent 19th- and early-20th-century English classics; and 7 authors with multiple works appear across train/dev/test splits despite zero book overlap.
 and bootstrap confidence interval reporting.
* Final paper compilation and GitHub cleanup.
