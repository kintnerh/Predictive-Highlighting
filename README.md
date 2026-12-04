# Predictive Highlighting: A Study of Reading Salience

**Course:** Natural Language Processing
**Team Name:** Alley Cats  
**Team Members:**
- Hayley Kintner
- Abbey Reith 
- Anthony Dreier

## 1. Overview & Research Questions
This repository implements an end-to-end NLP study on **automated reading salience detection**: identifying literary passages that readers highlight in classic novels, evaluated across unseen books.

1. **Representation Granularity:** How accurately do sparse lexical n-gram representations (TF-IDF) distinguish highlight-worthy passages compared to low-rank dense semantic projections (256-d TruncatedSVD/LSA + 2-layer MLP)?
2. **Narrative Context Integration:** Does incorporating symmetric surrounding narrative context ($\pm 1, \pm 2, \pm 4$ sentences before and after the candidate span) improve cross-book discrimination and per-book top-5 ranking (`NDCG@5`) compared to scoring candidate spans in isolation ($\pm 0$)?

---

## 2. Repository Structure

```text
Predictive-Highlighting-Assignment4/
├── dataCollection/
│   ├── README.md                        # Scraper & Gutenberg alignment documentation
│   ├── gutenberg_goodreads_scraper.py   # Goodreads quote scraper (Project Gutenberg Top 100)
│   ├── gutenberg_quote_context.py       # Full-text search & ±10 sentence context extractor
│   └── inspect_and_split.py             # Corpus audit, contamination filter & work-level split
├── src/
│   ├── data_loader.py                   # 4-book pilot loader & book-level splitter
│   ├── baseline_model.py                # Custom NumPy TF-IDF & Logistic Regression
│   ├── evaluator.py                     # Classification, NDCG@K & Token F1 utility functions
│   ├── test_evaluator.py                # Hand-checked analytical unit tests
│   ├── run_pipeline.py                  # Quick 4-book pilot reproducibility test
│   └── run_full_experiments.py          # Full 68-work dataset builder, ablations & CIs
├── data/
│   ├── README.md                        # Schema & dataset provenance notes
│   ├── sample_corpus.json               # 4-book, 22-sentence pilot corpus (test)
│   ├── split_manifest.csv               # Exact 48/7/13 work-level train/dev/test partition
│   ├── section2_numbers.json            # Full corpus accounting & contamination metrics
│   └── sample_records.csv               # 20-row inspection sample from clean analysis set
├── outputs/
│   ├── evaluator_check.txt              # Verified output from hand-checked unit tests
│   ├── run_log.txt                      # Pilot test execution trace
│   ├── predictions.json                 # Pilot structured predictions
│   ├── sandbox_experiment_results.json  # Main 68-work test results & work-bootstrap 95% CIs
│   └── error_audit_cases.json           # Audited TP, FN, FP & context-rescued test cases
├── FEEDBACK_RESPONSE.md                 # Point-by-point response to Assignment 3 feedback
├── requirements.txt                     # Python package dependencies
└── README.md                            # Setup, reproduction & limitations guide
```

---

## 3. Environment Setup & Package Requirements

Tested on Python 3.10+ (macOS Apple M1 CPU and Linux x86_64):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Core dependencies in `requirements.txt`: `numpy>=1.22.0`, `scipy>=1.8.0`, `pandas>=1.4.0`, `scikit-learn>=1.3.0`, `beautifulsoup4>=4.11.0`, `requests>=2.28.0`, and `matplotlib>=3.7.0`.

---

## 4. Data Collection & Provenance
* **Goodreads Scraping (`dataCollection/gutenberg_goodreads_scraper.py`):** Queries Goodreads quote search for Project Gutenberg's Top 100 downloaded books (accessed October 29, 2026) using `--min-likes 5` (retaining quotes with $>5$ likes, i.e., `LIKES >= 6`; note the script CLI default is `--min-likes 10` unless `--min-likes 5` is passed). Raw output (`quotes.csv`): `6,953` rows across `79` titles and `58` authors.
* **Gutenberg Context Alignment (`dataCollection/gutenberg_quote_context.py`):** Locates each quote inside the cleaned Project Gutenberg plain-text novel via exact word-sequence match or $\ge 70\%$ fuzzy `SequenceMatcher` coverage, extracting up to $\pm 10$ surrounding sentences (`BEFORE QUOTE` and `AFTER QUOTE`). Located `5,289` rows (`77.7%` of unique attempted quotes); `33` rows have empty `AFTER QUOTE` fields because the quotation appears at the end of a chapter or book.
* **Clean Analysis Corpus & Work-Level Split (`dataCollection/inspect_and_split.py`):** Removes `11` Spanish-language rows (*Don Quijote*) and `237` cross-listing duplicates, yielding **`5,041` unique English highlights across `68` works**. Because `13.9%` of surrounding context sentences overlap with *another* Goodreads quote in the same work, all known quotes are filtered out before sampling `4,990` unobserved non-highlight context candidates (`N = 10,031` total). Partitioned strictly by work (`seed=42`): **48 train** (`7,553` candidates), **7 dev** (`1,009` candidates), and **13 untouched test** (`1,469` candidates).

---

## 5. Reproducing the Results

### Step 1: Hand-Checked Evaluator Unit Tests
Verifies analytical Token F1 (`0.6154`) and `NDCG@3` (`0.9197`) plus empty/zero edge cases:
```bash
python3 src/test_evaluator.py
```

### Step 2: Quick 4-Book Pilot Smoke Test (Reproducibility Check)
Runs the lightweight NumPy baseline on `data/sample_corpus.json` (`austen_pride_and_prejudice` and `bronte_wuthering_heights` for train [12 sentences, 4 highlights]; `fitzgerald_great_gatsby` and `shelley_frankenstein` for dev [10 sentences, 5 highlights]):
```bash
python3 src/run_pipeline.py
```
*Pilot Smoke-Test Output:* Accuracy = `70.00%` (7/10), Precision = `0.7500`, Recall = `0.6000`, **Positive-Class F1 = `0.6667`**, Macro `NDCG@5` = `0.8467` (`1.0000` on *The Great Gatsby*, `0.6934` on *Frankenstein*). Note: `self_overlap_sanity_check` in `outputs/predictions.json` verifies exact string identity on true highlights and is not a boundary-prediction metric.

### Step 3: Full 68-Work Experiments, Context Ablations & Work-Bootstrap CIs
When `data/gutenberg_goodreads_quotes_with_context.csv` (or prebuilt `outputs/salience_dataset.csv`) is present, run the full comparison across identical work partitions, candidates, and labels:
```bash
python3 src/run_full_experiments.py \
  --input-csv data/gutenberg_goodreads_quotes_with_context.csv \
  --dataset-csv outputs/salience_dataset.csv \
  --results-json outputs/experiment_results.json
```

---

## 6. Main Untouched Test Results (13 Works, $N = 1,469$)

Primary classification metric: **Macro F1** ($	au = 0.50$). Primary ranking metric: per-work **Macro NDCG@5**. Uncertainty: **95% confidence intervals** from 1,000 work-level bootstrap resamples.

| Model & Context Representation | Window | Dev Macro F1 | Test Acc | Test Macro F1 | 95% Work-Boot CI | ROC-AUC | Macro NDCG@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + LogReg (Isolated Baseline) | $\pm 0$ | **0.7858** | 71.07% | 0.7104 | [0.6634, 0.7570] | 0.7835 | 0.8603 |
| TF-IDF + LogReg (Naive Concat) | $\pm 1$ | 0.6700 | 63.24% | 0.6324 | [0.5896, 0.6756] | 0.7100 | 0.8342 |
| TF-IDF + LogReg (Naive Concat) | $\pm 2$ | 0.6527 | 65.55% | 0.6552 | [0.6249, 0.6833] | 0.6998 | 0.8125 |
| TF-IDF + LogReg (Naive Concat) | $\pm 4$ | 0.6571 | 67.12% | 0.6699 | [0.6389, 0.6955] | 0.7345 | 0.8413 |
| TF-IDF + LogReg (Separate Context) | $\pm 1$ | 0.7561 | 70.66% | 0.7064 | [0.6555, 0.7559] | 0.7771 | **0.8782** |
| TF-IDF + LogReg (Separate Context) | $\pm 2$ | 0.7630 | 70.73% | 0.7072 | [0.6624, 0.7511] | 0.7809 | 0.8741 |
| **TF-IDF + LogReg (Separate Context)** | **$\pm 4$** | 0.7619 | **73.11%** | **0.7311** | **[0.6842, 0.7792]** | **0.8044** | 0.8429 |
| LSA-256 Dense + 2-Layer MLP (Isolated) | $\pm 0$ | 0.7131 | 69.16% | 0.6915 | [0.6476, 0.7378] | 0.7673 | 0.8419 |
| LSA-256 Dense + 2-Layer MLP (Sep. Ctx) | $\pm 2$ | 0.7193 | 70.59% | 0.7059 | [0.6735, 0.7320] | 0.7581 | 0.8111 |

---

## 7. Known Limitations
* **Positive-Unlabeled (PU) Ground Truth:** Non-quoted candidates ($y=0$) represent *unobserved/unhighlighted* passages rather than verified non-salient prose; genuinely aphoristic sentences that fell below Goodreads' $>5$-like threshold are labeled $0$.
* **Work-Level Split vs. Author Overlap:** Partitioning by work guarantees zero book overlap across train/dev/test splits, but `7` multi-book authors (e.g., Jane Austen) appear in more than one split.
* **Symmetric Context vs. Past-Only Context:** All context windows ($\pm w$) include both preceding (`BEFORE QUOTE`) and following (`AFTER QUOTE`) sentences and should not be interpreted as causal/past-only reading models.
val reporting.
