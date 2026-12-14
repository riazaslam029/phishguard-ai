# PhishGuard AI — Intelligent Phishing URL and Website Detection System

**Course:** AIC354 — Machine Learning Fundamentals  
**Instructor:** Fraz Aslam  
**Maximum Marks:** 50  
**Project Type:** Individual Machine Learning Engineering & Research Project  

PhishGuard AI is an end-to-end, reproducible phishing detection system built on the official **UCI PhiUSIIL Phishing URL (Website) Dataset (ID 967)**. It enforces a strict **two-pipeline architecture** separating safe, deterministic live URL scanning from offline webpage-feature research benchmarking, and integrates **SHAP Explainable AI**, **Split-Conformal Uncertainty Quantification**, **Isotonic 0–100 Risk Calibration**, and **Isolation Forest Structural Anomaly Detection** inside an interactive 8-page **Streamlit** application.

---

## 1. Critical Two-Pipeline Architecture

1. **Pipeline A — Live URL-Only Scanner (`url_only`, 19 Deterministic Features)**
   - Extracts 19 lexical and structural features solely from the pasted URL string (`extract_url_features`) without fetching webpages, resolving DNS, following redirects, or executing JavaScript.
   - Guarantees identical feature names, ordering, data types, and deterministic definitions across training (`extract_url_dataframe(df["URL"])`) and live inference.
2. **Pipeline B — Full-Feature Research Benchmark (`full_feature`, 49 Eligible Features)**
   - Evaluates models offline using the 49 eligible numeric URL, corpus-statistical, and HTML/DOM webpage features provided in the UCI dataset.
   - Explicitly labeled as **offline benchmark analysis only**, never exposed as a live URL scanner.

### Feature Leakage & Extraction Artifact Defenses
- **`FILENAME`, `URL`, `Domain`, `TLD`, `Title`:** Excluded from numeric model inputs to prevent record-ID or high-cardinality string memorization.
- **`URLSimilarityIndex` Excluded:** Inspection showed `URLSimilarityIndex == 100.0` for **100%** of the 134,850 legitimate rows (`std = 0.0`, Pearson $r = 0.86036$ with `label`), confirming target-coupled corpus construction leakage.
- **CSV `URLLength` Offset Artifact:** `URLLength - len(URL) == 0` occurred in 48,644 phishing rows and 0 legitimate rows (`diff == -1` in 52,299 phishing and 134,850 legitimate rows). Pipeline A therefore extracts URL-only features cleanly and deterministically from `df["URL"]`.
- **URL-Grouped Partitioning:** All 235,795 original records are preserved and partitioned via `StratifiedGroupKFold` grouped by normalized URL into disjoint Train (`161,688`, 68.6%), Calibration (`26,948`, 11.4%), and Untouched Held-Out Test (`47,159`, 20.0%) splits so none of the 425 duplicate URLs cross splits.

---

## 2. Repository Structure

```text
phishguard-ai/
├── app/
│   ├── streamlit_app.py              # 8-page Streamlit application entrypoint
│   ├── ui_utils.py                   # Caching, artifact loaders, CSS styling
│   └── views/                        # 8 modular Streamlit page modules
├── frontend/
│   └── index.html                    # Custom Tailwind + Chart.js UI wired to /api/*
├── data/
│   ├── raw/                          # Untouched UCI CSV (excluded from Git; see data/raw/README.md)
│   └── processed/                    # Cached deterministic URL feature matrix
├── docs/
│   ├── ACADEMIC_PROJECT_REPORT.md    # Formal AIC354 academic project report
│   └── VIVA_PREPARATION_NOTES.md     # Algorithm & advanced feature viva notes
├── models/
│   ├── url_only/                     # 6 fitted sklearn Pipelines + metadata JSONs
│   ├── full_feature/                 # 6 fitted offline benchmark Pipelines + metadata JSONs
│   └── advanced/                     # SHAP background, Conformal calibrators, Isolation Forest
├── notebooks/
│   └── phishguard_research_workflow.ipynb  # Executed reproducible research notebook
├── reports/
│   ├── figures/                      # 10 EDA + 7 model eval + SHAP + Conformal + Anomaly plots
│   └── metrics/                      # JSON & CSV audits, test metrics, SHAP/Conformal/Anomaly stats
├── scripts/
│   ├── build_notebook.py             # Generates the research notebook
│   └── run_all.py                    # End-to-end pipeline orchestrator
├── src/phishguard/
│   ├── config.py, logger.py          # Paths, seeds (RANDOM_STATE=42), academic constants
│   ├── data_loader.py                # Official UCI ID 967 download & inspection
│   ├── features.py                   # Safe URL validation & 19-feature deterministic extractor
│   ├── splitting.py                  # URL-grouped stratified Train / Cal / Test splits
│   ├── eda.py                        # Quality/leakage audits & 10 EDA figures
│   ├── modeling.py                   # 6-model CV tuning & held-out evaluation
│   ├── explainability.py             # SHAP TreeExplainer/LinearExplainer + faithfulness checks
│   ├── conformal.py                  # Split-Conformal & Mondrian prediction sets + Isotonic risk
│   ├── anomaly.py                    # Isolation Forest structural outlier evaluation
│   └── inference.py                  # Unified offline live-scanner service
├── tests/
│   └── test_phishguard.py            # pytest unit & integration suite
├── pyproject.toml
└── requirements.txt
```

---

## 3. Setup & Execution

### Prerequisites
- Python 3.11–3.13 (verified on Python 3.13)

### Installation
```bash
cd phishguard-ai
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
```

### Dataset Retrieval (Official UCI ID 967)
```bash
python -m phishguard.data_loader
```
This downloads `PhiUSIIL_Phishing_URL_Dataset.csv` (235,795 records, 56 columns) into `data/raw/` without modifying any raw records.

### Reproduce Full Training, Evaluation, and Advanced Modules
```bash
python scripts/run_all.py
```

### Launch the 8-Page Streamlit Application
```bash
streamlit run app/streamlit_app.py
```

### Launch the Custom HTML/Tailwind Frontend + Starlette API (Optional Alternative UI)
```bash
python -m phishguard.api
# Opens http://127.0.0.1:8000 serving frontend/index.html backed by real models & metrics
```

### Run Automated Tests
```bash
pytest -v
```

### Package Clean Submission Archive
```bash
python scripts/package_submission.py
# Produces dist/phishguard_ai_aic354_submission.zip (excludes .venv, caches, raw CSV, secrets)
```

---

## 4. Key Experimental Results (Untouched Held-Out Test Set, $N = 47,159$)

### Pipeline A — Live URL-Only Scanner (19 Deterministic Features)
| Algorithm | Train Samples | Accuracy | Precision (Phish) | Recall (Phish) | F1 (Phish) | ROC-AUC | PR-AUC (Phish) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | 161,688 | **0.9976** | 0.9992 | 0.9952 | **0.9972** | **0.9986** | **0.9989** |
| Gradient Boosting (HistGB) | 161,688 | 0.9976 | 0.9991 | 0.9952 | 0.9971 | 0.9985 | 0.9989 |
| Random Forest | 161,688 | 0.9974 | 0.9989 | 0.9951 | 0.9970 | 0.9985 | 0.9989 |
| Support Vector Machine (RBF) | 25,000* | 0.9971 | 0.9998 | 0.9936 | 0.9966 | 0.9976 | 0.9983 |
| Logistic Regression | 161,688 | 0.9964 | 0.9997 | 0.9919 | 0.9958 | 0.9985 | 0.9988 |
| Decision Tree | 161,688 | 0.9962 | 0.9977 | 0.9934 | 0.9955 | 0.9981 | 0.9979 |

*\*SVM trained on a documented, reproducible 25,000-row stratified subsample (`RANDOM_STATE=42`) and evaluated on the identical 47,159-row test set.*

### Pipeline B — Offline Full-Feature Benchmark (49 Eligible Features)
XGBoost led offline benchmarking (`Accuracy = 0.9999`, `F1(Phishing) = 0.9999`, `ROC-AUC = 1.0000`, `PR-AUC(Phishing) = 1.0000`), followed by Random Forest (`0.9999`), HistGB (`0.9998`), Logistic Regression (`0.9994`), RBF-SVM (`0.9991`), and Decision Tree (`0.9984`).

### Advanced Reliability & Explainability Highlights (`XGBoost`, URL-Only)
- **SHAP (`TreeExplainer`, 500-row background, 2,000 test eval):** Spearman $\rho = 0.7399$ ($p = 2.93 \times 10^{-4}$) vs. ROC-AUC permutation importance; nearest-neighbor SHAP cosine similarity $= 0.9791$. Top drivers: `IsHTTPS`, `NoOfOtherSpecialCharsInURL`, `LetterRatioInURL`, `DomainLength`, `NoOfDegitsInURL`.
- **Split-Conformal Prediction ($\alpha = 0.05$, $n_{\text{cal}} = 26,948$, $n_{\text{test}} = 47,159$):** Empirical coverage $= 95.07\%$ (target $95.00\%$); Mondrian class-conditional conformal balances coverage across classes (`95.32%` Phishing, `94.87%` Legitimate).
- **Isotonic Calibration:** Expected Calibration Error (ECE) reduced from `0.000622` (raw) to `0.000178` (calibrated).
- **Isolation Forest (`contamination=0.05`):** Flags `11.98%` of phishing URLs vs. `0.03%` of legitimate URLs (`9` anomalous legitimate test cases demonstrating structural rarity $\ne$ phishing).

---

## 5. Limitations
- **Dataset Homepage Distribution Bias:** Legitimate URLs in UCI PhiUSIIL are predominantly root homepages (`https://www.<domain>.<tld>`), whereas phishing URLs frequently include deeper paths/queries. Deep legitimate application URLs may score higher lexical risk without webpage context.
- **No Live Page Fetching:** By design, live scanning evaluates URL syntax only and does not inspect HTML DOM, TLS certificates, or redirects.
- **Exchangeability Assumption:** Conformal prediction coverage guarantees require exchangeability with the calibration set and degrade under adversarial evasion or domain shift.

---

### AI Assistance Acknowledgement
- **Dataset Attribution:** Prasad, A., & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)* [Dataset]. UCI Machine Learning Repository (ID 967). https://doi.org/10.24432/C55D02. Licensed under CC BY 4.0.
- **AI Assistance Acknowledgement:** AI assistance was utilized during development to accelerate modular Python scaffolding, plotting utilities, documentation drafting, and Streamlit UI layout. All experimental logic, leakage audits, model training runs, conformal evaluations, SHAP analyses, and unit tests were executed and verified directly on the official dataset.

---

## 7. Hybrid URL + Static HTML Upgrade (Pipeline C) & External Evaluation

In addition to preserving **Pipeline A (19 URL-only features)** and **Pipeline B (49 offline benchmark features)** completely intact, PhishGuard AI now supports an opt-in **Hybrid Scan** mode (`models/hybrid/`, 46 features = 19 URL-only + 27 static HTML/redirect features):

- **Why `models/full_feature/` Is Not Reused Live:** The 49-feature offline models depend on `TLDLegitimateProb` and `URLCharProb` (derived from the authors' private reference corpus not included in the UCI CSV) and `Robots` (requiring a separate `/robots.txt` fetch). Missing features are never fabricated with zeros; instead, dedicated 46-feature Hybrid models were trained and calibrated separately under `models/hybrid/` on the exact same `train_idx`, `cal_idx`, and `test_idx` splits (`RANDOM_STATE=42`).
- **SSRF-Hardened Fetching (`src/phishguard/safe_fetcher.py`):** Allows strictly `http://` and `https://`; rejects credentials, `localhost`, `*.local`/`*.internal`, and private/loopback/link-local/multicast/reserved IPs; resolves DNS and validates all IPs before TCP connect; connects directly to the validated IP with TLS `CERT_REQUIRED` + SNI to defeat DNS rebinding; manually re-validates up to 3 redirects; rejects non-HTML `Content-Type`s and payloads > 1.5 MB; sends zero cookies and executes zero JavaScript.
- **Static HTML Extraction (`src/phishguard/webpage_features.py`):** Parses static HTML via Python's `html.parser.HTMLParser`. If retrieval fails or is blocked, Hybrid prediction is reported as unavailable without fabricating features, and failed fetches are never treated as evidence of phishing.
- **Hybrid Evaluation (`reports/metrics/metrics_hybrid.csv`):** All 6 algorithms achieved `0.9991–0.99996` held-out test accuracy (`Gradient Boosting (HistGB)` selected champion: `Accuracy = 0.999894`, `ROC-AUC = 0.999999`, `Brier = 0.000069`; `Hybrid Conformal alpha=0.05` empirical coverage = `94.96%`, `ECE = 0.000064`; `Hybrid SHAP` Spearman $\rho = 0.5306$).
- **Independent External Evaluation (`src/phishguard/external_eval.py` & `data/external/`):** Provides a separate out-of-distribution evaluation pipeline that deduplicates against UCI PhiUSIIL and slices metrics by `root_domain`, `shallow_path`, `deep_path`, `query_heavy`, `long_url`, and website categories. No fabricated external dataset is bundled; supply verified CSVs following `data/external/external_template.csv`.

---

## 8. BrandShield — Brand Impersonation & Lookalike Domain Detection

**BrandShield** ([src/phishguard/brandshield.py](file:///c:/Users/User/Desktop/sehatstock/phishguard-ai/src/phishguard/brandshield.py)) is an independent, offline, rule-based security intelligence layer integrated alongside both **URL-only** and **Hybrid** scanning modes without modifying any trained ML models, feature schemas (`19`, `46`, or `49`), probabilities, or conformal outputs.

### Detection Techniques Implemented
1. **Public Suffix List-Aware Registrable Domain Extraction:** Isolates `registrable_domain`, second-level domain (`sld`), and `subdomain` across standard TLDs, multi-part ccSLDs (`.co.uk`, `.com.pk`, `.com.au`), and shared hosting suffixes (`.firebaseapp.com`, `.github.io`).
2. **Official Brand False-Positive Guard:** Verifies clean ASCII matches against configured `official_domains` first so legitimate brand domains and subdomains (`https://developer.paypal.com/docs/api`, `https://accounts.google.com/signin`) are never flagged as impersonation.
3. **Typosquatting (Levenshtein Edit Distance):** Computes normalized Levenshtein similarity ($1 - d(a,b)/\max(|a|,|b|)$) between domain tokens and brand tokens.
4. **Character Substitution (Leetspeak):** Detects substitutions like `0 -> o`, `1 -> l`, `3 -> e`, `4 -> a`, `5 -> s`, `7 -> t`, `rn -> m`, `vv -> w` (e.g., `paypa1`, `g00gle`, `rnicrosoft`).
5. **Unicode Homoglyph & Confusable Detection:** Maps Cyrillic/Greek/Latin-extended lookalikes (e.g., Cyrillic `а` in `pаypal.com`) to an ASCII skeleton.
6. **Punycode / IDN Decoding:** Decodes `xn--` internationalized labels via `idna` before homoglyph/brand evaluation.
7. **Subdomain & Path Brand Analysis + Sensitive Keywords:** Flags brands placed inside third-party subdomains (`paypal-login.attacker.com`) and brand + authentication/urgency keyword combinations (`login`, `verify`, `secure`, `account`), while treating path-only brand mentions cautiously (never equating a path mention alone with maliciousness).

### Example Inputs & Outputs
- `https://www.paypal.com` -> `PayPal (Official)`, Risk: `Low`, Techniques: `[]`.
- `https://www.paypa1.com/login` -> `PayPal`, Risk: `High`, Techniques: `Character Substitution (Leetspeak)`, `Brand + Authentication Keyword Combination`.
- `https://paypal-login.attacker-domain.com/verify` -> `PayPal`, Registrable Domain: `attacker-domain.com`, Risk: `High`, Techniques: `Subdomain Brand Impersonation`, `Brand + Authentication Keyword Combination`.
- `https://xn--pypal-4ve.com/login` -> `PayPal`, Risk: `High`, Techniques: `Punycode / IDN Domain`, `Homoglyph / Unicode Confusable`.
- `https://technews.example.org/articles/paypal-earnings` -> `PayPal`, Risk: `Low` (incidental path mention).

### Configuring & Adding Brands (`config/brands.json`)
Add or update brand entries in `config/brands.json` without editing Python detection code:
```json
{
  "canonical_name": "ExampleBrand",
  "brand_tokens": ["examplebrand"],
  "official_domains": ["examplebrand.com", "examplebrand.org"]
}
```

### Limitations & False-Positive Considerations
- Rule-based indicators highlight lookalike patterns and **do not independently prove malicious intent**.
- Conversely, `"No known brand impersonation indicators detected"` **is not proof that a URL is safe** (unknown brands, non-impersonation malware links, and zero-day domains are outside BrandShield's registry).
- Legitimate third-party articles/resellers mentioning a brand in a URL path or hyphenated community domain may trigger informational `Low` or `Medium` notices.

---

## 9. Auxiliary Security Telemetry, Batch Triage & Audit Exports

To streamline interactive analyst triage without altering any ML feature schema (`19`, `46`, or `49`):

- **URL Lexical Forensics (`src/phishguard/url_forensics.py`):** Computes Shannon entropy of the hostname and path+query, path depth, query parameter count, URL-shortener membership, `@` userinfo masking, non-standard explicit ports, and executable extensions (`.exe`, `.apk`, `.ps1`, etc.), surfaced in both Streamlit (`URL Scanner`) and the HTML/JS REST API (`/api/scan`, `/api/scan_hybrid`).
- **Offline Multi-URL Batch Triage (`src/phishguard/batch_scanner.py`):** Evaluates up to 50 URLs offline at once across URL-only ML scoring, split-conformal prediction sets, Isolation Forest outlier status, BrandShield risk, and Shannon entropy (`Threat Intelligence` Streamlit view, CSV upload/export, and `POST /api/scan_batch`).
- **Sanitized Audit Report Exports (`src/phishguard/audit_export.py`):** Generates downloadable Markdown (`.md`) and JSON (`.json`) inspection reports from genuine scan + BrandShield + forensics results.
- **Pipeline C & Health/Registry Endpoints (`src/phishguard/api.py`, `app/views/model_laboratory.py`):** Exposes `GET /api/health` and `GET /api/brands`, adds Pipeline C (`metrics_hybrid.csv`) alongside Pipelines A & B in Model Laboratory, and provides an interactive External Out-of-Distribution CSV Evaluator.
