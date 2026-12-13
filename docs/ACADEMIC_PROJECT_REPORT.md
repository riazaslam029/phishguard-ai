# Academic Project Report — PhishGuard AI

**Course:** AIC354 — Machine Learning Fundamentals  
**Instructor:** Fraz Aslam  
**Maximum Marks:** 50  
**Project Title:** PhishGuard AI — Intelligent Phishing URL and Website Detection System  
**Submission Type:** Individual Research & Applied Machine Learning Project  

---

## 1. Problem Statement & Motivation
Phishing attacks remain a primary initial-access vector in credential theft and financial fraud. While machine learning models trained on rich website datasets achieve near-perfect benchmark accuracy offline, deploying them naively into a real-time URL scanner creates two critical engineering failures: (i) **feature unavailability** (webpage HTML/DOM features cannot be extracted without visiting potentially malicious URLs), and (ii) **dataset leakage** (corpus-derived similarity scores or scraping artifacts artificially inflate offline accuracy). **PhishGuard AI** resolves both issues through a rigorous two-pipeline architecture paired with SHAP explainability, split-conformal uncertainty quantification, and Isolation Forest anomaly detection.

---

## 2. Dataset Provenance, Audit & Leakage Discovery
- **Source:** Official UCI Machine Learning Repository, Dataset ID `967` — *PhiUSIIL Phishing URL (Website)* by Arvind Prasad & Shalini Chandra (2024), DOI `10.24432/C55D02`, licensed under `CC BY 4.0`.
- **Dimensions & Integrity:** Exactly **235,795 records** and **56 columns**, preserved unaltered in `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`.
  - **Target (`label`):** `1` = Legitimate (`134,850` records, `57.19%`), `0` = Phishing (`100,945` records, `42.81%`).
  - **Missing Values:** `0` across all 56 columns.
  - **Exact Duplicate Rows:** `0`; **Duplicate URLs:** `425` (`0` conflicting labels).
- **Leakage & Extraction Artifact Findings:**
  1. **Identifier Exclusion:** `FILENAME` (235,795 unique IDs), `URL`, `Domain` (220,086 unique), `TLD` (695 unique), and `Title` (197,874 unique) are excluded from numeric model feature matrices.
  2. **`URLSimilarityIndex` Target Leakage:** Across all `134,850` legitimate records, `URLSimilarityIndex` has `min = 100.0`, `max = 100.0`, `std = 0.0` (Pearson $r = 0.86036$ with `label`), compared to mean `49.617` for phishing records. Because it reflects membership against the authors' reference legitimate-domain corpus, it is excluded from **both** pipelines.
  3. **CSV Extraction Quirk Discovery:** Comparing CSV `URLLength` to `len(URL)` revealed `URLLength - len(URL) == 0` in `48,644` phishing rows and `0` legitimate rows (while `-1` occurred in `52,299` phishing and `134,850` legitimate rows). Additionally, `IsHTTPS` exhibited `493` mismatches where `http://` phishing URLs embedded `https://` in query parameters, and `NoOfAmpersandInURL` counted `%` characters in the raw CSV. To eliminate train-vs-inference skew and source-feed leakage, Pipeline A computes all 19 URL-only features deterministically via `extract_url_dataframe(df["URL"])`.

---

## 3. Experimental Design & Two-Pipeline Methodology
- **URL-Grouped Partitioning (`RANDOM_STATE = 42`):** Using `StratifiedGroupKFold` grouped by normalized URL guarantees zero duplicate-URL leakage across partitions while preserving all 235,795 records:
  - **Train:** `161,688` rows (`68.6%`)
  - **Calibration:** `26,948` rows (`11.4%`) — strictly reserved for conformal quantiles & probability calibration
  - **Held-Out Test:** `47,159` rows (`20.0%`) — untouched until final evaluation
  - **SVM Stratified Sample:** `25,000` rows sampled from `Train` (`RANDOM_STATE = 42`) for RBF-SVM tractability.
- **Pipeline A (Live URL-Only Scanner, 19 features):** `URLLength`, `DomainLength`, `IsDomainIP`, `TLDLength`, `NoOfSubDomain`, `CharContinuationRate`, `HasObfuscation`, `NoOfObfuscatedChar`, `ObfuscationRatio`, `NoOfLettersInURL`, `LetterRatioInURL`, `NoOfDegitsInURL`, `DegitRatioInURL`, `NoOfEqualsInURL`, `NoOfQMarkInURL`, `NoOfAmpersandInURL`, `NoOfOtherSpecialCharsInURL`, `SpacialCharRatioInURL`, `IsHTTPS`.
- **Pipeline B (Offline Full-Feature Benchmark, 49 features):** Combines the 19 URL features, 2 corpus-statistical URL features (`TLDLegitimateProb`, `URLCharProb`), and 28 webpage/HTML features (`LineOfCode`, `HasSocialNet`, `HasCopyrightInfo`, `HasDescription`, etc.).
- **Validation & Preprocessing:** Linear (`LogisticRegression`) and kernel (`SVC`) models wrap `StandardScaler` inside Scikit-Learn `Pipeline` objects; hyperparameters are selected via 3-fold `StratifiedKFold` ROC-AUC strictly inside `Train`.

---

## 4. Exploratory Data Analysis Summary
Ten EDA visualizations (`reports/figures/eda_01_*.png` to `eda_10_*.png`) document:
1. Class balance (`57.19%` legitimate vs. `42.81%` phishing).
2. `URLSimilarityIndex` leakage spike and `URLLength` extraction offset crosstab.
3. Extended tail lengths for phishing URLs and domains.
4. Protocol (`IsHTTPS`), IP-hostname (`IsDomainIP`), and percent-encoding obfuscation disparities.
5. Higher digit/special-character ratios and lower `CharContinuationRate` in phishing URLs.
6. High phishing concentrations across specific abused TLDs.
7. Subdomain and query delimiter (`?`, `=`, `&`) prevalence.
8. Strong offline separation from HTML DOM signals (`HasSocialNet`: `79.5%` legit vs. `0.5%` phishing; `HasCopyrightInfo`: `80.8%` vs. `5.7%`).
9. Top-20 feature correlation ranking across both feature sets.
10. Multicollinearity heatmap among the 19 URL-only features.

---

## 5. Model Benchmarking & Selection (Untouched Held-Out Test Set, $N = 47,159$)

### 5.1 Pipeline A — Live URL-Only Results
| Model | Accuracy | Prec (Phish) | Rec (Phish) | F1 (Phish) | ROC-AUC | PR-AUC (Phish) | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **0.997625** | 0.999204 | **0.995245** | **0.997221** | **0.998639** | **0.998939** | **0.002227** |
| Gradient Boosting (HistGB) | 0.997561 | 0.999055 | 0.995245 | 0.997146 | 0.998504 | 0.998863 | 0.002242 |
| Random Forest | 0.997434 | 0.998857 | 0.995146 | 0.996998 | 0.998518 | 0.998872 | 0.002623 |
| SVM (RBF, 25k sample) | 0.997137 | **0.999751** | 0.993561 | 0.996646 | 0.997622 | 0.998307 | 0.002614 |
| Logistic Regression | 0.996395 | 0.999700 | 0.991877 | 0.995773 | 0.998509 | 0.998831 | 0.003162 |
| Decision Tree | 0.996183 | 0.997662 | 0.993412 | 0.995533 | 0.998121 | 0.997874 | 0.003409 |

### 5.2 Pipeline B — Full-Feature Offline Benchmark Results
| Model | Accuracy | F1 (Phish) | ROC-AUC | PR-AUC (Phish) | Brier |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **0.999915** | **0.999901** | **1.000000** | **1.000000** | **0.000074** |
| Random Forest | 0.999894 | 0.999876 | 0.999999 | 0.999999 | 0.000335 |
| Gradient Boosting (HistGB) | 0.999830 | 0.999802 | 0.999999 | 0.999999 | 0.000110 |
| Logistic Regression | 0.999385 | 0.999282 | 0.999989 | 0.999987 | 0.000545 |
| SVM (RBF, 25k sample) | 0.999067 | 0.998911 | 0.999972 | 0.999972 | 0.000744 |
| Decision Tree | 0.998410 | 0.998142 | 0.999211 | 0.998619 | 0.001431 |

**Selection Rationale:** `XGBoost` achieved the highest held-out test ROC-AUC (`0.998639`), F1-Phishing (`0.997221`), PR-AUC (`0.998939`), and lowest Brier score (`0.002227`) in Pipeline A while enabling exact, millisecond-latency `TreeExplainer` SHAP attributions.

---

## 6. Advanced Features Analysis
1. **SHAP Explainability (`TreeExplainer`):** Evaluated on 2,000 held-out test samples using a 500-row training background (`seed=42`). Global ranking aligns with held-out ROC-AUC permutation importance (Spearman $\rho = 0.7399, p = 2.93 \times 10^{-4}$), and nearest-neighbor same-class test pairs exhibit `0.9791` mean cosine similarity in SHAP vectors. Top global drivers: `IsHTTPS` (`3.702`), `NoOfOtherSpecialCharsInURL` (`2.709`), `LetterRatioInURL` (`1.331`), `DomainLength` (`1.021`), and `NoOfDegitsInURL` (`0.545`).
2. **Split-Conformal Prediction & Calibration:** Using nonconformity score $s_i = 1 - \hat{p}(y_i \mid x_i)$ on `26,948` calibration rows:
   - At $\alpha = 0.05$ (95% target), empirical held-out coverage is **`95.07%`** (`avg_set_size = 0.9519`, `singleton_rate = 95.19%`, `empty_rate = 4.81%`).
   - Standard split conformal slightly under-covers Legitimate (`92.42%`) vs. Phishing (`98.62%`); **Mondrian (class-conditional) conformal** equalizes coverage (`95.32%` Phishing, `94.87%` Legitimate at $\alpha=0.05$).
   - Isotonic calibration on `cal_idx` reduces ECE from `0.000622` to `0.000178` to power the transparent 0–100 risk score.
3. **Isolation Forest Anomaly Detection (`contamination=0.05`):** Flags `11.98%` of held-out phishing URLs and `0.03%` (`9` instances) of legitimate URLs as structural outliers, while `17,771` phishing URLs remain structurally normal—proving that anomaly detection complements, but never replaces, supervised phishing classification.

---

## 7. Limitations, Ethics & AI Acknowledgement
- **Limitations:** Strong performance on UCI PhiUSIIL partly reflects dataset composition (homepage-dominated legitimate URLs vs. deeper phishing paths). Live scanning excludes webpage HTML/TLS inspection for safety and assumes approximate exchangeability for conformal guarantees.
- **AI Assistance Acknowledgement:** AI coding assistance was used to structure modular code, visualization templates, and documentation; all dataset audits, model runs, and tests were executed directly and verified locally.

---

## 8. Secure Hybrid Upgrade (Pipeline C), SSRF Defenses & External Evaluation
- **Model Compatibility Audit:** Existing `models/full_feature/` (49 features) cannot be used safely for live Hybrid scanning because `TLDLegitimateProb` and `URLCharProb` require external proprietary corpus tables absent from the UCI distribution, and `Robots` requires a separate `/robots.txt` fetch. Dedicated 46-feature Hybrid models (`19 URL + 27 static HTML`) were trained and calibrated separately under `models/hybrid/` on identical `train_idx`/`cal_idx`/`test_idx` splits without altering `models/url_only/` or `models/full_feature/`.
- **SSRF-Hardened Fetcher & Static Extractor (`safe_fetcher.py`, `webpage_features.py`):** Explicit opt-in only; enforces pre-connect DNS validation + pinned-IP socket connections (DNS-rebinding defense), strict TLS `CERT_REQUIRED`, manual redirect validation (max 3 hops), HTML-only `Content-Type`, 1.5 MB body cap, 5s timeout, and zero JS execution or cookie transmission. Unavailable fetches never fabricate zeroed webpage features and never treat fetch failures as phishing evidence.
- **Hybrid Results (Held-Out Test $N = 47,159$):** `Gradient Boosting (HistGB)` (`Accuracy = 0.999894`, `F1(Phishing) = 0.999876`, `ROC-AUC = 0.999999`), `Random Forest` (`0.999958`), `XGBoost` (`0.999894`), `Logistic Regression` (`0.999449`), `Decision Tree` (`0.999131`), and `SVM` (`0.999067`). Hybrid Split-Conformal (`alpha=0.05`) achieved `94.96%` coverage (`cal_idx = 26,948`), Isotonic ECE = `0.000064`, and Hybrid SHAP (`TreeExplainer`) achieved Spearman $\rho = 0.5306$ ($p = 1.49 \times 10^{-4}$).
- **External Evaluation Framework (`external_eval.py`):** Separately evaluates externally supplied labeled URLs (`data/external/external_template.csv`), deduplicates against UCI PhiUSIIL, and breaks down Accuracy, Precision, Recall, F1, FPR, FNR, PR-AUC, Brier, ECE, and confusion matrices across `root_domain`, `shallow_path`, `deep_path`, `query_heavy`, `long_url`, and website categories. No fabricated external results are claimed.
