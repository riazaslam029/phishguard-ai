# PhishGuard AI — Live Demo & Presentation Guide (AIC354)

**Course:** AIC354 — Machine Learning Fundamentals  
**Instructor:** Fraz Aslam  
**Maximum Marks:** 50  

---

## 1. Localhost URLs (Both Interfaces Ready)
1. **Primary Mandatory Streamlit Dashboard (8 Pages):** `http://localhost:8501`
   ```powershell
   cd c:\Users\User\Desktop\sehatstock\phishguard-ai
   .\.venv\Scripts\streamlit.exe run app\streamlit_app.py
   ```
2. **Custom Dark-Navy Tailwind + Chart.js Frontend (Starlette API):** `http://127.0.0.1:8000`
   ```powershell
   cd c:\Users\User\Desktop\sehatstock\phishguard-ai
   .\.venv\Scripts\python.exe -m phishguard.api
   ```

---

## 2. 6-Minute Presentation Script in Front of Sir Fraz Aslam

### Minute 0:00 – 1:00 | Problem & Critical Two-Pipeline Architecture (`1. Security Overview`)
- **What to show:** Point to the 4/5 KPI cards (`235,795` UCI PhiUSIIL records, `0.9986` ROC-AUC for URL-Only XGBoost, `95.07%` Conformal Coverage at $\alpha=0.05$, and Isolation Forest outlier rates).
- **What to say:**
  > "Sir, most phishing projects train on all 56 UCI columns and pretend you can predict a pasted URL in production. That fails for two reasons: webpage HTML features don't exist without dangerously fetching the suspicious page, and `URLSimilarityIndex` in this dataset has target leakage. So I engineered **two strictly separated pipelines**: **Pipeline A** uses only 19 deterministic features parsed safely from the URL string without any network request, and **Pipeline B** benchmarks 49 eligible URL + webpage features strictly offline."

### Minute 1:00 – 2:15 | Live Safe URL Demo (`2. URL Scanner`)
- **What to click:**
  1. Click **`Legit Root (Southbank)`** (`https://www.southbankmosaics.com`) -> show **Legitimate**, Risk Score `~0.26 / 100`, Conformal Set `{Legitimate}`, Anomaly `Normal`.
  2. Click **`Suspicious IP + Login`** (`http://43.134.167.94/servicelogin?...`) -> show **Phishing**, Risk Score `100.0 / 100`, Conformal Set `{Phishing}`, Anomaly `Outlier`, and SHAP drivers (`IsHTTPS=0`, `IsDomainIP=1`, `NoOfOtherSpecialCharsInURL`).
  3. Switch the **Trained URL-Only Model** dropdown (e.g., `XGBoost` -> `Logistic Regression` -> `Random Forest`) and move the **Conformal alpha** slider (`0.05` -> `0.15`) to prove every control executes live model inference.
  4. Type `javascript:alert(1)` -> show the defensive validation error blocking unsafe schemes.
  5. *(Optional Bonus)* In Streamlit, click **`Deep Academic Path`** (`https://www.ox.ac.uk/admissions/...`) and point out the **Distribution Shift Advisory**: in UCI PhiUSIIL, `0.00%` of legitimate records contain a `/` path vs. `59.86%` of phishing records, demonstrating honest awareness of dataset sampling bias.

### Minute 2:15 – 3:15 | Data Quality & Leakage Audit (`6. Dataset Explorer`)
- **What to show:** Open **Leakage & Quality Audit** and **10 EDA Visualizations**.
- **What to say:**
  > "When auditing the 235,795 records, I found zero missing values and 425 duplicate URLs—so I used `StratifiedGroupKFold` grouped by normalized URL to guarantee zero duplicate URLs cross train, calibration, and test. I also found two subtle leaks: `URLSimilarityIndex` is literally `100.0` for all 134,850 legitimate rows (`std = 0`), and `URLLength - len(URL) == 0` occurs in 48,644 phishing rows and 0 legitimate rows. Removing `URLSimilarityIndex` and re-extracting the 19 URL features cleanly from `df['URL']` eliminated train-serving skew."

### Minute 3:15 – 4:15 | Six-Algorithm Comparison (`3. Model Laboratory`)
- **What to show:** Toggle between **Pipeline A (URL-Only)** and **Pipeline B (Full-Feature Offline Benchmark)**; show the ROC curves & 2×3 confusion matrices on the identical 47,159-row untouched held-out test set.
- **What to say:**
  > "All six required models—Logistic Regression, Decision Tree, Random Forest, RBF-SVM on a documented 25,000-row stratified sample, HistGB Gradient Boosting, and XGBoost—were tuned via 3-fold Stratified CV strictly inside the 161,688-row training split. XGBoost leads Pipeline A with `99.76%` accuracy, `0.9972` Phishing F1, and `0.9986` ROC-AUC."

### Minute 4:15 – 5:15 | SHAP & Split-Conformal Reliability (`4. Explainable AI` & `5. Reliability Center`)
- **What to show:**
  - In **Explainable AI**, highlight `Spearman = 0.7399` vs. permutation importance and `0.9791` nearest-neighbor cosine consistency.
  - In **Reliability Center**, adjust the $\alpha$ slider (`0.01` to `0.25`) and toggle **Mondrian Class-Conditional** (`Phishing 95.32%`, `Legitimate 94.87%` at $\alpha = 0.05$).
- **What to say:**
  > "A model probability is not a statistical guarantee. Using a disjoint 26,948-row calibration split, Split-Conformal Prediction achieves `95.07%` empirical coverage at $\alpha=0.05$, and Mondrian conformal equalizes coverage across both classes. I also explain the exchangeability assumption and use Isotonic Regression (`ECE = 0.000178`) for the 0–100 risk score."

### Minute 5:15 – 6:00 | Isolation Forest & Wrap-Up (`7. Threat Intelligence` & `8. Research & Methodology`)
- **What to say:**
  > "Finally, Isolation Forest flags `11.98%` of phishing URLs and `0.03%` (9 rows) of legitimate URLs as structural outliers, showing that structural anomaly does not automatically mean phishing. All 24 pytest unit/integration tests pass and the full workflow is reproducible via `scripts/run_all.py` and the executed Jupyter notebook."
