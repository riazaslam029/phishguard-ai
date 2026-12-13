# Viva Preparation Notes — PhishGuard AI (AIC354)

**Course:** AIC354 — Machine Learning Fundamentals | **Instructor:** Fraz Aslam | **Marks:** 50  

---

## 1. Project Architecture & Core Design Decisions

### Why did you build TWO separate pipelines (Pipeline A vs. Pipeline B)?
- The UCI PhiUSIIL dataset has 56 columns combining **URL lexical features** and **webpage HTML/DOM features** (like `LineOfCode`, `HasSocialNet`, `HasCopyrightInfo`).
- If a live URL scanner expects all 49 features and fills missing webpage features with zeros/medians when a user pastes a URL, it creates **severe train-serving skew** and false predictions (because `0` webpage features looks like a broken phishing page!).
- Fetching suspicious URLs in real time is also a **security risk** (SSRF, malware downloads, automatic redirects, tracking pixels).
- Therefore:
  - **Pipeline A (`url_only`)** uses **19 purely deterministic features** parsed offline from the raw URL string, with identical extraction code in training and live inference.
  - **Pipeline B (`full_feature`)** uses **49 eligible features** strictly as an **offline research benchmark** to quantify how much extra signal HTML/DOM attributes add.

### What data leakage and dataset quirks did you discover?
1. **`FILENAME`:** Unique per row (`235,795` unique values) — pure row identifier; dropped.
2. **`URL`, `Domain`, `TLD`, `Title`:** High-cardinality raw strings — excluded from numeric model matrices to avoid memorization.
3. **`URLSimilarityIndex`:** Equals **`100.0` for 100% of all 134,850 legitimate rows** (`min=100, max=100, std=0.0`, Pearson $r = 0.86036$). It was computed against the authors' reference corpus of legitimate domains, which leaks target membership and cannot be computed for arbitrary unseen URLs. Excluded from both pipelines!
4. **CSV `URLLength` offset & `IsHTTPS` / `NoOfAmpersandInURL` quirks:**
   - `URLLength - len(URL) == 0` occurred in `48,644` phishing rows and **`0` legitimate rows** (feed-collection offset!).
   - CSV `IsHTTPS` used `'https' in url`, mislabeling `493` `http://` phishing URLs that had `https://` in query parameters.
   - CSV `NoOfAmpersandInURL` counted `%` instead of `&`.
   - **Solution:** Pipeline A re-extracts the 19 URL features cleanly from `df["URL"]`, guaranteeing zero source-feed leakage and 100% train/inference consistency.

### How did you split the dataset without leakage?
- The dataset has `425` duplicate URLs (`850` rows, zero conflicting labels).
- We used `StratifiedGroupKFold` grouped by normalized URL (`RANDOM_STATE=42`) to create three strictly disjoint partitions:
  - **Train:** `161,688` (`68.6%`) — used for 3-fold CV hyperparameter tuning & fitting.
  - **Calibration:** `26,948` (`11.4%`) — used ONLY for split-conformal quantiles and isotonic probability calibration.
  - **Untouched Held-Out Test:** `47,159` (`20.0%`) — evaluated once after all tuning/calibration was frozen.

---

## 2. All Six Algorithms Explained Concisely

1. **Logistic Regression (`StandardScaler` + L2-regularized `LogisticRegression`, best `C=5.0`)**:
   - Linear log-odds model $\sigma(w^\top x + b)$. Needs `StandardScaler` so large-scale features (`URLLength`) do not dominate ratios (`SpacialCharRatioInURL`). Fast baseline (`3.46s`), surprisingly strong (`99.64%` Acc, `0.9985` ROC-AUC) because lexical counts/ratios separate PhiUSIIL classes nearly linearly.
2. **Decision Tree (`DecisionTreeClassifier`, best `max_depth=10, min_samples_leaf=10`)**:
   - Axis-aligned recursive Gini splits; interpretable rules, invariant to monotonic feature scaling, pruned via `max_depth` and `min_samples_leaf` to prevent overfitting (`99.62%` Acc, `0.9981` ROC-AUC).
3. **Random Forest (`RandomForestClassifier`, 150 trees, best `max_depth=16, min_samples_leaf=3`)**:
   - Bagging ensemble of decorrelated trees (bootstrap samples + random feature subsets per split), reducing variance substantially (`99.74%` Acc, `0.9985` ROC-AUC).
4. **Support Vector Machine (`StandardScaler` + RBF-kernel `SVC`, `C=1.0`, 25k stratified sample)**:
   - Finds maximum-margin hyperplane in infinite-dimensional RBF kernel space $K(x, x') = \exp(-\gamma \|x - x'\|^2)$. Because exact kernel SVM scales $O(n^2)$–$O(n^3)$, we documented a reproducible `25,000`-row stratified subsample (`seed=42`) and evaluated on the full `47,159`-row test set (`99.71%` Acc, `0.9976` ROC-AUC).
5. **Gradient Boosting (`HistGradientBoostingClassifier`, best `max_iter=250, max_depth=10, lr=0.08`)**:
   - Histogram-based sequential additive trees fitting negative gradients of log-loss, fast on `161k` rows (`11.24s`), achieving `99.76%` Acc and `0.9985` ROC-AUC.
6. **XGBoost (`XGBClassifier`, `tree_method="hist"`, best `n_estimators=150, max_depth=6, lr=0.1`)**:
   - Regularized second-order gradient boosted trees (using both gradient and Hessian with L1/L2 leaf regularization). Best overall URL-only model: **`99.76%` Acc, `0.9972` F1-Phishing, `0.9986` ROC-AUC, `0.9989` PR-AUC, `0.002227` Brier**.

---

## 3. Advanced Feature 1 — SHAP Explainable AI

- **What is SHAP?** Shapley Additive exPlanations decomposes a prediction into additive feature contributions $\phi_j$ satisfying local accuracy, missingness, and consistency:
  $$f(x) = \phi_0 + \sum_{j=1}^{M} \phi_j(x)$$
- **Explainers Used:** `TreeExplainer` for tree models (`XGBoost`, `HistGB`, `Random Forest`, `Decision Tree`), `LinearExplainer` for `Logistic Regression`, and `KernelExplainer` fallback for `SVM`.
- **Sign Convention in PhishGuard AI:** Positive SHAP (`+`) pushes prediction **toward Phishing Risk (Class 0)**; negative SHAP (`-`) pushes **toward Legitimate (Class 1)**.
- **How did we evaluate explanation quality (not just plot pretty charts)?**
  1. **Faithfulness vs. Permutation Importance:** Spearman rank correlation between global mean $|\text{SHAP}|$ and held-out ROC-AUC permutation importance $= 0.7399$ ($p = 2.93 \times 10^{-4}$).
  2. **Local Consistency:** Cosine similarity of SHAP vectors across nearest-neighbor same-class test URLs $= 0.9791$ (std $0.1138$).

---

## 4. Advanced Feature 2 — Split-Conformal Prediction & Calibration

- **Why isn't `predict_proba` enough?** Neural/tree probabilities are heuristic scores, not finite-sample error guarantees.
- **How Split-Conformal Classification Works:**
  1. Keep `Calibration` (`26,948` rows) strictly disjoint from `Train` and `Test`.
  2. Compute nonconformity score on true class $y_i$: $s_i = 1 - \hat{p}(y_i \mid x_i)$.
  3. Compute finite-sample quantile $\hat{q}_\alpha = \text{Quantile}_{\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil / n_{\text{cal}}}(\{s_i\})$.
  4. For a new URL $x$, form the prediction set:
     $$C_\alpha(x) = \{ c \in \{0, 1\} : 1 - \hat{p}(c \mid x) \le \hat{q}_\alpha \}$$
- **Results on Untouched Test (`XGBoost`, $\alpha = 0.05$):**
  - **Empirical Coverage:** `95.07%` vs. target `95.00%` (`avg_set_size = 0.9519`).
  - **Why Mondrian (Class-Conditional) Conformal Matters:** Standard conformal gave `98.62%` coverage on Phishing vs. `92.42%` on Legitimate. Computing separate quantiles $(\hat{q}_{\alpha, 0}, \hat{q}_{\alpha, 1})$ per class balanced coverage to **`95.32%` (Phishing)** and **`94.87%` (Legitimate)**.
- **Limitation:** Guaranteed coverage holds **only under exchangeability** between calibration and test data; distribution shift (new phishing campaigns or deep legitimate app URLs) can reduce coverage.
- **0–100 Risk Score:** Powered by `IsotonicRegression` fitted on `cal_idx` predictions, reducing Expected Calibration Error (ECE) from `0.000622` to `0.000178`.

---

## 5. Isolation Forest & Rapid Viva Q&A

- **Why Isolation Forest?** Unsupervised random-partition tree ensemble measuring how easily a URL's 19-feature profile is isolated (`anomaly_score = -decision_function`).
- **Key Distinction (`Anomaly != Phishing`):** On held-out test (`contamination=0.05`), Isolation Forest flagged `11.98%` of phishing URLs and `0.03%` (`9` cases) of legitimate URLs. Conversely, `17,771` phishing URLs appeared structurally normal (`Normal & Phishing`), proving unsupervised outlier detection complements—but cannot replace—supervised classification.
- **Likely Viva Question — "Why is URL-only accuracy 99.76% so high?"**
  - Because in UCI PhiUSIIL, legitimate URLs are predominantly clean HTTPS root domains (`https://www.<brand>.<tld>`), whereas phishing URLs frequently contain HTTP, longer domains, digits, or path/query special characters. This dataset characteristic is explicitly documented as a real-world limitation in `Research & Methodology`!

---

## 6. Hybrid Detection, SSRF Protection & External Evaluation (Viva Extension)

### Why couldn't you reuse the saved 49-feature `full_feature` models for live Hybrid scanning?
- `models/full_feature/` requires `TLDLegitimateProb` and `URLCharProb` (computed from the dataset authors' private reference corpus, not included in the UCI CSV) and `Robots` (separate `/robots.txt` fetch), and it used the CSV's raw 19 URL columns (with the `-1` source-feed offset).
- Rather than fabricating `0`s for unavailable features, we built a dedicated **46-feature Hybrid pipeline (`models/hybrid/`)** combining the **19 clean deterministic URL features** with **27 static HTML/redirect features**, trained and calibrated strictly on the same `train_idx` / `cal_idx` / `test_idx` splits.

### How does your Hybrid fetcher prevent SSRF and DNS rebinding?
1. Explicit opt-in only (URL-only remains default).
2. Strictly `http://` / `https://`, no embedded credentials (`user:pass@`).
3. Rejects `localhost`, `*.local`, `*.internal`, and any non-global IP (loopback, private RFC1918, link-local `169.254.0.0/16`, multicast, reserved, unspecified, IPv4-mapped IPv6).
4. Resolves DNS *first*, checks **all** returned IPs, and connects directly to the validated IP socket while preserving `Host` and TLS SNI (`CERT_REQUIRED` + `check_hostname`), defeating TOCTOU DNS rebinding.
5. Manually re-validates every redirect hop (max 3), enforces 5s timeouts, HTML-only `Content-Type`, 1.5 MB byte cap, zero cookies, and zero JavaScript execution.

### What happens if Hybrid webpage fetching fails or gets blocked?
- PhishGuard AI sets `hybrid_available = False`, reports the exact block/failure reason, **never** fabricates zeroed HTML features, **never** treats a failed fetch as phishing evidence, and guides the user back to **URL-Only Scan**.

### How does your External Evaluation framework avoid misleading benchmark scores?
- `external_eval.py` takes independently sourced CSVs (`url,label,source,collection_date,category`), removes any URLs overlapping UCI PhiUSIIL, never tunes thresholds on external data, and reports metrics separately across `root_domain`, `shallow_path`, `deep_path`, `query_heavy`, `long_url`, and website categories.

---

## 7. BrandShield — Brand Impersonation & Lookalike Detection (Viva Notes)

### What is BrandShield and why is it separate from the ML models?
- BrandShield (`src/phishguard/brandshield.py`) is an independent, offline, rule-based security layer using `config/brands.json` that detects typosquatting, leetspeak, Unicode homoglyphs, Punycode IDNs, subdomain impersonation, and brand + auth keyword combinations.
- Keeping it separate preserves our exact 19-, 46-, and 49-feature ML pipelines, avoids altering trained weights or conformal coverage guarantees, and lets security teams update `config/brands.json` instantly without retraining models.

### Explain the core algorithms inside BrandShield:
1. **PSL-Aware Registrable Domain Extraction:** Separates `subdomain`, `sld`, and `registrable_domain` (accounting for multi-part suffixes like `.co.uk`, `.com.pk`, `.firebaseapp.com`) so `paypal-login.attacker.com` resolves to `attacker.com`, not `paypal.com`.
2. **Unicode Confusable Skeletonization & IDNA Decoding:** Decodes `xn--` Punycode labels and maps Cyrillic/Greek/Latin-extended lookalike characters (e.g., Cyrillic `а`) to an ASCII skeleton before brand matching.
3. **Levenshtein Edit Distance:** Dynamic-programming string edit distance $d(a,b)$ measuring insertions, deletions, and substitutions; normalized similarity $1 - d(a,b)/\max(|a|,|b|)$ catches typosquatting like `paypall` or `paypa1`.
4. **False-Positive Guard:** Pure ASCII hosts matching `official_domains` return early as official brand domains, and incidental brand mentions inside third-party URL paths alone are never treated as proof of phishing.
