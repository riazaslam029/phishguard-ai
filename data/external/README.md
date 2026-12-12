# External Evaluation Data (`data/external/`)

This directory supports **independent out-of-distribution evaluation** strictly separated from the UCI PhiUSIIL benchmark (`data/raw/`).

## Rules
- Never train, calibrate, or tune thresholds on external evaluation URLs.
- Always record `source`, `collection_date`, and label provenance (`0 = Phishing`, `1 = Legitimate`).
- `src/phishguard/external_eval.py` automatically deduplicates against the UCI PhiUSIIL dataset and stratifies metrics across `root_domain`, `shallow_path`, `deep_path`, `query_heavy`, `long_url`, and website categories.

## Required CSV Schema (`external_template.csv`)
`url,label,source,collection_date,category`

- `url`: Full `http://` or `https://` URL
- `label`: `0` (Phishing) or `1` (Legitimate)
- `source`: Verified provenance (e.g., `Tranco-Verified`, `OpenPhish-Verified`, `PhishTank-Verified`)
- `collection_date`: ISO date `YYYY-MM-DD`
- `category`: Optional website domain category (e.g., `banking`, `saas`, `education`, `ecommerce`)

*(Note: No verified external labeled dataset is fabricated or pre-bundled. Supply your verified external CSV and run: `python -c "from pathlib import Path; from phishguard.external_eval import evaluate_external_dataset; print(evaluate_external_dataset(Path('data/external/my_external.csv')))"`)*
