"""Master reproducible pipeline runner for PhishGuard AI."""

from __future__ import annotations

from phishguard.anomaly import run_anomaly_detection
from phishguard.conformal import run_conformal_and_calibration
from phishguard.data_loader import download_uci_dataset, load_raw_dataset
from phishguard.eda import run_eda_and_audits
from phishguard.explainability import run_shap_analysis
from phishguard.logger import get_logger
from phishguard.modeling import run_all_training

logger = get_logger("phishguard.run_all")


def main() -> None:
    logger.info("Step 1/5: Ensuring official UCI PhiUSIIL dataset (ID 967)...")
    download_uci_dataset()
    df = load_raw_dataset()

    logger.info("Step 2/5: Running data quality, leakage audit, and 10 EDA plots...")
    run_eda_and_audits(df)

    logger.info("Step 3/5: Training & evaluating all 6 algorithms across both pipelines...")
    sel = run_all_training()
    best_url_model = sel["url_only_best"]["model_key"]
    logger.info("Selected best URL-only model: %s", best_url_model)

    logger.info("Step 4/5: Running SHAP Explainable AI & faithfulness checks...")
    run_shap_analysis(best_url_model)

    logger.info("Step 5/5: Running Split-Conformal calibration & Isolation Forest...")
    run_conformal_and_calibration(best_url_model)
    run_anomaly_detection()
    logger.info("All PhishGuard AI pipelines completed successfully.")


if __name__ == "__main__":
    main()
