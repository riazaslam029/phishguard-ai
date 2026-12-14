"""Create a clean academic submission ZIP named with the student's registration number.

Verifies all 6 mandatory submission components:
  1. Complete Jupyter Notebook (notebooks/phishguard_research_workflow.ipynb)
  2. Dataset or accessible dataset source + retrieval instructions (data/raw/README.md + data_loader.py)
  3. Complete web application source code (app/, frontend/, src/phishguard/, .streamlit/)
  4. Trained models & preprocessing objects (models/url_only/, models/full_feature/, models/advanced/)
  5. Requirements / dependency file (requirements.txt, pyproject.toml)
  6. README containing project overview, setup, features & research contributions (README.md, docs/, reports/)
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = PROJECT_ROOT / "dist"
RAW_CSV_NAME = "PhiUSIIL_Phishing_URL_Dataset.csv"

EXCLUDED_DIRS = {
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
    ".git",
    "dist",
    "node_modules",
}


def build_submission_zip(reg_no: str | None = None, include_dataset: bool = False) -> Path:
    if reg_no:
        safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", reg_no.strip())
        zip_name = f"{safe_name}.zip"
        root_folder = safe_name
    else:
        zip_name = "phishguard_ai_aic354_submission.zip"
        root_folder = "phishguard-ai"

    output_zip = DIST_DIR / zip_name
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    added_files: list[str] = []

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PROJECT_ROOT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(PROJECT_ROOT)
            if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in rel.parts):
                continue
            if path.name.startswith(".env"):
                continue
            if path.suffix in {".pyc", ".pyo", ".parquet"}:
                continue
            if path.name == RAW_CSV_NAME and not include_dataset:
                continue
            arc = f"{root_folder}/{rel.as_posix()}"
            zf.write(path, arcname=arc)
            added_files.append(rel.as_posix())

    # Verify all required original + hybrid checklist components exist inside the ZIP
    required_checks = {
        "Jupyter Notebook": "notebooks/phishguard_research_workflow.ipynb",
        "Dataset Retrieval Instructions": "data/raw/README.md",
        "External Eval Template & Guide": "data/external/README.md",
        "Streamlit Web App": "app/streamlit_app.py",
        "HTML/JS Frontend": "frontend/index.html",
        "Backend & ML Source": "src/phishguard/modeling.py",
        "SSRF-Safe Fetcher": "src/phishguard/safe_fetcher.py",
        "Static HTML Extractor": "src/phishguard/webpage_features.py",
        "Hybrid Modeling": "src/phishguard/hybrid_modeling.py",
        "External Evaluation": "src/phishguard/external_eval.py",
        "BrandShield Module": "src/phishguard/brandshield.py",
        "BrandShield Registry": "config/brands.json",
        "BrandShield Tests": "tests/test_brandshield.py",
        "URL Forensics Module": "src/phishguard/url_forensics.py",
        "Batch Triage Module": "src/phishguard/batch_scanner.py",
        "Audit Export Module": "src/phishguard/audit_export.py",
        "Enhancements Test Suite": "tests/test_enhancements.py",
        "Trained Models (URL-Only XGBoost)": "models/url_only/xgboost.joblib",
        "Trained Models (Full-Feature XGBoost)": "models/full_feature/xgboost.joblib",
        "Trained Models (Hybrid HistGB)": "models/hybrid/gradient_boosting.joblib",
        "Advanced Artifacts (Conformal)": "models/advanced/conformal_calibrators_all.joblib",
        "Hybrid Conformal Artifacts": "models/hybrid/conformal_calibrators_hybrid.joblib",
        "Hybrid & Security Tests": "tests/test_hybrid_and_security.py",
        "Requirements File": "requirements.txt",
        "README": "README.md",
    }
    added_set = set(added_files)
    missing = [label for label, rel_p in required_checks.items() if rel_p not in added_set]
    if missing:
        raise RuntimeError(f"Submission ZIP is missing required items: {missing}")

    size_mb = output_zip.stat().st_size / (1024 * 1024)
    print(f"Created {output_zip} ({len(added_files)} files, {size_mb:.2f} MB)")
    print("Verified all mandatory submission checklist items:")
    for label, rel_p in required_checks.items():
        print(f"  [OK] {label}: {rel_p}")
    return output_zip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package PhishGuard AI submission ZIP.")
    parser.add_argument("--reg-no", type=str, default=None, help="Student registration number (used for ZIP filename)")
    parser.add_argument("--include-dataset", action="store_true", help="Bundle raw UCI CSV inside ZIP (~+11 MB compressed)")
    args = parser.parse_args()
    build_submission_zip(reg_no=args.reg_no, include_dataset=args.include_dataset)
