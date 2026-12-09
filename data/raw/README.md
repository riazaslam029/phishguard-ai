# Raw Dataset Storage (`data/raw/`)

This directory holds the untouched original dataset:

- **Name**: PhiUSIIL Phishing URL (Website) Dataset
- **UCI Machine Learning Repository ID**: `967`
- **Official URL**: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- **Authors**: Arvind Prasad, Shalini Chandra (2024)
- **DOI**: `10.24432/C55D02`
- **License**: Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Records**: 235,795
- **Target (`label`)**: `1` = Legitimate, `0` = Phishing

## Retrieval Instructions

Large raw CSV files are excluded from Git via `.gitignore`. To download and verify the dataset automatically:

```bash
python -m phishguard.data_loader
```

Or manually download the archive from the UCI link above and place `PhiUSIIL_Phishing_URL_Dataset.csv` in this folder.
