#!/usr/bin/env bash
# Download the ISOT Fake News dataset ("Fake and Real News Dataset" on Kaggle).
# The data are NOT redistributed in this repository.
#
# Needs: pip install kaggle, and a Kaggle API token in ~/.kaggle/kaggle.json
# (Kaggle -> Settings -> API -> Create New Token).
#
# Usage:  bash scripts/download_isot.sh [target_folder]     (default: data/raw)
set -euo pipefail

DEST="${1:-data/raw}"
mkdir -p "$DEST"

kaggle datasets download -d clmentbisaillon/fake-and-real-news-dataset -p "$DEST" --unzip

# Check that the files load with the row counts used in the paper
python - "$DEST" <<'PY'
import sys, pandas as pd
d = sys.argv[1]
real = pd.read_csv(f"{d}/True.csv", dtype=str, keep_default_na=False)
fake = pd.read_csv(f"{d}/Fake.csv", dtype=str, keep_default_na=False)
print("True.csv rows:", len(real), "(expected 21417)")
print("Fake.csv rows:", len(fake), "(expected 23481)")
assert len(real) == 21417 and len(fake) == 23481, "Row counts differ from the version used in the paper."
print("OK")
PY
