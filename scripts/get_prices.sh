#!/bin/sh
# Download the latest ETF price file. It is kept as a release file (not in git history)
# so the repository stays small. Run from the repository root.
set -e
mkdir -p data
curl -fL --retry 3 -o data/prices.parquet https://github.com/imran-gh/etf-analysis/releases/download/data-latest/prices.parquet
ls -la data/prices.parquet
