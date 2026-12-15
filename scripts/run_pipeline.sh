#!/usr/bin/env bash
# Full reproducible run. Usage: MAPK_DATA_ROOT=/path/to/out bash scripts/run_pipeline.sh [--ref <commit>]
set -euo pipefail
cd "$(dirname "$0")"
python 01_download_data.py "$@"
python 02_build_sample_master.py
python 03_extract_annotate_variants.py
python 04_build_profiles.py --cna auto  # use --cna required with 01 --require-cna to insist on CNA
python 05_quality_control.py
echo "Copy 04_Boolean_Model_Inputs/tcga_luad_boolean_inputs.csv to <app>/data/tcga_luad_cohort.csv"
