# Remaining work (requires real data access)  -- v0.2.1

**Nothing has been retrieved or validated on real TCGA data.** Do not start the full acquisition until the network check passes.

## Hosts that must be reachable (observed / discovered, not assumed)
| Host | Role | Observed from the build environment (2026-12-14) |
|---|---|---|
| `raw.githubusercontent.com` | study files, `.lfsconfig`, LFS pointers | reachable |
| `github.com` | commit pinning (git ref discovery) | reachable |
| `nsssw8k94d.execute-api.us-east-1.amazonaws.com` | **LFS batch API configured in `.lfsconfig`** at DataHub `master` d5f07cdb... | **DNS failure** |
| host of the signed `href` returned by that API | object download | **not discoverable** (needs a working batch call; allow-list it once `--check-only` prints it) |
| `datahub.assets.cbioportal.org` | optional tarball route | DNS failure |
| `api.github.com` | optional commit-pin fallback | rate-limited from the build IP (set `GITHUB_TOKEN`) |
The earlier v0.2 list (`github-cloud.githubusercontent.com`, `media.githubusercontent.com`, standard GitHub LFS) was based on a wrong
assumption and is superseded. The LFS host can change with the commit: always take it from `--check-only`.

## Then
1. `python scripts/01_download_data.py --check-only` must exit 0 (raw, LFS API, signed host all OK).
2. `bash scripts/run_pipeline.sh` (optionally `--ref <sha>` to reuse a pin; add `--require-cna` / `--cna required` to insist on CNA).
3. Inspect `data_gene_panel_matrix.txt`: does the `mutations` column assign panels? Read `06_Quality_Control/coverage_decision.json`.
   If the matrix names panels (e.g. a pseudo-panel for WES), check whether `reference_data/gene_panels/<id>.txt` exists; adjust `coverage.py` if the real convention differs.
4. Confirm real clinical-sample columns (`SAMPLE_ID`, `PATIENT_ID`, `SAMPLE_TYPE`...) and MAF columns (`HGVSp_Short`, `Tumor_Sample_Barcode`).
5. Read `cohort_summary.csv`, `sample_selection_report.csv` and `validation_report.md`; compare with cBioPortal's study summary by hand.
   Decide whether profiled-first selection (type 05 over unprofiled 01) is acceptable for the real cohort; `--type-first` reverts.
6. Compare declared vs parsed case-list counts and the reviewer reference values (566 mutation / 511 CNA) for the pinned version; WARNs are expected only if the version differs.
7. Verify every variant rule against OncoKB / CIViC / ClinVar / cBioPortal and only then change `evidence_status`; review contestable policy choices
   (V600 non-E, FQEA-like exon-20, NF1 splice/TSS, KRAS rare G12/G13/A146/K117N, S768I).
8. Decide NF1 CNA use after inspecting deep-deletion counts (`--nf1-cna-as-loss` is off by default).
9. Review genotype-class sizes; copy `tcga_luad_boolean_inputs.csv` to `data/tcga_luad_cohort.csv` (or set `MAPK_TWIN_COHORT`).
10. Biological validation of the Boolean model remains a separate, open task.
