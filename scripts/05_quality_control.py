"""Step 5: QC checks, cohort/mutation summaries and validation report. Exit code 1 if any check FAILS."""
import sys

from _common import base_parser, layout_of

from mapk_twin import pipeline

ap = base_parser(__doc__)
ap.add_argument("--allow-synthetic", action="store_true", help="tests only: downgrade the synthetic-fixture check to WARN")
args = ap.parse_args()
checks = pipeline.run_qc(layout_of(args), args.study, args.allow_synthetic)
for c in checks:
    print(f"[{c['status']}] {c['check']}: {c['detail']}")
sys.exit(1 if any(c["status"] == "FAIL" for c in checks) else 0)
