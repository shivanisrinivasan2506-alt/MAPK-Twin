"""Step 4: three-state patient profiles + Boolean-model input CSV (+ Excel dictionaries).

CNA modes: off (never read) | auto (default: use only if data_cna.txt was retrieved, then it must validate as
discrete GISTIC with meta_cna + cases_cna) | required (all CNA files must be present and valid).
"""
from _common import base_parser, layout_of

from mapk_twin import pipeline

ap = base_parser(__doc__)
ap.add_argument("--cna", choices=["off", "auto", "required"], default="auto")
ap.add_argument("--nf1-cna-as-loss", action="store_true", help="policy: treat NF1 deep deletion as NF1_loss (off by default)")
args = ap.parse_args()
p = pipeline.run_profiles(layout_of(args), args.study, args.cna, args.nf1_cna_as_loss)
print(f"{len(p)} patients written; genotype classes: {p['genotype'].nunique()}")
